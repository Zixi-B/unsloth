"""Unit tests for ``unsloth/models/loader_utils.py``.

The module resolves a user supplied model name to the checkpoint that should
actually be loaded, depending on:

* whether the installed ``transformers`` supports native 4bit loading
  (``SUPPORTS_FOURBIT`` = ``transformers >= 4.37``), and
* whether ``load_in_4bit`` was requested.

Because ``SUPPORTS_FOURBIT`` is computed once at import time from the installed
``transformers`` version, we load the module fresh with a *stubbed*
``transformers`` so we can deterministically exercise both the "supports 4bit"
and "does not support 4bit" branches without the real dependency.
"""

import os
import sys

import pytest

from _isolation import (
    UNSLOTH_DIR,
    load_source,
    make_package,
    make_transformers_stub,
)

MODELS_DIR = os.path.join(UNSLOTH_DIR, "models")
_PKG = "_unsloth_loader_pkg"


def _load_loader_utils(transformers_version):
    """Load ``loader_utils`` with a stubbed transformers of the given version.

    Returns the freshly-executed module.  Each call rebuilds the throw-away
    package so ``SUPPORTS_FOURBIT`` is recomputed for ``transformers_version``.
    """
    # Remove any previously loaded copies so import side effects re-run.
    for name in list(sys.modules):
        if name == _PKG or name.startswith(_PKG + "."):
            del sys.modules[name]

    sys.modules["transformers"] = make_transformers_stub(transformers_version)

    make_package(_PKG)
    load_source(
        f"{_PKG}.mapper",
        os.path.join(MODELS_DIR, "mapper.py"),
        package=_PKG,
    )
    return load_source(
        f"{_PKG}.loader_utils",
        os.path.join(MODELS_DIR, "loader_utils.py"),
        package=_PKG,
    )


def _disable_network(module):
    """Stop ``get_model_name`` from trying to fetch a fresh mapper online.

    ``_get_new_mapper`` performs a live HTTP request to GitHub when a model is
    unknown; for deterministic offline tests we replace it with a no-op that
    returns empty mappers (its own failure path already does this).
    """
    module._get_new_mapper = lambda: ({}, {}, {})
    return module


@pytest.fixture
def modern():
    """loader_utils with a transformers that supports 4bit loading."""
    return _disable_network(_load_loader_utils("4.40.0"))


@pytest.fixture
def legacy():
    """loader_utils with a transformers too old for native 4bit loading."""
    return _disable_network(_load_loader_utils("4.30.0"))


# ---------------------------------------------------------------------------
# SUPPORTS_FOURBIT flag
# ---------------------------------------------------------------------------

def test_supports_fourbit_true_on_new_transformers(modern):
    assert modern.SUPPORTS_FOURBIT is True


def test_supports_fourbit_false_on_old_transformers(legacy):
    assert legacy.SUPPORTS_FOURBIT is False


def test_supports_fourbit_boundary_is_437():
    assert _load_loader_utils("4.37.0").SUPPORTS_FOURBIT is True
    assert _load_loader_utils("4.36.99").SUPPORTS_FOURBIT is False


# ---------------------------------------------------------------------------
# get_model_name - modern transformers (4bit supported)
# ---------------------------------------------------------------------------

def test_unknown_model_returned_unchanged(modern):
    name = "some-random/not-a-real-model"
    assert modern.get_model_name(name, load_in_4bit=True) == name


def test_float_name_maps_to_4bit_when_load_in_4bit(modern):
    # A known 16bit name should map to its -bnb-4bit counterpart.
    float_name = "unsloth/mistral-7b"
    expected = modern.FLOAT_TO_INT_MAPPER[float_name]
    assert modern.get_model_name(float_name, load_in_4bit=True) == expected


def test_explicit_bnb_4bit_name_is_preserved(modern):
    # If the user explicitly asks for a -bnb-4bit checkpoint that is itself a
    # known name, we keep it (returned lowercased) rather than remapping.
    candidates = [
        k for k in modern.FLOAT_TO_INT_MAPPER if k.endswith("-bnb-4bit")
    ]
    assert candidates, "expected some -bnb-4bit names in FLOAT_TO_INT_MAPPER"
    name = candidates[0]
    assert modern.get_model_name(name, load_in_4bit=True) == name.lower()


def test_4bit_name_downgraded_to_16bit_when_not_load_in_4bit(modern):
    four_bit = "unsloth/mistral-7b-bnb-4bit"
    expected = modern.INT_TO_FLOAT_MAPPER[four_bit]
    assert modern.get_model_name(four_bit, load_in_4bit=False) == expected


def test_map_to_unsloth_16bit_used_when_not_load_in_4bit(modern):
    # An upstream 16bit name maps to the unsloth-hosted 16bit checkpoint.
    if not modern.MAP_TO_UNSLOTH_16bit:
        pytest.skip("no MAP_TO_UNSLOTH_16bit entries available")
    upstream = next(iter(modern.MAP_TO_UNSLOTH_16bit))
    expected = modern.MAP_TO_UNSLOTH_16bit[upstream]
    assert modern.get_model_name(upstream, load_in_4bit=False) == expected


def test_case_insensitive_lookup(modern):
    four_bit = "unsloth/mistral-7b-bnb-4bit"
    expected = modern.INT_TO_FLOAT_MAPPER[four_bit]
    assert modern.get_model_name(four_bit.upper(), load_in_4bit=False) == expected


# ---------------------------------------------------------------------------
# get_model_name - legacy transformers (no native 4bit)
# ---------------------------------------------------------------------------

def test_legacy_4bit_name_falls_back_to_16bit(legacy, capsys):
    four_bit = "unsloth/mistral-7b-bnb-4bit"
    expected = legacy.INT_TO_FLOAT_MAPPER[four_bit]
    result = legacy.get_model_name(four_bit, load_in_4bit=True)
    assert result == expected
    # It also warns the user about the old transformers version.
    assert "does not support native" in capsys.readouterr().out


def test_legacy_unknown_model_unchanged(legacy):
    name = "unsloth/mistral-7b-bnb-4bit-does-not-exist"
    assert legacy.get_model_name(name, load_in_4bit=True) == name


# ---------------------------------------------------------------------------
# private __get_model_name helper
# ---------------------------------------------------------------------------

def test_private_get_model_name_returns_none_for_unknown(modern):
    private = getattr(modern, "_loader_utils__get_model_name", None)
    if private is None:
        # name-mangling doesn't apply at module scope; look it up directly.
        private = next(
            getattr(modern, a) for a in vars(modern)
            if a.endswith("__get_model_name")
        )
    result = private(
        model_name="totally-unknown-model",
        load_in_4bit=True,
        INT_TO_FLOAT_MAPPER=modern.INT_TO_FLOAT_MAPPER,
        FLOAT_TO_INT_MAPPER=modern.FLOAT_TO_INT_MAPPER,
        MAP_TO_UNSLOTH_16bit=modern.MAP_TO_UNSLOTH_16bit,
    )
    assert result is None


def test_private_get_model_name_stringifies_input(modern):
    # The private helper coerces its input with ``str(...)`` before lookup, so
    # a non-string, unknown model resolves to ``None`` without raising.
    private = next(
        getattr(modern, a) for a in vars(modern)
        if a.endswith("__get_model_name")
    )
    result = private(
        model_name=12345,
        load_in_4bit=True,
        INT_TO_FLOAT_MAPPER=modern.INT_TO_FLOAT_MAPPER,
        FLOAT_TO_INT_MAPPER=modern.FLOAT_TO_INT_MAPPER,
        MAP_TO_UNSLOTH_16bit=modern.MAP_TO_UNSLOTH_16bit,
    )
    assert result is None

"""Unit tests for ``unsloth/models/mapper.py``.

``mapper.py`` builds three lookup tables from the ``__INT_TO_FLOAT_MAPPER``
source-of-truth dictionary:

* ``INT_TO_FLOAT_MAPPER``  - 4bit name  -> 16bit name
* ``FLOAT_TO_INT_MAPPER``  - any name   -> 4bit name
* ``MAP_TO_UNSLOTH_16bit`` - upstream name -> unsloth 16bit name

The module has no third-party dependencies, so we load it directly from source
and assert on the invariants of the generated tables.
"""

import os

import pytest

from _isolation import UNSLOTH_DIR, load_source

MAPPER_PATH = os.path.join(UNSLOTH_DIR, "models", "mapper.py")


@pytest.fixture(scope="module")
def mapper():
    return load_source("_unsloth_mapper_under_test", MAPPER_PATH)


def test_public_tables_exist_and_are_dicts(mapper):
    assert isinstance(mapper.INT_TO_FLOAT_MAPPER, dict)
    assert isinstance(mapper.FLOAT_TO_INT_MAPPER, dict)
    assert isinstance(mapper.MAP_TO_UNSLOTH_16bit, dict)
    assert len(mapper.INT_TO_FLOAT_MAPPER) > 0
    assert len(mapper.FLOAT_TO_INT_MAPPER) > 0


def test_int_to_float_maps_to_first_value(mapper):
    # Each 4bit key maps to the first (preferred 16bit) value. Construction
    # also inserts a lowercased key afterwards, so an already-lowercase key
    # ends up pointing at the lowercased value.
    raw = _get_raw_source_dict(mapper)
    for key, values in raw.items():
        assert mapper.INT_TO_FLOAT_MAPPER[key] in (values[0], values[0].lower())


def test_lowercased_keys_are_present(mapper):
    # Every key should also appear lowercased in INT_TO_FLOAT_MAPPER.
    raw = _get_raw_source_dict(mapper)
    for key, values in raw.items():
        assert key.lower() in mapper.INT_TO_FLOAT_MAPPER
        assert mapper.INT_TO_FLOAT_MAPPER[key.lower()] == values[0].lower()


def test_float_to_int_is_inverse(mapper):
    # Every value in the source dict maps back to its 4bit key.
    raw = _get_raw_source_dict(mapper)
    for key, values in raw.items():
        for value in values:
            assert mapper.FLOAT_TO_INT_MAPPER[value] == key
            assert mapper.FLOAT_TO_INT_MAPPER[value.lower()] == key.lower()


def test_map_to_unsloth_16bit_targets_are_unsloth(mapper):
    # Only unsloth-hosted 16bit checkpoints should be registered as targets.
    for upstream_name, unsloth_name in mapper.MAP_TO_UNSLOTH_16bit.items():
        assert unsloth_name.startswith("unsloth")


def test_map_to_unsloth_16bit_has_lowercase_variants(mapper):
    # Construction adds both original-case and lowercase upstream keys.
    lowered = {k.lower() for k in mapper.MAP_TO_UNSLOTH_16bit}
    for key in mapper.MAP_TO_UNSLOTH_16bit:
        assert key.lower() in lowered


def test_known_entry_round_trips(mapper):
    # Spot check a stable, well-known model entry.
    four_bit = "unsloth/mistral-7b-bnb-4bit"
    assert four_bit in mapper.INT_TO_FLOAT_MAPPER
    sixteen_bit = mapper.INT_TO_FLOAT_MAPPER[four_bit]
    assert mapper.FLOAT_TO_INT_MAPPER[sixteen_bit] == four_bit


def _get_raw_source_dict(mapper):
    """Return the private ``__INT_TO_FLOAT_MAPPER`` source-of-truth dict.

    Name mangling only applies inside class bodies, so at module scope the
    attribute is stored verbatim and reachable through ``vars``.
    """
    for attr in vars(mapper):
        if attr.endswith("__INT_TO_FLOAT_MAPPER"):
            return getattr(mapper, attr)
    raise AssertionError("source mapper dict not found")

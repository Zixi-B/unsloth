"""Helpers for unit-testing individual ``unsloth`` source files in isolation.

The top-level ``unsloth`` package performs a large amount of work at import
time (importing ``torch``, ``triton``, ``transformers``, compiling kernels,
patching third party libraries, ...).  That makes it impossible to import a
single leaf module such as ``unsloth.models.loader_utils`` on a machine without
a GPU / the full dependency stack.

The functions below load a source file directly from disk into a throw-away
package so its real code runs, while its heavy dependencies are replaced by
lightweight stubs.  This lets us exercise the pure-Python logic of the target
modules without importing the whole package.
"""

import importlib.util
import os
import sys
import types

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNSLOTH_DIR = os.path.join(REPO_ROOT, "unsloth")


def make_package(name):
    """Create (or reuse) an empty package registered in ``sys.modules``."""
    if name in sys.modules:
        return sys.modules[name]
    package = types.ModuleType(name)
    package.__path__ = []  # marks it as a package so relative imports work
    sys.modules[name] = package
    return package


def load_source(module_name, file_path, package=None):
    """Load ``file_path`` as ``module_name`` and execute it.

    ``package`` sets ``__package__`` so that relative imports inside the file
    resolve against a package we control.
    """
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    if package is not None:
        module.__package__ = package
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def make_transformers_stub(version):
    """Return a minimal stand-in for the ``transformers`` package."""
    stub = types.ModuleType("transformers")
    stub.__version__ = version
    return stub

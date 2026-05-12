"""Pytest test suite for ``dataprofiler.labelers.utils``."""
from __future__ import annotations

import importlib
import sys
import warnings
from pathlib import Path

import pytest

from dataprofiler.labelers import utils

# ---------------------------------------------------------------------------
# warn_missing_module
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "labeler_function, module_name",
    [
        ("predict", "rapidfuzz"),
        ("_model", "tensorflow"),
        ("load_from_disk", "keras"),
        ("evaluate_accuracy", "sklearn"),
        ("", ""),
    ],
)
def test_warn_missing_module_emits_runtime_warning(labeler_function, module_name):
    """Warning is emitted with the function and module names embedded."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        utils.warn_missing_module(labeler_function, module_name)

    assert len(caught) == 1
    record = caught[0]
    assert issubclass(record.category, RuntimeWarning)

    message = str(record.message)
    assert "!!! WARNING Labeler Failure !!!" in message
    assert f"Labeler Function: {labeler_function}" in message
    assert f"Missing Module: {module_name}" in message
    assert "pip install -r requirements-ml.txt" in message


def test_warn_missing_module_message_structure():
    """Full message contains the expected header, body and install hint."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        utils.warn_missing_module("my_func", "some_pkg")

    message = str(caught[0].message)
    assert message.startswith("\n\n!!! WARNING Labeler Failure !!!\n\n")
    assert "For labeler errors, try installing" in message
    assert message.endswith("$ pip install -r requirements-ml.txt\n\n")


# ---------------------------------------------------------------------------
# require_module
# ---------------------------------------------------------------------------


def test_require_module_runs_when_modules_present():
    """Decorated function executes normally when modules are in sys.modules."""

    @utils.require_module(["os", "sys"])
    def add(a, b):
        return a + b

    assert add(2, 3) == 5


def test_require_module_preserves_function_name():
    """The decorator preserves the wrapped function's __name__."""

    @utils.require_module(["os"])
    def my_named_function():
        return None

    assert my_named_function.__name__ == "my_named_function"


def test_require_module_returns_none_when_missing(monkeypatch):
    """When a required module is missing, the function returns None and warns."""
    missing = "definitely_missing_module_for_tests_abc"
    monkeypatch.delitem(sys.modules, missing, raising=False)
    # Patch reload to be a no-op so we don't reload the test module itself.
    monkeypatch.setattr(importlib, "reload", lambda mod: mod)

    sentinel = {"called": False}

    @utils.require_module([missing])
    def will_be_skipped():
        sentinel["called"] = True
        return "should-not-return"

    with pytest.warns(RuntimeWarning, match=missing):
        result = will_be_skipped()

    assert result is None
    assert sentinel["called"] is False


def test_require_module_with_multiple_modules_all_present():
    """All modules in the list must be checked; runs when all present."""

    @utils.require_module(["os", "sys", "json"])
    def echo(value):
        return value

    assert echo("hello") == "hello"


def test_require_module_with_multiple_modules_one_missing(monkeypatch):
    """When any one of several modules is missing, the wrapped call is skipped."""
    monkeypatch.setattr(importlib, "reload", lambda mod: mod)
    monkeypatch.delitem(sys.modules, "absent_module_xyz_123", raising=False)

    @utils.require_module(["os", "absent_module_xyz_123", "sys"])
    def will_be_skipped():
        return "ran"

    with pytest.warns(RuntimeWarning, match="absent_module_xyz_123"):
        result = will_be_skipped()

    assert result is None


def test_require_module_reload_recovers_module(monkeypatch):
    """If reload populates the module into sys.modules, the function runs."""
    target = "recoverable_module_xyz"
    monkeypatch.delitem(sys.modules, target, raising=False)

    def fake_reload(mod):
        # Simulate the reload importing the previously missing module.
        sys.modules[target] = object()
        return mod

    monkeypatch.setattr(importlib, "reload", fake_reload)

    @utils.require_module([target])
    def good():
        return "ok"

    try:
        assert good() == "ok"
    finally:
        sys.modules.pop(target, None)


def test_require_module_with_empty_list_runs():
    """An empty module list should always allow execution."""

    @utils.require_module([])
    def trivial():
        return 42

    assert trivial() == 42


# ---------------------------------------------------------------------------
# find_resources_dir
# ---------------------------------------------------------------------------


@pytest.fixture
def resources_root():
    """Default resources directory used by the package."""
    return utils.find_resources_dir()


def test_find_resources_dir_default_returns_existing_dir(resources_root):
    """Calling with no arguments returns the package's resources directory."""
    assert resources_root.is_dir()
    assert resources_root.name == "resources"


def test_find_resources_dir_with_valid_string_path():
    """A valid relative resource path returns the subdirectory."""
    result = utils.find_resources_dir("labelers")
    assert result.is_dir()
    assert str(result).endswith("resources/labelers")


def test_find_resources_dir_with_path_object_matches_string():
    """A Path resource_path returns the same directory as the string form."""
    from_str = utils.find_resources_dir("labelers")
    from_path = utils.find_resources_dir(Path("labelers"))
    assert str(from_str) == str(from_path)
    assert from_path.is_dir()


@pytest.mark.parametrize(
    "bad_path",
    [
        "definitely_not_a_real_resource",
        "labelers/definitely_not_a_file.txt",
        Path("missing_dir_xyz"),
    ],
)
def test_find_resources_dir_raises_for_missing(bad_path):
    """Non-existent resource paths raise ``FileNotFoundError``."""
    with pytest.raises(FileNotFoundError, match="Resource not found"):
        utils.find_resources_dir(bad_path)


def test_find_resources_dir_with_none_equivalent_to_default():
    """Explicitly passing ``None`` matches the default no-arg call."""
    default = utils.find_resources_dir()
    explicit = utils.find_resources_dir(None)
    assert str(default) == str(explicit)

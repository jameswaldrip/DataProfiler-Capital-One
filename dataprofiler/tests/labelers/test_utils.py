"""Pytest suite for dataprofiler/labelers/utils.py.

Covers warn_missing_module, require_module decorator, and find_resources_dir.
"""

import sys
import warnings
from pathlib import Path
from unittest import mock

import pytest

from dataprofiler.labelers import utils
from dataprofiler.labelers.utils import (
    find_resources_dir,
    require_module,
    warn_missing_module,
)


# ---------------------------------------------------------------------------
# TestWarnMissingModule
# ---------------------------------------------------------------------------


class TestWarnMissingModule:
    def test_warning_is_runtime_warning(self):
        with pytest.warns(RuntimeWarning):
            # stacklevel=3 means we need to be deep enough; call directly
            # and catch at the outermost level
            warn_missing_module("my_function", "fake_module")

    def test_warning_message_contains_function_name(self):
        with pytest.warns(RuntimeWarning, match="my_function"):
            warn_missing_module("my_function", "fake_module")

    def test_warning_message_contains_module_name(self):
        with pytest.warns(RuntimeWarning, match="fake_module"):
            warn_missing_module("my_function", "fake_module")

    def test_warning_message_contains_install_hint(self):
        with pytest.warns(RuntimeWarning, match="pip install -r requirements-ml.txt"):
            warn_missing_module("my_function", "fake_module")

    def test_warning_message_contains_labeler_failure_banner(self):
        with pytest.warns(RuntimeWarning, match="WARNING Labeler Failure"):
            warn_missing_module("test_fn", "missing_mod")


# ---------------------------------------------------------------------------
# TestRequireModule
# ---------------------------------------------------------------------------


class TestRequireModule:
    def test_runs_when_module_present(self):
        """Function runs normally when required modules are in sys.modules."""

        @require_module(["os"])
        def add(a, b):
            return a + b

        assert add(2, 3) == 5

    def test_preserves_function_name(self):
        @require_module(["os"])
        def my_special_function():
            pass

        assert my_special_function.__name__ == "my_special_function"

    def test_passes_args_and_kwargs(self):
        @require_module(["sys"])
        def greet(name, greeting="Hello"):
            return f"{greeting}, {name}!"

        assert greet("World") == "Hello, World!"
        assert greet("World", greeting="Hi") == "Hi, World!"

    def test_multiple_modules_all_present(self):
        @require_module(["os", "sys", "json"])
        def identity(x):
            return x

        assert identity(42) == 42

    def test_returns_none_when_module_missing(self):
        """When a required module is missing, the function should not run."""

        @require_module(["__nonexistent_module_xyz__"])
        def should_not_run():
            return "ran"

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = should_not_run()

        assert result is None

    def test_warns_on_missing_module(self):
        """Should emit RuntimeWarning when module is missing."""

        @require_module(["__nonexistent_module_abc__"])
        def dummy():
            return "ran"

        with pytest.warns(RuntimeWarning, match="__nonexistent_module_abc__"):
            dummy()

    def test_multiple_modules_one_missing(self):
        """If any one module is missing, function should not run."""

        @require_module(["os", "__missing_module_test__"])
        def should_not_run():
            return "ran"

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = should_not_run()

        assert result is None

    def test_reload_attempt_on_missing(self):
        """When a module is not in sys.modules, importlib.reload is called."""

        @require_module(["__reload_test_module__"])
        def dummy():
            return "ran"

        with mock.patch("importlib.reload") as mock_reload:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                dummy()

            mock_reload.assert_called_once()

    def test_module_found_after_reload(self):
        """If reload brings the module into sys.modules, function should run."""
        module_name = "__test_reload_success_module__"

        @require_module([module_name])
        def returns_value():
            return "success"

        # Simulate: module not in sys.modules initially, but reload adds it
        original_modules = sys.modules.copy()

        def fake_reload(mod):
            sys.modules[module_name] = mock.MagicMock()

        try:
            # Ensure module is not present initially
            sys.modules.pop(module_name, None)

            with mock.patch("importlib.reload", side_effect=fake_reload):
                result = returns_value()

            assert result == "success"
        finally:
            # Cleanup
            sys.modules.pop(module_name, None)


# ---------------------------------------------------------------------------
# TestFindResourcesDir
# ---------------------------------------------------------------------------


class TestFindResourcesDir:
    def test_base_resources_dir_no_arg(self):
        resource_dir = find_resources_dir()
        assert resource_dir.is_dir()
        assert Path(str(resource_dir)).name == "resources"

    def test_base_resources_dir_none(self):
        resource_dir = find_resources_dir(None)
        assert resource_dir.is_dir()
        assert Path(str(resource_dir)).name == "resources"

    def test_with_valid_subpath_string(self):
        labeler_dir = find_resources_dir("labelers")
        assert labeler_dir.is_dir()
        assert Path(str(labeler_dir)).name == "labelers"

    def test_with_valid_subpath_pathlib(self):
        labeler_dir = find_resources_dir(Path("labelers"))
        assert labeler_dir.is_dir()
        assert Path(str(labeler_dir)).name == "labelers"

    def test_invalid_path_raises_file_not_found(self):
        with pytest.raises(FileNotFoundError, match="Resource not found"):
            find_resources_dir("does/not/exist")

    def test_returns_traversable(self):
        result = find_resources_dir()
        # Should be a Traversable (has is_dir, is_file methods)
        assert hasattr(result, "is_dir")
        assert hasattr(result, "is_file")

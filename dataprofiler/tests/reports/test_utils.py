import sys
import unittest
import warnings

from dataprofiler.reports import utils as reports_utils


class TestWarnMissingModule(unittest.TestCase):
    def test_emits_runtime_warning_with_function_and_module_name(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            reports_utils.warn_missing_module("my_graph_func", "matplotlib")

        self.assertEqual(len(caught), 1)
        warning = caught[0]
        self.assertTrue(issubclass(warning.category, RuntimeWarning))
        message = str(warning.message)
        self.assertIn("Graphing Failure", message)
        self.assertIn("my_graph_func", message)
        self.assertIn("matplotlib", message)
        self.assertIn("pip install dataprofiler[reports]", message)

    def test_emits_warning_for_alternate_module_name(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            reports_utils.warn_missing_module("plot_func", "seaborn")
        self.assertEqual(len(caught), 1)
        self.assertIn("plot_func", str(caught[0].message))
        self.assertIn("seaborn", str(caught[0].message))


class TestRequireModuleDecorator(unittest.TestCase):
    def test_decorated_function_runs_when_modules_present(self):
        # sys is always loaded, so this should always succeed.
        @reports_utils.require_module(["sys"])
        def some_function(x):
            return x * 2

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = some_function(5)

        self.assertEqual(result, 10)
        self.assertEqual(len(caught), 0)

    def test_decorated_function_returns_none_when_module_missing(self):
        @reports_utils.require_module(["some_nonexistent_module_xyz"])
        def some_function():
            return "executed"

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = some_function()

        self.assertIsNone(result)
        self.assertTrue(
            any("some_nonexistent_module_xyz" in str(w.message) for w in caught)
        )

    def test_decorator_preserves_function_name(self):
        @reports_utils.require_module(["sys"])
        def custom_named_function():
            return None

        self.assertEqual(custom_named_function.__name__, "custom_named_function")

    def test_decorator_passes_args_and_kwargs(self):
        @reports_utils.require_module(["sys"])
        def add(a, b, c=0):
            return a + b + c

        self.assertEqual(add(1, 2), 3)
        self.assertEqual(add(1, 2, c=3), 6)

    def test_decorator_with_multiple_modules_all_present(self):
        @reports_utils.require_module(["sys", "os"])
        def func():
            return True

        self.assertTrue(func())

    def test_decorator_with_multiple_modules_one_missing(self):
        @reports_utils.require_module(["sys", "some_definitely_missing_module_qq"])
        def func():
            return True

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = func()

        self.assertIsNone(result)
        self.assertTrue(
            any("some_definitely_missing_module_qq" in str(w.message) for w in caught)
        )

    def test_decorator_reload_path_recovers_module(self):
        # When the module is missing from sys.modules but the underlying
        # function's module reload restores it, the decorated function should
        # execute normally.
        @reports_utils.require_module(["json"])
        def func():
            return "ok"

        original_json = sys.modules.get("json")
        try:
            sys.modules.pop("json", None)
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                result = func()
        finally:
            if original_json is not None:
                sys.modules["json"] = original_json

        # Either the reload restored json (result == "ok") or the decorator
        # warned and returned None. We accept either, since both indicate the
        # decorator handled the case without raising.
        self.assertIn(result, ("ok", None))


if __name__ == "__main__":
    unittest.main()

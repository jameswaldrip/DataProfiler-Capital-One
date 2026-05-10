import importlib
import unittest

from dataprofiler import settings


class TestSettings(unittest.TestCase):
    def test_module_imports_without_errors(self):
        # Re-importing should succeed and not raise.
        module = importlib.reload(settings)
        self.assertIsNotNone(module)

    def test_seed_variable_exists(self):
        self.assertTrue(hasattr(settings, "_seed"))

    def test_seed_default_is_none(self):
        importlib.reload(settings)
        self.assertIsNone(settings._seed)

    def test_seed_is_writable(self):
        original = settings._seed
        try:
            settings._seed = 42
            self.assertEqual(settings._seed, 42)
        finally:
            settings._seed = original


if __name__ == "__main__":
    unittest.main()

import builtins
import json
import os
import unittest
from io import StringIO
from unittest import mock

import numpy as np

from dataprofiler.labelers import utils as labeler_utils
from dataprofiler.labelers.regex_model import RegexModel

_real_open = builtins.open

_file_dir = os.path.dirname(os.path.abspath(__file__))
_resource_labeler_dir = labeler_utils.find_resources_dir("labelers")


mock_model_parameters = {
    "regex_patterns": {"PAD": [r"\W"], "UNKNOWN": [".*"]},
    "encapsulators": {
        "start": r"(?<![\w.\$\%\-])",
        "end": r"(?:(?=(\b|[ ]))|(?=[^\w\%\$]([^\w]|$))|$)",
    },
    "ignore_case": True,
    "default_label": "UNKNOWN",
}


mock_label_mapping = {
    "PAD": 0,
    "CITY": 1,  # ensure that overlapping labels get removed.
    "UNKNOWN": 1,
    "ADDRESS": 2,
}


def mock_open(filename, *args):
    name = str(filename)
    if name.find("model_parameters") >= 0:
        return StringIO(json.dumps(mock_model_parameters))
    elif name.find("label_mapping") >= 0:
        return StringIO(json.dumps(mock_label_mapping))
    # Fall through to the real ``open`` so that lazy imports / unrelated
    # file access during the test still works correctly.
    return _real_open(filename, *args)


def setup_save_mock_open(mock_open):
    mock_file = StringIO()
    mock_file.close = lambda: None
    mock_open.side_effect = lambda *args: mock_file
    return mock_file


class TestRegexModel(unittest.TestCase):
    def setUp(self):
        # data
        data = [
            "this is my test sentence",
            "this also is a test sentence.",
        ]

        self.label_mapping = {
            "PAD": 0,
            "CITY": 1,  # ensure that overlapping labels get removed.
            "UNKNOWN": 1,
            "ADDRESS": 2,
        }

    def test_label_mapping(self, *mocks):

        # load default
        model = RegexModel(self.label_mapping)

        self.assertDictEqual(self.label_mapping, model.label_mapping)

    def test_labels(self, *mocks):

        # load default
        model = RegexModel(self.label_mapping)

        labels = ["PAD", "UNKNOWN", "ADDRESS"]

        self.assertListEqual(labels, model.labels)

    def test_reverse_label_mapping(self, *mocks):

        # load default
        model = RegexModel(self.label_mapping)

        # should notice that CITY does not exist in reverse
        reverse_label_mapping = {0: "PAD", 1: "UNKNOWN", 2: "ADDRESS"}

        self.assertDictEqual(reverse_label_mapping, model.reverse_label_mapping)

    def test_set_label_mapping(self, *mocks):

        # load default
        model = RegexModel(self.label_mapping)

        # test not dict
        label_mapping = None
        with self.assertRaisesRegex(
            TypeError,
            "Labels must either be a non-empty encoding dict "
            "which maps labels to index encodings or a list.",
        ):
            model.set_label_mapping(label_mapping)

        # test label_mapping
        label_mapping = {
            "PAD": 0,
            "CITY": 1,  # SAME AS UNKNOWN
            "UNKNOWN": 1,
            "ADDRESS": 2,
        }
        model.set_label_mapping(label_mapping)
        self.assertDictEqual(label_mapping, model.label_mapping)

    def test_param_validation(self):
        # Make sure all parameters can be altered. Make sure non-valid params
        # are caught
        parameters = {
            "regex_patterns": {"PAD": [r"\W"], "UNKNOWN": [r"\w"]},
            "encapsulators": {
                "start": r"(?<![\w.\$\%\-])",
                "end": r"(?:(?=(\b|[ ]))|(?=[^\w\%\$]([^\w]|$))|$)",
            },
            "ignore_case": True,
            "default_label": "UNKNOWN",
        }
        invalid_parameters = [
            {
                "regex_patterns": -1,
                "encapsulators": "words",
                "default_label": None,
                "ignore_case": None,
            },
            {
                "regex_patterns": 1,
                "encapsulators": None,
                "default_label": [],
                "ignore_case": "true",
            },
            {
                "regex_patterns": 1,
                "encapsulators": tuple(),
                "default_label": -1,
                "ignore_case": 2,
            },
            {
                "regex_patterns": None,
                "encapsulators": 3,
                "default_label": 1.2,
                "ignore_case": -1,
            },
            {
                "regex_patterns": 2.2,
                "encapsulators": 3,
                "default_label": None,
                "ignore_case": {},
            },
        ]
        model = RegexModel(label_mapping=self.label_mapping, parameters=parameters)
        self.assertDictEqual(parameters, model._parameters)

        for invalid_param_set in invalid_parameters:
            with self.assertRaises(ValueError):
                RegexModel(
                    label_mapping=self.label_mapping,
                    parameters=invalid_param_set,
                )

    @mock.patch("sys.stdout", new_callable=StringIO)
    def test_help(self, mock_stdout):
        RegexModel.help()
        self.assertIn("RegexModel", mock_stdout.getvalue())
        self.assertIn("Parameters", mock_stdout.getvalue())

    @mock.patch("sys.stdout", new_callable=StringIO)
    def test_predict(self, mock_stdout):
        parameters = {
            "regex_patterns": {"PAD": [r"\W"], "UNKNOWN": [r"\w"]},
            "ignore_case": True,
            "default_label": "UNKNOWN",
        }
        model = RegexModel(label_mapping=self.label_mapping, parameters=parameters)

        # test only pad and background separate
        expected_output = {
            "pred": [
                np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0]]),
                np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]]),
            ]
        }
        with self.assertLogs("DataProfiler.labelers.regex_model", level="INFO") as logs:
            model_output = model.predict(["   ", "hello"])
        self.assertIn("pred", model_output)
        for expected, output in zip(expected_output["pred"], model_output["pred"]):
            self.assertTrue(np.array_equal(expected, output))

        # check verbose printing
        self.assertIn("Data Samples", mock_stdout.getvalue())
        # check verbose logging
        self.assertTrue(len(logs.output))

        # test pad with background
        expected_output = {
            "pred": [np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]])]
        }
        model_output = model.predict([" h w."])
        self.assertIn("pred", model_output)
        for expected, output in zip(expected_output["pred"], model_output["pred"]):
            self.assertTrue(np.array_equal(expected, output))

        # test show confidences
        expected_output = {
            "pred": [np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]])],
            "conf": [np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]])],
        }
        model_output = model.predict([" h w."], show_confidences=True)
        self.assertIn("pred", model_output)
        self.assertIn("conf", model_output)
        for expected, output in zip(expected_output["pred"], model_output["pred"]):
            self.assertTrue(np.array_equal(expected, output))
        for expected, output in zip(expected_output["conf"], model_output["conf"]):
            self.assertTrue(np.array_equal(expected, output))

        # clear stdout
        mock_stdout.seek(0)
        mock_stdout.truncate(0)

        # test verbose = False
        # Want to ensure no INFO logged
        with self.assertRaisesRegex(
            AssertionError,
            "no logs of level INFO or higher triggered "
            "on DataProfiler.labelers.regex_model",
        ):
            with self.assertLogs("DataProfiler.labelers.regex_model", level="INFO"):
                model.predict(["hello world."], verbose=False)

        # Not in stdout
        self.assertNotIn("Data Samples", mock_stdout.getvalue())

    @mock.patch("tensorflow.keras.models.load_model", return_value=None)
    @mock.patch("builtins.open", side_effect=mock_open)
    def test_save(self, mock_open, *mocks):

        # setup mock
        mock_file = setup_save_mock_open(mock_open)

        # Save and load a Model with custom parameters
        parameters = {
            "regex_patterns": {"PAD": [r"\W"], "UNKNOWN": [r"\w"]},
            "encapsulators": {
                "start": r"(?<![\w.\$\%\-])",
                "end": r"(?:(?=(\b|[ ]))|(?=[^\w\%\$]([^\w]|$))|$)",
            },
            "ignore_case": True,
            "default_label": "UNKNOWN",
        }
        label_mapping = {
            "PAD": 0,
            "CITY": 1,  # SAME AS UNKNOWN
            "UNKNOWN": 1,
            "ADDRESS": 2,
        }
        model = RegexModel(label_mapping, parameters)

        # save and test
        model.save_to_disk(".")
        self.assertEqual(
            # model parameters
            '{"regex_patterns": {"PAD": ["\\\\W"], "UNKNOWN": ["\\\\w"]}, '
            '"encapsulators": {"start": "(?<![\\\\w.\\\\$\\\\%\\\\-])", '
            '"end": '
            '"(?:(?=(\\\\b|[ ]))|(?=[^\\\\w\\\\%\\\\$]([^\\\\w]|$))|$)"}, '
            '"ignore_case": true, "default_label": "UNKNOWN"}'
            # label mapping
            '{"PAD": 0, "CITY": 1, "UNKNOWN": 1, "ADDRESS": 2}',
            mock_file.getvalue(),
        )

        # close mock
        StringIO.close(mock_file)

    @mock.patch("tensorflow.keras.Model.save", return_value=None)
    @mock.patch("tensorflow.keras.models.load_model", return_value=None)
    @mock.patch("builtins.open", side_effect=mock_open)
    def test_load(self, *mocks):
        dir = os.path.join(_resource_labeler_dir, "regex_model/")
        loaded_model = RegexModel.load_from_disk(dir)
        self.assertIsInstance(loaded_model, RegexModel)

        self.assertEqual(
            mock_model_parameters["encapsulators"],
            loaded_model._parameters["encapsulators"],
        )
        self.assertEqual(
            mock_model_parameters["regex_patterns"],
            loaded_model._parameters["regex_patterns"],
        )


class TestRegexModelInvalidPatterns(unittest.TestCase):
    """Tests for invalid regex pattern handling in ``RegexModel``."""

    def setUp(self):
        self.label_mapping = {
            "PAD": 0,
            "UNKNOWN": 1,
            "ADDRESS": 2,
        }

    def test_invalid_regex_string_raises(self):
        """A pattern that fails ``re.compile`` should raise ``ValueError``."""
        parameters = {
            "regex_patterns": {"UNKNOWN": ["[unclosed"]},
            "encapsulators": {"start": "", "end": ""},
            "ignore_case": True,
            "default_label": "UNKNOWN",
        }
        with self.assertRaisesRegex(ValueError, "not a valid regex"):
            RegexModel(self.label_mapping, parameters)

    def test_pattern_with_unknown_label_raises(self):
        """A pattern keyed on a label not in the label mapping must raise."""
        parameters = {
            "regex_patterns": {"NOT_A_LABEL": [r"\w"]},
            "encapsulators": {"start": "", "end": ""},
            "ignore_case": True,
            "default_label": "UNKNOWN",
        }
        with self.assertRaisesRegex(ValueError, "not found in the label_mapping"):
            RegexModel(self.label_mapping, parameters)

    def test_patterns_value_not_a_list_raises(self):
        """A pattern entry that isn't a list must raise."""
        parameters = {
            "regex_patterns": {"UNKNOWN": r"\w"},  # str, not list
            "encapsulators": {"start": "", "end": ""},
            "ignore_case": True,
            "default_label": "UNKNOWN",
        }
        with self.assertRaisesRegex(ValueError, "must be a list of regex patterns"):
            RegexModel(self.label_mapping, parameters)

    def test_unaccepted_parameter_raises(self):
        """Unknown parameters should raise ``ValueError``."""
        parameters = {
            "regex_patterns": {"UNKNOWN": [r"\w"]},
            "encapsulators": {"start": "", "end": ""},
            "ignore_case": True,
            "default_label": "UNKNOWN",
            "not_a_param": 1,
        }
        with self.assertRaisesRegex(ValueError, "not an accepted parameter"):
            RegexModel(self.label_mapping, parameters)

    def test_encapsulator_missing_keys_raises(self):
        """Encapsulators must include both 'start' and 'end' keys."""
        parameters = {
            "regex_patterns": {"UNKNOWN": [r"\w"]},
            "encapsulators": {"start": ""},  # missing 'end'
            "ignore_case": True,
            "default_label": "UNKNOWN",
        }
        with self.assertRaisesRegex(
            ValueError, "must be a dict with keys 'start' and 'end'"
        ):
            RegexModel(self.label_mapping, parameters)


class TestRegexModelPredictBehavior(unittest.TestCase):
    """Tests for the ``predict`` behavior of ``RegexModel``."""

    def setUp(self):
        self.label_mapping = {
            "PAD": 0,
            "UNKNOWN": 1,
            "ADDRESS": 2,
        }

    def _model(self, regex_patterns=None, ignore_case=True, default_label="UNKNOWN"):
        parameters = {
            "regex_patterns": regex_patterns or {},
            "encapsulators": {"start": "", "end": ""},
            "ignore_case": ignore_case,
            "default_label": default_label,
        }
        return RegexModel(self.label_mapping, parameters)

    def test_empty_string_input_returns_empty_prediction(self):
        """An empty string produces a (0, num_labels) prediction array."""
        model = self._model({"PAD": [r"\W"], "UNKNOWN": [r"\w"]})
        out = model.predict([""], verbose=False)
        self.assertEqual(len(out["pred"]), 1)
        self.assertEqual(out["pred"][0].shape, (0, 3))

    def test_default_label_assignment_when_no_match(self):
        """Characters with no pattern match are tagged with default label."""
        model = self._model({"ADDRESS": [r"X"]}, default_label="UNKNOWN")
        out = model.predict(["abc"], verbose=False)
        pred = out["pred"][0]
        # No 'X' present -> all rows are 'UNKNOWN' = index 1
        self.assertTrue(np.array_equal(pred[:, 1], np.ones(3)))
        self.assertTrue(np.all(pred[:, 0] == 0))
        self.assertTrue(np.all(pred[:, 2] == 0))

    def test_ignore_case_true_matches_uppercase_pattern(self):
        """``ignore_case=True`` lets a lowercase pattern match uppercase text."""
        model = self._model({"ADDRESS": ["abc"]}, ignore_case=True)
        out = model.predict(["ABC"], verbose=False)
        pred = out["pred"][0]
        # ADDRESS = index 2, default UNKNOWN = index 1
        self.assertTrue(np.all(pred[:, 2] == 1))
        self.assertTrue(np.all(pred[:, 1] == 0))

    def test_ignore_case_false_skips_mismatched_case(self):
        """``ignore_case=False`` keeps casing strict."""
        model = self._model({"ADDRESS": ["abc"]}, ignore_case=False)
        out = model.predict(["ABC"], verbose=False)
        pred = out["pred"][0]
        # Pattern did not match -> default label UNKNOWN = index 1 everywhere
        self.assertTrue(np.all(pred[:, 1] == 1))
        self.assertTrue(np.all(pred[:, 2] == 0))

    def test_multiple_patterns_per_label(self):
        """A label may have multiple patterns - any one matching tags chars."""
        model = self._model({"ADDRESS": ["aaa", "bbb"]})
        out = model.predict(["aaa bbb"], verbose=False)
        pred = out["pred"][0]
        # 'aaa' at positions 0..2 -> ADDRESS
        # ' ' at 3 -> default (UNKNOWN)
        # 'bbb' at 4..6 -> ADDRESS
        self.assertTrue(np.array_equal(pred[0:3, 2], np.ones(3)))
        self.assertEqual(pred[3, 1], 1)
        self.assertTrue(np.array_equal(pred[4:7, 2], np.ones(3)))

    def test_compiled_regex_patterns_accepted_by_validator(self):
        """Pre-compiled ``re.Pattern`` objects must pass parameter validation."""
        import re as _re

        compiled = _re.compile(r"\d+")
        parameters = {
            "regex_patterns": {"ADDRESS": [compiled]},
            "encapsulators": {"start": "", "end": ""},
            "ignore_case": True,
            "default_label": "UNKNOWN",
        }
        # Should not raise: the validator accepts both strings and patterns.
        model = RegexModel(self.label_mapping, parameters)
        self.assertEqual(model._parameters["regex_patterns"]["ADDRESS"][0], compiled)

    def test_character_class_pattern(self):
        """Patterns with character classes should match correctly."""
        model = self._model({"ADDRESS": [r"[0-9]+"]})
        out = model.predict(["x123y"], verbose=False)
        pred = out["pred"][0]
        self.assertEqual(pred[0, 1], 1)
        self.assertTrue(np.all(pred[1:4, 2] == 1))
        self.assertEqual(pred[4, 1], 1)

    def test_overlapping_patterns_later_label_wins(self):
        """Iteration order means later patterns overwrite earlier label tags."""
        model = self._model({"PAD": [r"\w+"], "ADDRESS": [r"\w+"]})
        out = model.predict(["hello"], verbose=False)
        pred = out["pred"][0]
        # Both PAD and ADDRESS regexes match - the second (ADDRESS=2) overwrites
        self.assertTrue(np.all(pred[:, 2] == 1))

    def test_confidence_normalization(self):
        """show_confidences=True yields rows that sum to 1."""
        model = self._model({"PAD": [r"\W"], "UNKNOWN": [r"\w"]})
        out = model.predict(["hi!"], show_confidences=True, verbose=False)
        self.assertIn("conf", out)
        for conf in out["conf"]:
            # Each row sums to 1
            row_sums = conf.sum(axis=1)
            self.assertTrue(np.allclose(row_sums, np.ones_like(row_sums)))

    def test_encapsulator_application(self):
        """Configured encapsulators wrap each pattern before compilation."""
        parameters = {
            "regex_patterns": {"ADDRESS": [r"\d+"]},
            "encapsulators": {
                "start": r"(?<![\w])",
                "end": r"(?![\w])",
            },
            "ignore_case": True,
            "default_label": "UNKNOWN",
        }
        model = RegexModel(self.label_mapping, parameters)
        # 'a123b' has 123 bracketed by word characters -> encapsulator blocks
        # the match; '123' standalone should match.
        out = model.predict(["a123b 123"], verbose=False)
        pred = out["pred"][0]
        # The '123' inside 'a123b' should NOT be labeled ADDRESS
        self.assertTrue(np.all(pred[1:4, 2] == 0))
        # The standalone '123' at positions 6..8 should be labeled ADDRESS
        self.assertTrue(np.all(pred[6:9, 2] == 1))

    def test_handles_many_samples(self):
        """Stress test: many small inputs should be processed without errors."""
        model = self._model({"PAD": [r"\W"], "UNKNOWN": [r"\w"]})
        data = ["hello"] * 250  # exercises the predictions list-doubling logic
        out = model.predict(data, verbose=False)
        self.assertEqual(len(out["pred"]), 250)
        for pred in out["pred"]:
            # Every char is a word char -> labeled UNKNOWN (index 1)
            self.assertEqual(pred.shape, (5, 3))
            self.assertTrue(np.all(pred[:, 1] == 1))

    def test_unicode_input_processed(self):
        """Unicode strings should be processed character-by-character."""
        model = self._model({"PAD": [r"\W"], "UNKNOWN": [r"\w"]})
        out = model.predict(["héllo"], verbose=False)
        pred = out["pred"][0]
        self.assertEqual(pred.shape, (5, 3))
        # Every code-point is a word char in unicode-aware regex
        self.assertTrue(np.all(pred[:, 1] == 1))

    def test_multiline_text_processed(self):
        """Newlines in text are non-word characters and are tagged accordingly."""
        model = self._model({"PAD": [r"\W"], "UNKNOWN": [r"\w"]})
        out = model.predict(["a\nb"], verbose=False)
        pred = out["pred"][0]
        self.assertEqual(pred.shape, (3, 3))
        # 'a' -> UNKNOWN(1), '\n' -> PAD(0), 'b' -> UNKNOWN(1)
        self.assertEqual(pred[0, 1], 1)
        self.assertEqual(pred[1, 0], 1)
        self.assertEqual(pred[2, 1], 1)

    def test_verbose_false_silences_logging(self):
        """verbose=False should suppress logger.info output."""
        model = self._model({"PAD": [r"\W"], "UNKNOWN": [r"\w"]})
        with self.assertRaisesRegex(AssertionError, "no logs of level INFO or higher"):
            with self.assertLogs("DataProfiler.labelers.regex_model", level="INFO"):
                model.predict(["hi"], verbose=False)

    def test_zero_length_pattern_does_not_crash(self):
        """A zero-length pattern (e.g. ``\\b``) should not crash predict."""
        model = self._model({"ADDRESS": [r"\b"]}, default_label="UNKNOWN")
        # Should produce a prediction equal in length to the input
        out = model.predict(["hello world"], verbose=False)
        self.assertEqual(out["pred"][0].shape, (11, 3))


class TestRegexModelLifecycle(unittest.TestCase):
    """Lifecycle / behavior tests independent of disk I/O."""

    def setUp(self):
        self.label_mapping = {
            "PAD": 0,
            "UNKNOWN": 1,
            "ADDRESS": 2,
        }

    def test_default_parameters_set_when_none(self):
        """Default parameters apply when ``parameters`` is None."""
        model = RegexModel(self.label_mapping)
        self.assertIn("regex_patterns", model._parameters)
        self.assertIn("encapsulators", model._parameters)
        self.assertIn("ignore_case", model._parameters)
        self.assertIn("default_label", model._parameters)
        self.assertEqual(model._parameters["default_label"], "UNKNOWN")
        self.assertTrue(model._parameters["ignore_case"])

    def test_predict_with_default_parameters_uses_default_label(self):
        """With no patterns configured, every char takes the default label."""
        model = RegexModel(self.label_mapping)
        out = model.predict(["abc"], verbose=False)
        pred = out["pred"][0]
        # UNKNOWN is index 1
        self.assertTrue(np.all(pred[:, 1] == 1))

    def test_num_labels_reflects_mapping_count(self):
        """``num_labels`` should be the number of unique encodings."""
        model = RegexModel(self.label_mapping)
        # PAD, UNKNOWN, ADDRESS -> 3 unique
        self.assertEqual(model.num_labels, 3)


if __name__ == "__main__":
    unittest.main()

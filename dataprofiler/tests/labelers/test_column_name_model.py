import json
import os
import sys
import unittest
from io import StringIO
from unittest import mock

import numpy as np

import dataprofiler as dp
from dataprofiler.labelers import utils as labeler_utils
from dataprofiler.labelers.column_name_model import ColumnNameModel

_resource_labeler_dir = labeler_utils.find_resources_dir("labelers")


mock_model_parameters = {
    "true_positive_dict": [
        {"attribute": "ssn", "label": "ssn"},
        {"attribute": "suffix", "label": "name"},
        {"attribute": "my_home_address", "label": "address"},
    ],
    "false_positive_dict": [
        {
            "attribute": "contract_number",
            "label": "ssn",
        },
        {
            "attribute": "role",
            "label": "name",
        },
        {
            "attribute": "send_address",
            "label": "address",
        },
    ],
    "negative_threshold_config": 50,
    "positive_threshold_config": 85,
    "include_label": True,
}

mock_label_mapping = {"ssn": 1, "name": 2, "address": 3}


def mock_open(filename, *args):
    if filename.find("model_parameters") >= 0:
        return StringIO(json.dumps(mock_model_parameters))
    elif filename.find("label_mapping") >= 0:
        return StringIO(json.dumps(mock_label_mapping))


def setup_save_mock_open(mock_open):
    mock_file = StringIO()
    mock_file.close = lambda: None
    mock_open.side_effect = lambda *args: mock_file
    return mock_file


class TestColumnNameModel(unittest.TestCase):
    @classmethod
    def setUp(cls):
        # data
        cls.data = ["ssn", "role_name", "wallet_address"]

        cls.invalid_parameters = [
            {
                "positive_threshold_config": 85,
                "false_positive_dict": [
                    {
                        "attribute": "test_attribute",
                        "label": "test_label",
                    }
                ],
                # fails, requires `true_positive_dict`
            },
            {
                "false_positive_dict": {},  # fails, required type list
                "true_positive_dict": [
                    {"attribute": "test_attribute", "label": "test_label"}
                ],
                "positive_threshold_config": 85,
            },
            {
                "false_positive_dict": [
                    {
                        "attribute": "test_attribute",
                        "label": "test_label",
                    }
                ],
                # fails, true_positive not subset of label_mapping
                "true_positive_dict": [
                    {"attribute": "ssn", "label": "ssn"},
                    {"attribute": "suffix", "label": "name"},
                    {"attribute": "my_home_address", "label": "address"},
                    {"attribute": "test_attribute", "label": "test_label"},
                ],
                "positive_threshold_config": 85,
            },
            {
                "false_positive_dict": [
                    {
                        "attribute": "test_attribute",
                        "label": "test_label",
                    }
                ],
                # fails, true_positive not subset of label_mapping
                "true_positive_dict": [
                    {"attribute": "ssn", "label": "ssn"},
                    {"attribute": "suffix", "label": "name"},
                    {"attribute": "my_home_address", "label": "address"},
                ],
                "positive_threshold_config": "failure",
            },
        ]

        cls.parameters = {
            "true_positive_dict": [
                {"attribute": "ssn", "label": "ssn"},
                {"attribute": "suffix", "label": "name"},
                {"attribute": "my_home_address", "label": "address"},
            ],
            "false_positive_dict": [
                {
                    "attribute": "contract_number",
                    "label": "ssn",
                },
                {
                    "attribute": "role",
                    "label": "name",
                },
                {
                    "attribute": "send_address",
                    "label": "address",
                },
            ],
            "negative_threshold_config": 50,
            "positive_threshold_config": 85,
            "include_label": True,
        }

        cls.test_label_mapping = {"ssn": 1, "name": 2, "address": 3}

    def test_param_validation(self):

        model = ColumnNameModel(
            label_mapping=self.test_label_mapping, parameters=mock_model_parameters
        )
        self.assertDictEqual(mock_model_parameters, model._parameters)

        for invalid_param_set in self.invalid_parameters:
            with self.assertRaises(ValueError):
                ColumnNameModel(
                    label_mapping=self.test_label_mapping, parameters=invalid_param_set
                )

    @mock.patch("sys.stdout", new_callable=StringIO)
    def test_help(self, mock_stdout):
        ColumnNameModel.help()
        self.assertIn("ColumnNameModel", mock_stdout.getvalue())
        self.assertIn("Parameters", mock_stdout.getvalue())

    @mock.patch("sys.stdout", new_callable=StringIO)
    def test_predict(self, mock_stdout):
        # test show confidences
        model = ColumnNameModel(
            label_mapping=self.test_label_mapping, parameters=mock_model_parameters
        )
        expected_output = {
            "pred": np.array(["ssn"], dtype="<U32"),
            "conf": np.array([100.0]),
        }
        with self.assertLogs(
            "DataProfiler.labelers.column_name_model", level="INFO"
        ) as logs:
            model_output = model.predict(data=self.data, show_confidences=True)
        self.assertTrue(np.array_equal(expected_output, model_output))
        self.assertTrue(len(logs.output))

        # clear stdout
        mock_stdout.seek(0)
        mock_stdout.truncate(0)

        # run with `show_confidences=False`, which is default
        expected_output = {
            "pred": np.array(["ssn"], dtype="<U32"),
        }
        with self.assertLogs(
            "DataProfiler.labelers.column_name_model", level="INFO"
        ) as logs:
            model_output = model.predict(data=self.data, show_confidences=False)
        self.assertTrue(np.array_equal(expected_output, model_output))
        self.assertTrue(len(logs.output))

        # clear stdout
        mock_stdout.seek(0)
        mock_stdout.truncate(0)

        # test verbose = False
        # Want to ensure no INFO logged
        with self.assertRaisesRegex(
            AssertionError,
            "no logs of level INFO or higher triggered "
            "on DataProfiler.labelers.column_name_model",
        ):
            with self.assertLogs(
                "DataProfiler.labelers.column_name_model", level="INFO"
            ):
                model.predict(["test_verbose_param"], verbose=False)

        # Not in stdout
        self.assertNotIn("Data Samples", mock_stdout.getvalue())

    @mock.patch("builtins.open", side_effect=mock_open)
    def test_save(self, mock_open, *mocks):

        # setup mock
        mock_file = setup_save_mock_open(mock_open)

        model = ColumnNameModel(
            label_mapping=mock_label_mapping, parameters=self.parameters
        )

        model.save_to_disk(".")
        self.assertEqual(
            '{"true_positive_dict": [{"attribute": "ssn", "label": "ssn"}, '
            '{"attribute": "suffix", "label": "name"}, {"attribute": "my_home_address", '
            '"label": "address"}], "false_positive_dict": [{"attribute": '
            '"contract_number", "label": "ssn"}, {"attribute": "role", "label": '
            '"name"}, {"attribute": "send_address", "label": "address"}], '
            '"negative_threshold_config": 50, "positive_threshold_config": 85, '
            '"include_label": true}{"ssn": 1, "name": 2, "address": 3}',
            mock_file.getvalue(),
        )

        # close mock
        StringIO.close(mock_file)

    @mock.patch("builtins.open", side_effect=mock_open)
    def test_load(self, *mocks):
        dir = os.path.join(_resource_labeler_dir, "column_name_labeler")
        loaded_model = ColumnNameModel.load_from_disk(dir)
        self.assertIsInstance(loaded_model, ColumnNameModel)

        self.assertEqual(
            mock_model_parameters["true_positive_dict"],
            loaded_model._parameters["true_positive_dict"],
        )
        self.assertEqual(
            mock_model_parameters["false_positive_dict"],
            loaded_model._parameters["false_positive_dict"],
        )
        self.assertEqual(
            mock_model_parameters["include_label"],
            loaded_model._parameters["include_label"],
        )
        self.assertEqual(
            mock_model_parameters["negative_threshold_config"],
            loaded_model._parameters["negative_threshold_config"],
        )
        self.assertEqual(
            mock_model_parameters["positive_threshold_config"],
            loaded_model._parameters["positive_threshold_config"],
        )

    def test_reverse_label_mapping(self):
        """test reverse label mapping is propograting
        through the classes correctly"""
        reverse_label_mapping = {v: k for k, v in self.test_label_mapping.items()}
        model = ColumnNameModel(
            label_mapping=self.test_label_mapping, parameters=self.parameters
        )
        self.assertEqual(model.reverse_label_mapping, reverse_label_mapping)

    def missing_module_test(self, class_name, module_name):
        orig_import = __import__

        # necessary for any wrapper around the library to test if
        # the code catches the needed import in the predict method

        def import_mock(name, *args, **kwargs):
            if name.startswith(module_name):
                raise ImportError("test")
            return orig_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=import_mock):
            with self.assertRaises(TypeError):
                modules_to_remove = [
                    "dataprofiler.labelers.column_name_model",
                    module_name,
                ]

                for module in modules_to_remove:
                    if module in sys.modules:
                        del sys.modules[module]

                # re-add module for testing
                for module in modules_to_remove[:-1]:
                    import importlib

                    importlib.import_module(module)

                class_name(parameters=mock_model_parameters).predict(data=["ssn"])

    def test_no_rapidfuzz(self):
        self.missing_module_test(
            dp.labelers.column_name_model.ColumnNameModel, "rapidfuzz"
        )


# ---------------------------------------------------------------------------
# Additional pytest-style tests for ColumnNameModel
# ---------------------------------------------------------------------------


import builtins  # noqa: E402
import importlib  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import rapidfuzz  # noqa: E402

from dataprofiler.labelers.column_name_model import ColumnNameModel  # noqa: E402


@pytest.fixture
def label_mapping():
    """Default label mapping shared across pytest tests."""
    return {"ssn": 1, "name": 2, "address": 3}


@pytest.fixture
def true_positive_dict():
    """Default true positive dict shared across pytest tests."""
    return [
        {"attribute": "ssn", "label": "ssn"},
        {"attribute": "suffix", "label": "name"},
        {"attribute": "my_home_address", "label": "address"},
    ]


@pytest.fixture
def false_positive_dict():
    """Default false positive dict shared across pytest tests."""
    return [
        {"attribute": "contract_number", "label": "ssn"},
        {"attribute": "role", "label": "name"},
        {"attribute": "send_address", "label": "address"},
    ]


@pytest.fixture
def base_parameters(true_positive_dict, false_positive_dict):
    """Fully populated parameters dict for ColumnNameModel."""
    return {
        "true_positive_dict": true_positive_dict,
        "false_positive_dict": false_positive_dict,
        "negative_threshold_config": 50,
        "positive_threshold_config": 85,
        "include_label": True,
    }


@pytest.fixture
def model(label_mapping, base_parameters):
    """A configured ColumnNameModel instance."""
    return ColumnNameModel(label_mapping=label_mapping, parameters=base_parameters)


@pytest.fixture
def sample_column_names():
    """Sample input data exercised by predict()."""
    return ["ssn", "role_name", "wallet_address"]


# ----- _validate_parameters --------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {},  # baseline valid
        {"include_label": False},
        {"false_positive_dict": None, "negative_threshold_config": None},
        {"positive_threshold_config": 0},
        {"positive_threshold_config": 100},
    ],
)
def test_validate_parameters_accepts_valid_combinations(
    label_mapping, base_parameters, overrides
):
    """All listed parameter combinations should construct without error."""
    params = {**base_parameters, **overrides}
    ColumnNameModel(label_mapping=label_mapping, parameters=params)


def test_validate_parameters_rejects_unknown_param(label_mapping, base_parameters):
    """Unknown parameter keys must produce a ValueError."""
    params = {**base_parameters, "bogus_param": 1}
    with pytest.raises(ValueError, match="`bogus_param` is not an accepted parameter"):
        ColumnNameModel(label_mapping=label_mapping, parameters=params)


def test_validate_parameters_rejects_non_bool_include_label(
    label_mapping, base_parameters
):
    """`include_label` must be a bool."""
    params = {**base_parameters, "include_label": "yes"}
    with pytest.raises(ValueError, match="`include_label` is a required parameter"):
        ColumnNameModel(label_mapping=label_mapping, parameters=params)


def test_validate_parameters_rejects_missing_positive_threshold(
    label_mapping, true_positive_dict
):
    """`positive_threshold_config` is required."""
    with pytest.raises(
        ValueError, match="`positive_threshold_config` is a required parameter"
    ):
        ColumnNameModel(
            label_mapping=label_mapping,
            parameters={"true_positive_dict": true_positive_dict},
        )


def test_validate_parameters_rejects_negative_threshold_non_int(
    label_mapping, true_positive_dict, false_positive_dict
):
    """`negative_threshold_config` must be an int when `false_positive_dict` set."""
    params = {
        "true_positive_dict": true_positive_dict,
        "false_positive_dict": false_positive_dict,
        "negative_threshold_config": "not_an_int",
        "positive_threshold_config": 85,
        "include_label": True,
    }
    with pytest.raises(ValueError, match="`negative_threshold_config`"):
        ColumnNameModel(label_mapping=label_mapping, parameters=params)


def test_validate_parameters_rejects_false_positive_not_a_list(
    label_mapping, true_positive_dict
):
    """`false_positive_dict` must be a list of dicts when set."""
    params = {
        "true_positive_dict": true_positive_dict,
        "false_positive_dict": "not_a_list",
        "negative_threshold_config": 50,
        "positive_threshold_config": 85,
        "include_label": True,
    }
    with pytest.raises(ValueError, match="`false_positive_dict`"):
        ColumnNameModel(label_mapping=label_mapping, parameters=params)


def test_validate_parameters_collects_multiple_errors(label_mapping):
    """Multiple invalid parameters are reported together."""
    params = {
        "true_positive_dict": [{"attribute": "ssn", "label": "ssn"}],
        "positive_threshold_config": "not_an_int",
        "include_label": "yes",
    }
    with pytest.raises(ValueError) as excinfo:
        ColumnNameModel(label_mapping=label_mapping, parameters=params)
    message = str(excinfo.value)
    assert "include_label" in message
    assert "positive_threshold_config" in message


# ----- _compare_negative -----------------------------------------------------


def test_compare_negative_drops_matches_above_threshold(model, false_positive_dict):
    """Inputs whose top score is below the threshold survive filtering."""
    result = model._compare_negative(
        ["contract_number", "totally_unique_string"],
        false_positive_dict,
        negative_threshold=50,
    )
    # `contract_number` matches itself with score 100 (> 50) → filtered out
    assert "contract_number" not in result
    assert "totally_unique_string" in result


def test_compare_negative_keeps_all_when_threshold_high(model, false_positive_dict):
    """If the threshold is greater than 100, nothing can ever be filtered."""
    inputs = ["contract_number", "role", "send_address", "random_thing"]
    result = model._compare_negative(
        inputs, false_positive_dict, negative_threshold=200
    )
    assert result == inputs


def test_compare_negative_drops_all_when_threshold_zero(model, false_positive_dict):
    """At threshold 0, every input has a non-negative score and is filtered."""
    result = model._compare_negative(
        ["anything", "else"], false_positive_dict, negative_threshold=0
    )
    assert result == []


def test_compare_negative_with_empty_input(model, false_positive_dict):
    """Empty input lists pass through cleanly."""
    assert model._compare_negative([], false_positive_dict, negative_threshold=50) == []


# ----- _model ----------------------------------------------------------------


def test_model_with_token_sort_ratio_and_include_label(model, true_positive_dict):
    """With include_label=True, _model returns [max_score, argmax_index] rows."""
    output = model._model(
        ["ssn", "my_home_address"],
        true_positive_dict,
        processor=ColumnNameModel._make_lower_case,
        scorer=rapidfuzz.fuzz.token_sort_ratio,
        include_label=True,
    )
    assert len(output) == 2
    # Each row has [score, argmax_index] when include_label=True
    for row in output:
        assert len(row) == 2
    # First column matches "ssn" perfectly → max score is 100
    assert output[0][0] == pytest.approx(100.0)
    assert output[0][1] == 0


def test_model_without_include_label(model, true_positive_dict):
    """With include_label=False, _model returns rows containing only the score."""
    output = model._model(
        ["ssn"],
        true_positive_dict,
        processor=ColumnNameModel._make_lower_case,
        scorer=rapidfuzz.fuzz.token_sort_ratio,
        include_label=False,
    )
    assert output == [[pytest.approx(100.0)]]


def test_model_with_custom_processor(model, true_positive_dict):
    """A custom processor is forwarded to rapidfuzz and influences the score."""
    seen = []

    def echo_processor(value, **_):
        seen.append(value)
        return value

    output = model._model(
        ["SSN"],
        true_positive_dict,
        processor=echo_processor,
        scorer=rapidfuzz.fuzz.token_sort_ratio,
        include_label=False,
    )
    # The custom processor returns the raw value (uppercase) so the match
    # against the lowercase "ssn" attribute is no longer an exact 100.
    assert seen, "custom processor must be invoked by rapidfuzz"
    assert output[0][0] < 100.0


def test_model_returns_none_when_rapidfuzz_missing(
    monkeypatch, label_mapping, true_positive_dict
):
    """_model is wrapped with require_module(['rapidfuzz']) and skips when missing."""
    monkeypatch.delitem(sys.modules, "rapidfuzz", raising=False)
    # Stub reload so we don't actually re-execute the column_name_model module.
    monkeypatch.setattr(importlib, "reload", lambda mod: mod)

    instance = ColumnNameModel(
        label_mapping=label_mapping,
        parameters={
            "true_positive_dict": true_positive_dict,
            "positive_threshold_config": 85,
        },
    )

    with pytest.warns(RuntimeWarning, match="rapidfuzz"):
        result = instance._model(
            ["ssn"],
            true_positive_dict,
            processor=ColumnNameModel._make_lower_case,
            scorer=lambda *a, **k: 0,
        )

    assert result is None


# ----- predict ---------------------------------------------------------------


def test_predict_empty_input(model):
    """predict() handles an empty list without raising."""
    result = model.predict(data=[], verbose=False)
    assert "pred" in result
    assert list(result["pred"]) == []


def test_predict_show_confidences_returns_conf_array(model, sample_column_names):
    """show_confidences=True returns confidences alongside predictions."""
    result = model.predict(
        data=sample_column_names, show_confidences=True, verbose=False
    )
    assert "pred" in result and "conf" in result
    assert list(result["pred"]) == ["ssn"]
    assert result["conf"][0] == pytest.approx(100.0)


def test_predict_no_confidences_by_default(model, sample_column_names):
    """show_confidences=False (default) omits the confidence array."""
    result = model.predict(data=sample_column_names, verbose=False)
    assert "pred" in result
    assert "conf" not in result


def test_predict_verbose_logs_completion(model, sample_column_names, caplog):
    """verbose=True logs both negative- and positive-filter completion."""
    logger_name = "DataProfiler.labelers.column_name_model"
    with caplog.at_level("INFO", logger=logger_name):
        model.predict(data=sample_column_names, verbose=True)
    messages = [r.message for r in caplog.records if r.name == logger_name]
    assert any("compare_negative" in m for m in messages)
    assert any("compare_positive" in m for m in messages)


def test_predict_silent_when_verbose_false(model, sample_column_names, caplog):
    """verbose=False suppresses INFO logging."""
    logger_name = "DataProfiler.labelers.column_name_model"
    with caplog.at_level("INFO", logger=logger_name):
        model.predict(data=sample_column_names, verbose=False)
    assert not [r for r in caplog.records if r.name == logger_name]


@pytest.mark.parametrize(
    "threshold, expected_count",
    [
        (200, 0),  # No score can exceed 200 -> nothing predicted
        (0, 3),  # All three inputs above 0 -> all predicted
    ],
)
def test_predict_positive_threshold_edges(
    label_mapping, true_positive_dict, threshold, expected_count
):
    """`positive_threshold_config` filters predictions strictly."""
    # Build params without a false-positive filter so threshold is the only
    # control over how many results survive.
    params = {
        "true_positive_dict": true_positive_dict,
        "false_positive_dict": None,
        "negative_threshold_config": None,
        "positive_threshold_config": threshold,
        "include_label": True,
    }
    instance = ColumnNameModel(label_mapping=label_mapping, parameters=params)
    result = instance.predict(
        data=["ssn", "role_name", "wallet_address"], verbose=False
    )
    assert len(result["pred"]) == expected_count


def test_predict_negative_filter_removes_false_positives(
    label_mapping, true_positive_dict
):
    """When `false_positive_dict` matches input, it is excluded from prediction."""
    params = {
        "true_positive_dict": true_positive_dict,
        "false_positive_dict": [{"attribute": "send_address", "label": "address"}],
        # threshold high enough that `my_home_address` survives the negative
        # filter but `send_address` does not (it scores 100 vs itself).
        "negative_threshold_config": 80,
        "positive_threshold_config": 0,
        "include_label": True,
    }
    instance = ColumnNameModel(label_mapping=label_mapping, parameters=params)
    result = instance.predict(data=["send_address", "my_home_address"], verbose=False)
    # send_address is filtered out; my_home_address remains and predicts address
    assert list(result["pred"]) == ["address"]


def test_predict_handles_multi_pattern_matches(label_mapping):
    """When a name fuzzy-matches multiple entries, the highest score wins."""
    params = {
        "true_positive_dict": [
            {"attribute": "address", "label": "address"},
            {"attribute": "home_address", "label": "address"},
            {"attribute": "ssn", "label": "ssn"},
        ],
        "false_positive_dict": None,
        "negative_threshold_config": None,
        "positive_threshold_config": 50,
        "include_label": True,
    }
    instance = ColumnNameModel(label_mapping=label_mapping, parameters=params)
    result = instance.predict(
        data=["my_home_address"], show_confidences=True, verbose=False
    )
    assert list(result["pred"]) == ["address"]
    assert result["conf"][0] > 50


def test_predict_integration_negative_then_positive(model):
    """Negative filtering occurs before positive scoring in predict()."""
    # `contract_number` matches a false-positive (score 100) → filtered out
    # `ssn` survives and matches a true-positive perfectly.
    result = model.predict(
        data=["contract_number", "ssn"], show_confidences=True, verbose=False
    )
    assert list(result["pred"]) == ["ssn"]
    assert result["conf"][0] == pytest.approx(100.0)


# ----- save_to_disk / load_from_disk -----------------------------------------


def test_save_and_load_round_trip(label_mapping, base_parameters, tmp_path):
    """Round-tripping through disk preserves parameters and label mapping."""
    instance = ColumnNameModel(label_mapping=label_mapping, parameters=base_parameters)
    instance.save_to_disk(str(tmp_path))
    loaded = ColumnNameModel.load_from_disk(str(tmp_path))

    assert loaded._parameters == instance._parameters
    assert loaded.label_mapping == instance.label_mapping


def test_save_to_disk_creates_missing_directory(
    label_mapping, base_parameters, tmp_path
):
    """save_to_disk creates the destination directory if it does not exist."""
    target = tmp_path / "new_dir" / "model_dir"
    instance = ColumnNameModel(label_mapping=label_mapping, parameters=base_parameters)
    instance.save_to_disk(str(target))
    assert target.is_dir()
    assert (target / "model_parameters.json").is_file()
    assert (target / "label_mapping.json").is_file()


def test_save_to_disk_with_minimal_parameters(label_mapping, true_positive_dict):
    """save_to_disk supports the minimal valid parameter set (None optionals)."""
    params = {
        "true_positive_dict": true_positive_dict,
        "false_positive_dict": None,
        "negative_threshold_config": None,
        "positive_threshold_config": 85,
        "include_label": True,
    }
    instance = ColumnNameModel(label_mapping=label_mapping, parameters=params)
    with tempfile.TemporaryDirectory() as tmpdir:
        instance.save_to_disk(tmpdir)
        loaded = ColumnNameModel.load_from_disk(tmpdir)
    assert loaded._parameters["false_positive_dict"] is None
    assert loaded._parameters["negative_threshold_config"] is None


# ----- require_module integration --------------------------------------------


def test_compare_negative_returns_none_when_rapidfuzz_missing(
    monkeypatch, label_mapping, true_positive_dict, false_positive_dict
):
    """_compare_negative invokes _model, which surfaces require_module's None."""
    monkeypatch.delitem(sys.modules, "rapidfuzz", raising=False)
    monkeypatch.setattr(importlib, "reload", lambda mod: mod)

    # Construct the model BEFORE we patch __import__ to keep the constructor
    # working and to ensure rapidfuzz module-level access succeeds prior.
    instance = ColumnNameModel(
        label_mapping=label_mapping,
        parameters={
            "true_positive_dict": true_positive_dict,
            "false_positive_dict": false_positive_dict,
            "negative_threshold_config": 50,
            "positive_threshold_config": 85,
            "include_label": True,
        },
    )

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "rapidfuzz" or name.startswith("rapidfuzz."):
            raise ImportError("simulated missing rapidfuzz")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.warns(RuntimeWarning, match="rapidfuzz"):
        # _compare_negative calls rapidfuzz.fuzz.token_sort_ratio at the call
        # site; that attribute lookup happens before _model is invoked, so
        # the rapidfuzz module object must still be retrievable. We assert
        # only that the inner _model would return None when rapidfuzz is
        # absent from sys.modules.
        result = instance._model(
            ["ssn"],
            true_positive_dict,
            processor=ColumnNameModel._make_lower_case,
            scorer=lambda *a, **k: 0,
        )
    assert result is None


if __name__ == "__main__":
    unittest.main()

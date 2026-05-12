"""Extended pytest suite for dataprofiler/labelers/base_model.py.

Covers properties, get_class, help, error paths, and deep-copy behavior
that are not covered by the existing test_base_model.py.
"""

from io import StringIO
from unittest import mock

import pytest

from dataprofiler.labelers import base_model
from dataprofiler.labelers.base_model import BaseModel, BaseTrainableModel


# ---------------------------------------------------------------------------
# Helper: concrete subclass of BaseModel for testing
# ---------------------------------------------------------------------------


def _make_concrete_model_class(name="FakeModel"):
    """Create a concrete BaseModel subclass with abstract methods implemented."""
    attrs = {
        "_validate_parameters": lambda self, parameters: None,
        "_need_to_reconstruct_model": lambda self: False,
        "_construct_model": lambda self: None,
        "_reconstruct_model": lambda self: None,
        "reset_weights": lambda self: None,
        "predict": lambda self, data, batch_size, show_confidences, verbose: {},
        "load_from_disk": classmethod(lambda cls, dirpath: None),
        "save_to_disk": lambda self, dirpath: None,
    }
    return type(name, (BaseModel,), attrs)


@pytest.fixture
def FakeModel():
    return _make_concrete_model_class("FakeModel")


@pytest.fixture
def model(FakeModel):
    return FakeModel(label_mapping={"a": 0, "b": 1, "c": 2}, parameters={})


# ---------------------------------------------------------------------------
# TestBaseModelProperties
# ---------------------------------------------------------------------------


class TestBaseModelProperties:
    def test_label_mapping_returns_dict(self, model):
        mapping = model.label_mapping
        assert isinstance(mapping, dict)
        assert mapping == {"a": 0, "b": 1, "c": 2}

    def test_label_mapping_returns_deep_copy(self, model):
        mapping1 = model.label_mapping
        mapping2 = model.label_mapping
        assert mapping1 == mapping2
        assert mapping1 is not mapping2
        # Mutating the copy shouldn't affect the model
        mapping1["z"] = 99
        assert "z" not in model.label_mapping

    def test_reverse_label_mapping(self, model):
        reverse = model.reverse_label_mapping
        assert reverse == {0: "a", 1: "b", 2: "c"}

    def test_labels_sorted_by_index(self, model):
        labels = model.labels
        assert labels == ["a", "b", "c"]

    def test_labels_sorted_with_non_sequential(self, FakeModel):
        m = FakeModel(label_mapping={"x": 5, "y": 1, "z": 3}, parameters={})
        labels = m.labels
        assert labels == ["y", "z", "x"]

    def test_num_labels(self, model):
        # num_labels = max(values) + 1
        assert model.num_labels == 3

    def test_num_labels_non_zero_start(self, FakeModel):
        m = FakeModel(label_mapping={"a": 1, "b": 2}, parameters={})
        assert m.num_labels == 3  # max(2) + 1

    def test_empty_label_mapping_returns_empty_dict(self, FakeModel):
        m = FakeModel(label_mapping={"a": 0}, parameters={})
        # Manually clear label mapping to test edge case
        m._label_mapping = {}
        assert m.label_mapping == {}


# ---------------------------------------------------------------------------
# TestGetClass
# ---------------------------------------------------------------------------


class TestGetClass:
    def test_get_existing_subclass_regex(self):
        cls = BaseModel.get_class("RegexModel")
        assert cls is not None
        assert cls.__name__ == "RegexModel"

    def test_get_existing_subclass_case_insensitive(self):
        cls = BaseModel.get_class("regexmodel")
        assert cls is not None
        assert cls.__name__ == "RegexModel"

    def test_get_existing_subclass_column_name(self):
        cls = BaseModel.get_class("ColumnNameModel")
        assert cls is not None
        assert cls.__name__ == "ColumnNameModel"

    def test_get_nonexistent_returns_none(self):
        cls = BaseModel.get_class("NonExistentModel12345")
        assert cls is None


# ---------------------------------------------------------------------------
# TestHelp
# ---------------------------------------------------------------------------


class TestHelp:
    def test_help_prints_output(self, FakeModel, capsys):
        # Need a validate_parameters with proper docstring for help() to parse
        def _validate_parameters(self, parameters):
            """
            Validate the parameters.

            :param parameters:
                test_param1
                test_param2
            :type parameters: dict
            :return: None
            """
            pass

        FakeModel._validate_parameters = _validate_parameters
        FakeModel.help()
        captured = capsys.readouterr()
        assert "FakeModel" in captured.out
        assert "Parameters:" in captured.out

    def test_help_includes_class_name(self, capsys):
        from dataprofiler.labelers.regex_model import RegexModel

        RegexModel.help()
        captured = capsys.readouterr()
        assert "RegexModel" in captured.out
        assert "Parameters:" in captured.out


# ---------------------------------------------------------------------------
# TestGetParameters extended
# ---------------------------------------------------------------------------


class TestGetParametersExtended:
    def test_get_all_includes_label_mapping(self, model):
        params = model.get_parameters()
        assert "label_mapping" in params
        assert params["label_mapping"] == {"a": 0, "b": 1, "c": 2}

    def test_get_specific_param(self, FakeModel):
        m = FakeModel(label_mapping={"a": 0}, parameters={"lr": 0.01, "epochs": 10})
        params = m.get_parameters(param_list=["lr"])
        assert params == {"lr": 0.01}
        assert "epochs" not in params

    def test_get_label_mapping_param(self, model):
        params = model.get_parameters(param_list=["label_mapping"])
        assert params == {"label_mapping": {"a": 0, "b": 1, "c": 2}}

    def test_invalid_param_raises_value_error(self, model):
        with pytest.raises(ValueError, match="does not exist as a parameter"):
            model.get_parameters(param_list=["nonexistent_param"])

    def test_returns_deep_copy(self, FakeModel):
        m = FakeModel(label_mapping={"a": 0}, parameters={"lr": 0.01})
        params1 = m.get_parameters()
        params2 = m.get_parameters()
        assert params1 == params2
        params1["lr"] = 999
        assert m.get_parameters()["lr"] == 0.01


# ---------------------------------------------------------------------------
# TestAddLabel extended
# ---------------------------------------------------------------------------


class TestAddLabelExtended:
    def test_add_new_label_increments_index(self, model):
        model.add_label("d")
        assert model._label_mapping["d"] == 3

    def test_add_label_with_same_as(self, model):
        model.add_label("d", same_as="a")
        assert model._label_mapping["d"] == model._label_mapping["a"]

    def test_add_existing_label_warns(self, model):
        with pytest.warns(UserWarning, match="already exists"):
            model.add_label("a")

    def test_add_empty_string_raises(self, model):
        with pytest.raises(TypeError, match="`label` must be a str"):
            model.add_label("")

    def test_add_non_string_label_raises(self, model):
        with pytest.raises(TypeError, match="`label` must be a str"):
            model.add_label(123)

    def test_add_none_label_raises(self, model):
        with pytest.raises(TypeError, match="`label` must be a str"):
            model.add_label(None)

    def test_add_non_string_same_as_raises(self, model):
        with pytest.raises(TypeError, match="`same_as` must be a str"):
            model.add_label("d", same_as=123)

    def test_add_same_as_nonexistent_raises(self, model):
        with pytest.raises(ValueError, match="did not exist"):
            model.add_label("d", same_as="nonexistent")


# ---------------------------------------------------------------------------
# TestSetLabelMapping extended
# ---------------------------------------------------------------------------


class TestSetLabelMappingExtended:
    def test_set_from_dict(self, model):
        model.set_label_mapping({"x": 0, "y": 1})
        assert model._label_mapping == {"x": 0, "y": 1}

    def test_set_from_list(self, model):
        model.set_label_mapping(["x", "y", "z"])
        # Default requires_zero_mapping is False, so starts at 1
        assert model._label_mapping == {"x": 1, "y": 2, "z": 3}

    def test_set_empty_dict_raises(self, model):
        with pytest.raises(TypeError, match="non-empty encoding dict"):
            model.set_label_mapping({})

    def test_set_empty_list_raises(self, model):
        with pytest.raises(TypeError, match="non-empty encoding dict"):
            model.set_label_mapping([])

    def test_set_none_raises(self, model):
        with pytest.raises(TypeError, match="non-empty encoding dict"):
            model.set_label_mapping(None)

    def test_set_non_dict_non_list_raises(self, model):
        with pytest.raises(TypeError, match="non-empty encoding dict"):
            model.set_label_mapping(42)

    def test_creates_deep_copy(self, model):
        original = {"x": 0, "y": 1}
        model.set_label_mapping(original)
        original["z"] = 2
        assert "z" not in model._label_mapping


# ---------------------------------------------------------------------------
# TestConvertLabelsToLabelMapping
# ---------------------------------------------------------------------------


class TestConvertLabelsToLabelMapping:
    def test_dict_passthrough(self):
        labels = {"a": 10, "b": 20}
        result = BaseModel._convert_labels_to_label_mapping(labels, requires_zero_mapping=False)
        assert result == {"a": 10, "b": 20}

    def test_list_with_zero_mapping(self):
        labels = ["a", "b", "c"]
        result = BaseModel._convert_labels_to_label_mapping(labels, requires_zero_mapping=True)
        assert result == {"a": 0, "b": 1, "c": 2}

    def test_list_without_zero_mapping(self):
        labels = ["a", "b", "c"]
        result = BaseModel._convert_labels_to_label_mapping(labels, requires_zero_mapping=False)
        assert result == {"a": 1, "b": 2, "c": 3}


# ---------------------------------------------------------------------------
# TestEquality
# ---------------------------------------------------------------------------


class TestEquality:
    def test_equal_models(self):
        Cls = _make_concrete_model_class("EqModel1")
        m1 = Cls(label_mapping={"a": 0}, parameters={"x": 1})
        m2 = Cls(label_mapping={"a": 0}, parameters={"x": 1})
        assert m1 == m2

    def test_not_equal_different_class(self):
        Cls1 = _make_concrete_model_class("EqModelA")
        Cls2 = _make_concrete_model_class("EqModelB")
        m1 = Cls1(label_mapping={"a": 0}, parameters={"x": 1})
        m2 = Cls2(label_mapping={"a": 0}, parameters={"x": 1})
        assert m1 != m2

    def test_not_equal_different_params(self):
        Cls = _make_concrete_model_class("EqModel3")
        m1 = Cls(label_mapping={"a": 0}, parameters={"x": 1})
        m2 = Cls(label_mapping={"a": 0}, parameters={"x": 2})
        assert m1 != m2

    def test_not_equal_different_labels(self):
        Cls = _make_concrete_model_class("EqModel4")
        m1 = Cls(label_mapping={"a": 0}, parameters={"x": 1})
        m2 = Cls(label_mapping={"b": 0}, parameters={"x": 1})
        assert m1 != m2

    def test_not_equal_non_basemodel(self):
        Cls = _make_concrete_model_class("EqModel5")
        m1 = Cls(label_mapping={"a": 0}, parameters={})
        assert m1 != "not a model"
        assert m1 != 42


# ---------------------------------------------------------------------------
# TestAutoSubRegistrationMeta
# ---------------------------------------------------------------------------


class TestAutoSubRegistrationMeta:
    def test_concrete_subclass_registered(self):
        Cls = _make_concrete_model_class("RegisteredTestModel")
        result = BaseModel.get_class("RegisteredTestModel")
        assert result is Cls

    def test_abstract_class_not_registered(self):
        # BaseModel itself is abstract and should not be registered
        result = BaseModel.get_class("BaseModel")
        assert result is None


# ---------------------------------------------------------------------------
# TestInitSubclass
# ---------------------------------------------------------------------------


class TestInitSubclass:
    def test_subclass_auto_registers(self):
        Cls = _make_concrete_model_class("AutoRegTestModel")
        result = BaseModel.get_class("AutoRegTestModel")
        assert result is Cls


# ---------------------------------------------------------------------------
# TestBaseTrainableModel
# ---------------------------------------------------------------------------


class TestBaseTrainableModel:
    def test_is_abstract(self):
        # BaseTrainableModel should not be instantiable directly
        assert hasattr(BaseTrainableModel, "__abstractmethods__")
        assert len(BaseTrainableModel.__abstractmethods__) > 0

    def test_fit_is_abstract(self):
        assert "fit" in BaseTrainableModel.__abstractmethods__

    def test_inherits_from_base_model(self):
        assert issubclass(BaseTrainableModel, BaseModel)

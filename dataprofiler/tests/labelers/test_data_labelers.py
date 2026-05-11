import json
import os
import unittest
from io import StringIO
from unittest import mock

import numpy as np
import pandas as pd

import dataprofiler as dp
from dataprofiler.data_readers.csv_data import AVROData, CSVData, JSONData, ParquetData
from dataprofiler.labelers import data_processing
from dataprofiler.labelers.base_model import BaseModel, BaseTrainableModel
from dataprofiler.labelers.data_labelers import BaseDataLabeler, TrainableDataLabeler

test_root_path = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


def setup_save_mock_open(mock_open):
    mock_file = StringIO()
    mock_file.close = lambda: None
    mock_open.side_effect = lambda *args: mock_file
    return mock_file


class TestDataLabelerTrainer(unittest.TestCase):
    def test_train_method_exists(self):

        self.assertTrue(hasattr(dp, "train_structured_labeler"))

        with mock.patch("dataprofiler.train_structured_labeler") as mock_obj:
            dp.train_structured_labeler(None)
            self.assertEqual(mock_obj.call_args, mock.call(None))

    def test_accepted_inputs(self):
        with self.assertRaisesRegex(
            TypeError,
            "Input data must be either a "
            "`pd.DataFrame` or a `data_profiler.Data` "
            "and not of type `TextData`.",
        ):
            dp.train_structured_labeler(None)

        with self.assertRaisesRegex(TypeError, "The output dirpath must be a string."):
            dp.train_structured_labeler(pd.DataFrame([]), save_dirpath=0)

        with self.assertRaisesRegex(ValueError, "`default_label` must be a string."):
            dp.train_structured_labeler(pd.DataFrame([]), default_label=1)

        # doesn't accept text data
        text_data = dp.Data(data="test", data_type="text")
        with self.assertRaisesRegex(
            TypeError,
            "Input data must be either a "
            "`pd.DataFrame` or a `data_profiler.Data` "
            "and not of type `TextData`.",
        ):
            dp.train_structured_labeler(text_data)

        with self.assertRaisesRegex(
            ValueError, "The `save_dirpath` is not valid or not " "accessible."
        ):
            dp.train_structured_labeler(pd.DataFrame([]), save_dirpath="/a/test")

        # default label not in the label mapping
        data = {"LABEL1": ["word1", "word2"], "LABEL2": ["word3", "word4"]}
        df = pd.DataFrame(data=data)

        with self.assertRaisesRegex(
            ValueError,
            "The `default_label` of UNKNOWN must " "exist in the label mapping.",
        ):
            dp.train_structured_labeler(df)

        try:
            data = {"UNKNOWN": ["Beep", "Boop"], "PERSON": ["GRANT", "MENSHENG"]}
            df = pd.DataFrame(data=data)
            dp.train_structured_labeler(df)

            fake_data = dp.Data(data=df, data_type="csv")
            dp.train_structured_labeler(fake_data)

            fake_data = dp.Data(data=df, data_type="json")
            dp.train_structured_labeler(fake_data)

            fake_data = dp.Data(data=df, data_type="parquet")
            dp.train_structured_labeler(fake_data)

        except Exception as e:
            self.fail(str(e))

        # set default label to be in label mapping
        data = {"LABEL1": ["word1", "word2"], "LABEL2": ["word3", "word4"]}
        df = pd.DataFrame(data=data)

        try:
            default_label = "LABEL1"
            data_labeler = dp.train_structured_labeler(df, default_label=default_label)
            self.assertTrue(default_label in data_labeler.label_mapping)
            self.assertEqual(
                default_label, data_labeler.model._parameters["default_label"]
            )
        except Exception as e:
            self.fail(str(e))


class TestDataLabeler(unittest.TestCase):
    @mock.patch(
        "dataprofiler.labelers.data_labelers." "BaseDataLabeler._load_data_labeler"
    )
    def test_load_data_labeler(self, *mocks):
        # error if no labeler specified
        with self.assertRaisesRegex(
            TypeError,
            r"__new__\(\) missing 1 required positional" r" argument: \'labeler_type\'",
        ):
            data_labeler = dp.DataLabeler()

        # error if no labeler specified
        with self.assertRaisesRegex(
            ValueError,
            r"No DataLabeler class types matched the "
            r"input, `fake_labeler`. Allowed types "
            r"\[\'structured\', \'unstructured\'\].",
        ):
            data_labeler = dp.DataLabeler(labeler_type="fake_labeler")

        # test loads a structured data labeler
        data_labeler = dp.DataLabeler(labeler_type="structured")
        self.assertIsInstance(data_labeler, BaseDataLabeler)

        # test loads an unstructured data labeler
        data_labeler = dp.DataLabeler(labeler_type="unstructured")
        self.assertIsInstance(data_labeler, BaseDataLabeler)

    @mock.patch("tensorflow.keras.models.load_model")
    def test_load_from_library(self, *mocks):
        data_labeler = dp.DataLabeler.load_from_library("structured_model")
        self.assertIsInstance(data_labeler, BaseDataLabeler)
        # Testing to ensure _default_model_loc is set correctly
        self.assertEqual("structured_model", data_labeler._default_model_loc)

        data_labeler = dp.DataLabeler.load_from_library(
            "structured_model", trainable=True
        )
        self.assertIsInstance(data_labeler, TrainableDataLabeler)
        # Testing to ensure _default_model_loc is set correctly
        self.assertEqual("structured_model", data_labeler._default_model_loc)

    @mock.patch("tensorflow.keras.models.load_model")
    def test_load_from_disk(self, *mocks):
        from dataprofiler.labelers import utils as labeler_utils

        default_labeler_dir = str(
            labeler_utils.find_resources_dir("labelers/structured_model")
        )

        data_labeler = dp.DataLabeler.load_from_disk(default_labeler_dir)
        self.assertIsInstance(data_labeler, BaseDataLabeler)

        data_labeler = dp.DataLabeler.load_from_disk(
            default_labeler_dir, trainable=True
        )
        self.assertIsInstance(data_labeler, TrainableDataLabeler)

    def test_load_with_components(self):
        preprocessor = mock.Mock(spec=data_processing.BaseDataPreprocessor)
        model = mock.Mock(spec=BaseModel)
        postprocessor = mock.Mock(spec=data_processing.BaseDataPostprocessor)

        data_labeler = dp.DataLabeler.load_with_components(
            preprocessor, model, postprocessor
        )
        self.assertIsInstance(data_labeler, BaseDataLabeler)

        model = mock.Mock(spec=BaseTrainableModel)
        data_labeler = dp.DataLabeler.load_with_components(
            preprocessor, model, postprocessor, trainable=True
        )
        self.assertIsInstance(data_labeler, TrainableDataLabeler)

    def test_check_and_return_valid_data_format(self):
        # test incorrect fit_or_predict value
        with self.assertRaisesRegex(
            ValueError, "`fit_or_predict` must equal " "`fit` or `predict`"
        ):
            BaseDataLabeler._check_and_return_valid_data_format([], "oops")

        # test incorrect data type
        with self.assertRaisesRegex(
            TypeError,
            "Data must be imported using the"
            " data_readers, pd.DataFrames, "
            "np.ndarrays, or lists.",
        ):
            BaseDataLabeler._check_and_return_valid_data_format("oops")

        # test proper conversion of 2 dimensional structured data
        two_dim = [["this", "is"], ["two", "dimensions"]]
        two_dim_pred = np.array(["this", "is", "two", "dimensions"])
        # for fit
        self.assertTrue(
            np.array_equal(
                np.array(two_dim),
                BaseDataLabeler._check_and_return_valid_data_format(
                    two_dim, fit_or_predict="fit"
                ),
            )
        )
        self.assertTrue(
            np.array_equal(
                np.array(two_dim),
                BaseDataLabeler._check_and_return_valid_data_format(
                    pd.DataFrame(two_dim), fit_or_predict="fit"
                ),
            )
        )
        self.assertTrue(
            np.array_equal(
                np.array(two_dim),
                BaseDataLabeler._check_and_return_valid_data_format(
                    np.array(two_dim), fit_or_predict="fit"
                ),
            )
        )
        # for predict
        self.assertTrue(
            np.array_equal(
                two_dim_pred,
                BaseDataLabeler._check_and_return_valid_data_format(
                    two_dim, fit_or_predict="predict"
                ),
            )
        )
        self.assertTrue(
            np.array_equal(
                two_dim_pred,
                BaseDataLabeler._check_and_return_valid_data_format(
                    pd.DataFrame(two_dim), fit_or_predict="predict"
                ),
            )
        )
        self.assertTrue(
            np.array_equal(
                two_dim_pred,
                BaseDataLabeler._check_and_return_valid_data_format(
                    np.array(two_dim), fit_or_predict="predict"
                ),
            )
        )

        # test proper conversion of 1 dimensional data
        one_dim = ["this", "is", "one", "dimension"]
        one_dim_pred = np.array(one_dim)
        # for fit
        self.assertTrue(
            np.array_equal(
                np.array(one_dim),
                BaseDataLabeler._check_and_return_valid_data_format(
                    one_dim, fit_or_predict="fit"
                ),
            )
        )
        self.assertTrue(
            np.array_equal(
                np.array(one_dim),
                BaseDataLabeler._check_and_return_valid_data_format(
                    pd.Series(one_dim), fit_or_predict="fit"
                ),
            )
        )
        self.assertTrue(
            np.array_equal(
                np.array(one_dim),
                BaseDataLabeler._check_and_return_valid_data_format(
                    np.array(one_dim), fit_or_predict="fit"
                ),
            )
        )
        # for predict
        self.assertTrue(
            np.array_equal(
                one_dim_pred,
                BaseDataLabeler._check_and_return_valid_data_format(
                    one_dim, fit_or_predict="predict"
                ),
            )
        )
        self.assertTrue(
            np.array_equal(
                one_dim_pred,
                BaseDataLabeler._check_and_return_valid_data_format(
                    pd.DataFrame(one_dim), fit_or_predict="predict"
                ),
            )
        )
        self.assertTrue(
            np.array_equal(
                one_dim_pred,
                BaseDataLabeler._check_and_return_valid_data_format(
                    np.array(one_dim), fit_or_predict="predict"
                ),
            )
        )

        # test proper conversion of unstructured labels
        labels = [
            [(0, 4, "UNKNOWN"), (4, 10, "ADDRESS")],
            [(0, 5, "SSN"), (5, 8, "UNKNOWN")],
        ]
        validated_labels = BaseDataLabeler._check_and_return_valid_data_format(labels)
        self.assertIsInstance(validated_labels, np.ndarray)
        self.assertEqual(len(validated_labels), 2)
        self.assertEqual(len(validated_labels[0]), 2)
        self.assertEqual(len(validated_labels[0][0]), 3)
        self.assertEqual(validated_labels[0][0][0], 0)
        self.assertEqual(validated_labels[0][1][1], 10)
        self.assertEqual(validated_labels[1][0][2], "SSN")

        # test proper conversion of data reader objects
        for dt in ["csv", "json", "parquet"]:
            data_obj = dp.Data(data=pd.DataFrame(two_dim), data_type=dt)
            val = BaseDataLabeler._check_and_return_valid_data_format(data_obj)
            self.assertTrue(np.array_equal(np.array(two_dim), val))


label_encoding = {
    "encoder": {
        "PAD": 0,
        "CITY": 1,  # SAME AS UNKNOWN
        "UNKNOWN": 1,
        "ADDRESS": 2,
        "PERSON": 3,
    },
    "decoder": {0: "PAD", 1: "UNKNOWN", 2: "ADDRESS", 3: "PERSON"},
    "count": 4,
}


unstruct_data_labeler_parameters = {
    "model": {"class": "CharacterLevelCnnModel", "parameters": {}},
    "label_mapping": {
        "PAD": 0,
        "CITY": 1,  # SAME AS UNKNOWN
        "UNKNOWN": 1,
        "ADDRESS": 2,
        "PERSON": 3,
    },
    "preprocessor": {"class": "CharPreprocessor"},
    "postprocessor": {"class": "CharPostprocessor"},
}


struct_data_labeler_parameters = {
    "model": {"class": "CharacterLevelCnnModel", "parameters": {}},
    "label_mapping": {
        "PAD": 0,
        "CITY": 1,  # SAME AS UNKNOWN
        "UNKNOWN": 1,
        "ADDRESS": 2,
        "PERSON": 3,
    },
    "preprocessor": {"class": "StructCharPreprocessor"},
    "postprocessor": {"class": "StructCharPostprocessor"},
}


def mock_open(filename, *args):
    if filename.find("model_parameters.json") >= 0:
        return StringIO("{}")
    elif filename.find("label_mapping.json") >= 0:
        return StringIO(json.dumps(label_encoding["encoder"]))
    elif filename.find("data_labeler_parameters") >= 0:
        if filename.find("unstructured_model") >= 0:
            return StringIO(json.dumps(unstruct_data_labeler_parameters))
        elif filename.find("structured_model") >= 0:
            return StringIO(json.dumps(struct_data_labeler_parameters))
        else:
            return StringIO("{}")
    elif filename.find("preprocessor_parameters") >= 0:
        return StringIO("{}")
    elif filename.find("postprocessor_parameters") >= 0:
        return StringIO("{}")


@mock.patch("tensorflow.keras.models.load_model")
@mock.patch("builtins.open", side_effect=mock_open)
class TestLoadedDataLabeler(unittest.TestCase):
    def test_has_public_functions(self, *args):
        public_functions = [
            "predict",
            "save_to_disk",
            "load_with_components",
            "load_from_disk",
        ]

        for func in public_functions:
            self.assertTrue(hasattr(BaseDataLabeler, func))

    @staticmethod
    def _setup_mock_load_model(mock_load_model):
        mock_load_model.return_value = mock.Mock()

    def test_load_labeler(self, mock_open, mock_load_model):

        # TODO: Mock exist functions

        self._setup_mock_load_model(mock_load_model)

        # load default
        data_labeler = dp.DataLabeler(labeler_type="structured")

        self.assertDictEqual(
            label_encoding["encoder"], struct_data_labeler_parameters["label_mapping"]
        )
        self.assertIsInstance(
            data_labeler.preprocessor, data_processing.BaseDataPreprocessor
        )
        self.assertIsInstance(
            data_labeler.postprocessor, data_processing.BaseDataPostprocessor
        )

    def test_invalid_data_formats(self, mock_open, mock_load_model):
        def _invalid_check(data):
            with self.assertRaisesRegex(
                TypeError,
                "Data must be imported using the "
                "data_readers, pd.DataFrames, "
                "np.ndarrays, or lists.",
            ):
                BaseDataLabeler._check_and_return_valid_data_format(data)

        invalid_data = ["string", 1, None, dict()]
        print("\nInvalid Data Checks:")
        for data in invalid_data:
            print(f"\tChecking data format: {str(type(data))}")
            _invalid_check(data)

            # cannot predict dict
            _invalid_check(data=None)

            # cannot predict dict
            _invalid_check(data={})

    def test_valid_fit_data_formats(self, mock_open, mock_load_model):
        def _valid_check(data):
            try:
                print(f"\tChecking data format: {str(type(data))}")
                data = BaseDataLabeler._check_and_return_valid_data_format(
                    data, fit_or_predict="fit"
                )
            except Exception as e:
                self.fail("Exception raised on input of accepted types.")
            return data

        valid_data = [
            CSVData(data=pd.DataFrame([])),
            JSONData(data=pd.DataFrame([])),
            ParquetData(data=pd.DataFrame([])),
            AVROData(data=pd.DataFrame([])),
            pd.DataFrame([]),
            list(),
            np.array([]),
        ]
        print("\nValid Data Fit Checks:")
        for data in valid_data:
            data = _valid_check(data)
            self.assertIsInstance(data, np.ndarray)

    def test_valid_predict_data_formats(self, mock_open, mock_load_model):
        def _valid_check(data):
            try:
                print(f"\tChecking data format: {str(type(data))}")
                data = BaseDataLabeler._check_and_return_valid_data_format(
                    data, fit_or_predict="predict"
                )
            except Exception as e:
                self.fail("Exception raised on input of accepted types.")
            return data

        valid_data = [
            CSVData(data=pd.DataFrame([])),
            JSONData(data=pd.DataFrame([])),
            ParquetData(data=pd.DataFrame([])),
            AVROData(data=pd.DataFrame([])),
            pd.DataFrame([]),
            list(),
            np.array([]),
            pd.Series([], dtype=object),
        ]
        print("\nValid Data Predict Checks:")
        for data in valid_data:
            data = _valid_check(data)
            self.assertTrue(
                isinstance(data, np.ndarray)
                or isinstance(data, pd.Series)
                or isinstance(data, pd.DataFrame)
            )

    def test_set_labels(self, mock_open, mock_load_model):

        # setup
        self._setup_mock_load_model(mock_load_model)
        data_labeler = dp.DataLabeler(labeler_type="structured")
        data_labeler._model = mock.Mock()
        data_labeler._model.set_label_mapping.return_value = None

        # test require pad true
        data_labeler._model.requires_zero_mapping = True
        data_labeler.set_labels(["a", "b"])
        data_labeler._model.set_label_mapping.assert_called_with(
            label_mapping=["a", "b"]
        )

        # test require pad false
        data_labeler._model.requires_zero_mapping = False
        data_labeler.set_labels(["a", "b"])
        data_labeler._model.set_label_mapping.assert_called_with(
            label_mapping=["a", "b"]
        )

    def test_equality(self, mock_open, mock_load_model):
        self._setup_mock_load_model(mock_load_model)

        struct_data_labeler1 = dp.DataLabeler(labeler_type="structured")
        struct_data_labeler2 = dp.DataLabeler(labeler_type="structured")
        unstruct_data_labeler1 = dp.DataLabeler(labeler_type="unstructured")
        unstruct_data_labeler2 = dp.DataLabeler(labeler_type="unstructured")

        # Assert they are equal
        self.assertEqual(struct_data_labeler1, struct_data_labeler2)
        self.assertEqual(unstruct_data_labeler1, unstruct_data_labeler2)

        # Assert they are unequal because of type
        self.assertNotEqual(struct_data_labeler1, unstruct_data_labeler1)

        # Assert they are unequal because of _label_encoding
        struct_data_labeler1.set_labels(["UNKNOWN", "b", "c"])
        self.assertNotEqual(struct_data_labeler1, struct_data_labeler2)

    @mock.patch("sys.stdout", new_callable=StringIO)
    def test_help(self, mock_stdout, *mock):
        data_labeler = dp.DataLabeler(labeler_type="structured")
        data_labeler.help()

        self.assertIn("Process Input Format", mock_stdout.getvalue())
        self.assertIn("Process Output Format:", mock_stdout.getvalue())
        self.assertIn("Parameters", mock_stdout.getvalue())

    @mock.patch(
        "dataprofiler.labelers.data_labelers." "BaseDataLabeler._load_data_labeler"
    )
    def test_save_labeler(self, mock_load_data_labeler, mock_open, mock_load_model):

        # setup mocks
        mock_file = setup_save_mock_open(mock_open)

        base_data_labeler = BaseDataLabeler("fake_path")
        base_data_labeler._model = mock.Mock()
        base_data_labeler._preprocessor = mock.Mock()
        base_data_labeler._postprocessor = mock.Mock()

        base_data_labeler.save_to_disk("test")

        self.assertEqual(
            '{"model": {"class": "Mock"}, "preprocessor": {"class": "Mock"}, '
            '"postprocessor": {"class": "Mock"}}',
            mock_file.getvalue(),
        )
        mock_open.assert_called_with("test/data_labeler_parameters.json", "w")
        base_data_labeler._model.save_to_disk.assert_called_with("test")
        base_data_labeler._preprocessor.save_to_disk.assert_called_with("test")
        base_data_labeler._postprocessor.save_to_disk.assert_called_with("test")

        # close mock
        StringIO.close(mock_file)

    def test_load_with_components(self, *mocks):

        mock_preprocessor = mock.Mock(spec=data_processing.BaseDataPreprocessor)
        mock_preprocessor._parameters = {"test": 1}
        mock_postprocessor = mock.Mock(spec=data_processing.BaseDataPostprocessor)
        mock_postprocessor._parameters = {"test": 2}
        mock_model = mock.Mock(spec=BaseTrainableModel)
        mock_model._parameters = {"test": 3}

        data_labeler = BaseDataLabeler.load_with_components(
            preprocessor=mock_preprocessor,
            model=mock_model,
            postprocessor=mock_postprocessor,
        )

        self.assertIsInstance(data_labeler, BaseDataLabeler)
        self.assertEqual("CustomDataLabeler", data_labeler.__class__.__name__)
        self.assertEqual(mock_preprocessor, data_labeler.preprocessor)
        self.assertEqual({"test": 1}, data_labeler.preprocessor._parameters)
        self.assertEqual(mock_model, data_labeler.model)
        self.assertEqual({"test": 3}, data_labeler.model._parameters)
        self.assertEqual(mock_postprocessor, data_labeler.postprocessor)
        self.assertEqual({"test": 2}, data_labeler.postprocessor._parameters)


class TestDataLabelerNoMock(unittest.TestCase):
    def test_multi_labelers(self, *mocks):
        """
        Test Multiple labelers called consecutively.
        :return:
        """
        data = dp.Data(
            data=pd.DataFrame([12, 2, 3, 4, 5]).astype(str), data_type="parquet"
        )
        data2 = dp.Data(data=pd.DataFrame(["atest", "b", "c"]), data_type="csv")

        structured_labeler_1 = dp.DataLabeler(labeler_type="structured")
        structured_labeler_1.predict(data)
        unstructured_labeler = dp.DataLabeler(labeler_type="unstructured")
        unstructured_labeler._label_encoding = {
            "PAD": 0,
            "CITY": 1,  # SAME AS UNKNOWN
            "UNKNOWN": 1,
            "ADDRESS": 2,
            "BAN": 3,
            "CREDIT_CARD": 4,
            "EMAIL_ADDRESS": 5,
            "UUID": 6,
            "HASH_OR_KEY": 7,
            "IPV4": 8,
            "IPV6": 9,
            "MAC_ADDRESS": 10,
            "NAME": 11,  # SAME AS PERSON
            "PERSON": 11,
            "PHONE_NUMBER": 12,
            "SSN": 13,
            "URL": 14,
            "DATETIME": 15,
            "INTEGER_BIG": 16,  # SAME AS INTEGER
            "INTEGER": 16,
            "FLOAT": 17,
            "QUANTITY": 18,
            "ORDINAL": 19,
        }

        unstructured_labeler.predict(data)
        structured_labeler_2 = dp.DataLabeler(labeler_type="structured")
        structured_labeler_2.predict(data2)


class TestTrainDataLabeler(unittest.TestCase):
    def test_has_public_functions(self, *args):
        public_functions = [
            "predict",
            "save_to_disk",
            "load_from_disk",
            "load_with_components",
            "fit",
        ]

        for func in public_functions:
            self.assertTrue(hasattr(TrainableDataLabeler, func))

    def test_non_trainable_model_error(self):
        mock_model = mock.Mock(spec=BaseModel)
        data_labeler = TrainableDataLabeler()

        with self.assertRaisesRegex(
            ValueError, "`model` must have a fit " "function to be trainable."
        ):
            data_labeler.set_model(mock_model)

    def test_load_with_components(self):
        mock_preprocessor = mock.Mock(spec=data_processing.BaseDataPreprocessor)
        mock_preprocessor._parameters = {"test": 1}
        mock_postprocessor = mock.Mock(spec=data_processing.BaseDataPostprocessor)
        mock_postprocessor._parameters = {"test": 2}

        # assert raises error with non-trainable model
        mock_model = mock.Mock(spec=BaseModel)

        with self.assertRaisesRegex(
            ValueError, "`model` must have a fit " "function to be trainable."
        ):
            data_labeler = TrainableDataLabeler.load_with_components(
                preprocessor=mock_preprocessor,
                model=mock_model,
                postprocessor=mock_postprocessor,
            )

        # assert functional with trainable model
        mock_model = mock.Mock(spec=BaseTrainableModel)
        mock_model._parameters = {"test": 3}

        data_labeler = TrainableDataLabeler.load_with_components(
            preprocessor=mock_preprocessor,
            model=mock_model,
            postprocessor=mock_postprocessor,
        )

        self.assertTrue(hasattr(data_labeler, "fit"))
        self.assertEqual("CustomTrainableDataLabeler", data_labeler.__class__.__name__)
        self.assertEqual(mock_preprocessor, data_labeler.preprocessor)
        self.assertEqual({"test": 1}, data_labeler.preprocessor._parameters)
        self.assertEqual(mock_model, data_labeler.model)
        self.assertEqual({"test": 3}, data_labeler.model._parameters)
        self.assertEqual(mock_postprocessor, data_labeler.postprocessor)
        self.assertEqual({"test": 2}, data_labeler.postprocessor._parameters)


class TestBaseDataLabelerInitialization(unittest.TestCase):
    """Initialization-related tests for the BaseDataLabeler."""

    def test_invalid_dirpath_type_raises(self):
        """A non-string ``dirpath`` should raise ``ValueError`` at init."""
        with self.assertRaisesRegex(ValueError, "`dirpath` must be a file directory"):
            BaseDataLabeler(dirpath=123)

    def test_factory_unknown_labeler_type_raises(self):
        """``DataLabeler`` factory rejects unknown ``labeler_type`` values."""
        with self.assertRaisesRegex(
            ValueError, "No DataLabeler class types matched the input"
        ):
            dp.DataLabeler(labeler_type="nope")


class TestDataLabelerPipelineHelpers(unittest.TestCase):
    """Tests for set_preprocessor / set_model / set_postprocessor helpers."""

    def _make_labeler(self):
        # Construct an empty BaseDataLabeler without loading from disk.
        labeler = BaseDataLabeler.__new__(BaseDataLabeler)
        labeler._preprocessor = None
        labeler._model = None
        labeler._postprocessor = None
        return labeler

    def test_set_preprocessor_type_error_on_invalid(self):
        """``set_preprocessor`` requires a BaseDataPreprocessor instance."""
        labeler = self._make_labeler()
        with self.assertRaisesRegex(TypeError, "preprocessor"):
            labeler.set_preprocessor("not a preprocessor")

    def test_set_model_type_error_on_invalid(self):
        """``set_model`` requires a BaseModel instance."""
        labeler = self._make_labeler()
        with self.assertRaisesRegex(TypeError, "BaseModel"):
            labeler.set_model("not a model")

    def test_set_postprocessor_type_error_on_invalid(self):
        """``set_postprocessor`` requires a BaseDataPostprocessor instance."""
        labeler = self._make_labeler()
        with self.assertRaisesRegex(TypeError, "postprocessor"):
            labeler.set_postprocessor("not a postprocessor")

    def test_set_preprocessor_accepts_valid_instance(self):
        """``set_preprocessor`` should accept a valid mock instance."""
        labeler = self._make_labeler()
        pre = mock.Mock(spec=data_processing.BaseDataPreprocessor)
        labeler.set_preprocessor(pre)
        self.assertIs(labeler._preprocessor, pre)

    def test_set_model_accepts_valid_instance(self):
        """``set_model`` should accept a valid mock model instance."""
        labeler = self._make_labeler()
        model = mock.Mock(spec=BaseModel)
        labeler.set_model(model)
        self.assertIs(labeler._model, model)

    def test_set_postprocessor_accepts_valid_instance(self):
        """``set_postprocessor`` should accept a valid mock instance."""
        labeler = self._make_labeler()
        post = mock.Mock(spec=data_processing.BaseDataPostprocessor)
        labeler.set_postprocessor(post)
        self.assertIs(labeler._postprocessor, post)


class TestDataLabelerSetParams(unittest.TestCase):
    """Tests for ``BaseDataLabeler.set_params``."""

    def _make_labeler(self, with_components=True):
        labeler = BaseDataLabeler.__new__(BaseDataLabeler)
        if with_components:
            labeler._preprocessor = mock.Mock(spec=data_processing.BaseDataPreprocessor)
            labeler._preprocessor._parameters = {"a": 1}
            labeler._model = mock.Mock(spec=BaseModel)
            labeler._model._parameters = {"b": 2}
            labeler._postprocessor = mock.Mock(
                spec=data_processing.BaseDataPostprocessor
            )
            labeler._postprocessor._parameters = {"c": 3}
        else:
            labeler._preprocessor = None
            labeler._model = None
            labeler._postprocessor = None
        return labeler

    def test_invalid_params_dict_raises(self):
        """``set_params`` must reject inputs that aren't valid pipeline dicts."""
        labeler = self._make_labeler()
        with self.assertRaisesRegex(ValueError, "params dict must have"):
            labeler.set_params(None)
        with self.assertRaisesRegex(ValueError, "params dict must have"):
            labeler.set_params({"bogus": {}})

    def test_param_for_unset_component_raises(self):
        """Setting params for a component that isn't set must raise."""
        labeler = self._make_labeler(with_components=False)
        with self.assertRaisesRegex(ValueError, "were not set in the DataLabeler"):
            labeler.set_params({"preprocessor": {"default_label": "X"}})

    def test_valid_params_propagate_to_components(self):
        """Valid params should call set_params on each component."""
        labeler = self._make_labeler()
        labeler.check_pipeline = mock.Mock()
        params = {
            "preprocessor": {"default_label": "X"},
            "model": {"default_label": "X"},
            "postprocessor": {"default_label": "X"},
        }
        labeler.set_params(params)
        labeler._preprocessor.set_params.assert_called_with(default_label="X")
        labeler._model.set_params.assert_called_with(default_label="X")
        labeler._postprocessor.set_params.assert_called_with(default_label="X")
        labeler.check_pipeline.assert_called_once()


class TestDataLabelerPredictPipeline(unittest.TestCase):
    """End-to-end orchestration tests for ``BaseDataLabeler.predict``."""

    def _build_pipeline(self):
        preprocessor = mock.Mock(spec=data_processing.BaseDataPreprocessor)
        preprocessor.process.return_value = ["preprocessed"]
        preprocessor._parameters = {}
        model = mock.Mock(spec=BaseModel)
        model.predict.return_value = {"pred": "model_pred"}
        model._parameters = {}
        model.label_mapping = {"PAD": 0, "UNKNOWN": 1}
        postprocessor = mock.Mock(spec=data_processing.BaseDataPostprocessor)
        postprocessor.process.return_value = {"pred": "post_pred"}
        postprocessor._parameters = {}
        return preprocessor, model, postprocessor

    def test_predict_invokes_all_pipeline_components(self):
        """``predict`` should chain preprocessor -> model -> postprocessor."""
        preprocessor, model, postprocessor = self._build_pipeline()
        labeler = BaseDataLabeler.load_with_components(
            preprocessor=preprocessor, model=model, postprocessor=postprocessor
        )
        # Skip pipeline parameter compatibility check for this orchestration
        # test; we only care about the call sequence.
        labeler.check_pipeline = mock.Mock()
        out = labeler.predict(["sample_a", "sample_b"], batch_size=4, verbose=False)
        preprocessor.process.assert_called_once()
        model.predict.assert_called_once()
        postprocessor.process.assert_called_once()
        # Model receives the preprocessor output and the batch_size
        model_call = model.predict.call_args
        self.assertEqual(model_call.args[0], ["preprocessed"])
        self.assertEqual(model_call.args[1], 4)
        # Postprocessor receives the model output
        post_args = postprocessor.process.call_args.args
        self.assertEqual(post_args[1], {"pred": "model_pred"})
        # Final return value is the postprocessor's output
        self.assertEqual(out, {"pred": "post_pred"})

    def test_predict_with_show_confidences_option(self):
        """``predict_options['show_confidences']`` is propagated to the model."""
        preprocessor, model, postprocessor = self._build_pipeline()
        labeler = BaseDataLabeler.load_with_components(
            preprocessor=preprocessor, model=model, postprocessor=postprocessor
        )
        labeler.check_pipeline = mock.Mock()
        labeler.predict(
            ["x"],
            batch_size=8,
            predict_options={"show_confidences": True},
            verbose=False,
        )
        model.predict.assert_called_once()
        kwargs = model.predict.call_args.kwargs
        self.assertTrue(kwargs["show_confidences"])

    def test_predict_with_different_batch_sizes(self):
        """The configured batch size should be passed to model and preprocessor."""
        for batch_size in (1, 16, 64):
            preprocessor, model, postprocessor = self._build_pipeline()
            labeler = BaseDataLabeler.load_with_components(
                preprocessor=preprocessor,
                model=model,
                postprocessor=postprocessor,
            )
            labeler.check_pipeline = mock.Mock()
            labeler.predict(["one"], batch_size=batch_size, verbose=False)
            # preprocess receives explicit batch_size via kw
            pre_kwargs = preprocessor.process.call_args.kwargs
            self.assertEqual(pre_kwargs.get("batch_size"), batch_size)
            # model receives batch_size as second positional arg
            self.assertEqual(model.predict.call_args.args[1], batch_size)

    def test_predict_invalid_data_raises_type_error(self):
        """Invalid data formats are rejected before the pipeline runs."""
        preprocessor, model, postprocessor = self._build_pipeline()
        labeler = BaseDataLabeler.load_with_components(
            preprocessor=preprocessor, model=model, postprocessor=postprocessor
        )
        with self.assertRaisesRegex(TypeError, "Data must be imported"):
            labeler.predict("a_string", verbose=False)


class TestTrainableDataLabelerFitValidation(unittest.TestCase):
    """Argument validation for ``TrainableDataLabeler.fit``."""

    def _build_labeler(self):
        preprocessor = mock.Mock(spec=data_processing.BaseDataPreprocessor)
        preprocessor._parameters = {}
        postprocessor = mock.Mock(spec=data_processing.BaseDataPostprocessor)
        postprocessor._parameters = {}
        model = mock.Mock(spec=BaseTrainableModel)
        model._parameters = {}
        model.label_mapping = {"PAD": 0, "UNKNOWN": 1}
        return TrainableDataLabeler.load_with_components(
            preprocessor=preprocessor, model=model, postprocessor=postprocessor
        )

    def test_fit_empty_data_raises(self):
        """Empty x/y should raise ``ValueError``."""
        labeler = self._build_labeler()
        labeler.check_pipeline = mock.Mock()
        with self.assertRaisesRegex(ValueError, "No data or labels"):
            labeler.fit(x=[], y=[])

    def test_fit_mismatched_lengths_raises(self):
        """Mismatched x/y lengths should raise ``ValueError``."""
        labeler = self._build_labeler()
        labeler.check_pipeline = mock.Mock()
        with self.assertRaisesRegex(ValueError, "same length"):
            labeler.fit(x=["a", "b"], y=["A"])

    def test_fit_invalid_validation_split_raises(self):
        """Invalid validation_split values are rejected."""
        labeler = self._build_labeler()
        labeler.check_pipeline = mock.Mock()
        with self.assertRaisesRegex(ValueError, "`validation_split`"):
            labeler.fit(x=["a"], y=["A"], validation_split=1.0)
        with self.assertRaisesRegex(ValueError, "`validation_split`"):
            labeler.fit(x=["a"], y=["A"], validation_split=-0.1)


class TestDataLabelerSaveToDisk(unittest.TestCase):
    """``save_to_disk`` dispatches to each component."""

    @mock.patch(
        "dataprofiler.labelers.data_labelers." "BaseDataLabeler._load_data_labeler"
    )
    def test_save_to_disk_dispatches_to_components(self, _mock_load):
        labeler = BaseDataLabeler("ignored_path")
        labeler._model = mock.Mock(spec=BaseModel)
        labeler._preprocessor = mock.Mock(spec=data_processing.BaseDataPreprocessor)
        labeler._postprocessor = mock.Mock(spec=data_processing.BaseDataPostprocessor)

        with mock.patch("builtins.open", mock.mock_open()):
            labeler.save_to_disk("/tmp/does_not_matter")

        labeler._model.save_to_disk.assert_called_with("/tmp/does_not_matter")
        labeler._preprocessor.save_to_disk.assert_called_with("/tmp/does_not_matter")
        labeler._postprocessor.save_to_disk.assert_called_with("/tmp/does_not_matter")


class TestTrainableDataLabelerComponentValidation(unittest.TestCase):
    """``TrainableDataLabeler.set_model`` requires a trainable model."""

    def test_set_model_requires_fit_method(self):
        labeler = TrainableDataLabeler()
        with self.assertRaisesRegex(ValueError, "must have a fit function"):
            labeler.set_model(mock.Mock(spec=BaseModel))

    def test_set_model_accepts_trainable_model(self):
        labeler = TrainableDataLabeler()
        trainable_model = mock.Mock(spec=BaseTrainableModel)
        # Should not raise
        labeler.set_model(trainable_model)
        self.assertIs(labeler._model, trainable_model)

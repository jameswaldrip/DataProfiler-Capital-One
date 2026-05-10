import os
import tempfile
import unittest

import networkx as nx

from dataprofiler.data_readers.graph_data import GraphData

test_root_path = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


class TestGraphDataInit(unittest.TestCase):
    def test_init_defaults(self):
        gd = GraphData()
        self.assertEqual(gd.data_type, "graph")
        self.assertIsNone(gd._source_node)
        self.assertIsNone(gd._destination_node)
        self.assertEqual(gd._target_keywords, ["target", "destination", "dst"])
        self.assertEqual(gd._source_keywords, ["source", "src", "origin"])
        self.assertEqual(gd._graph_keywords, ["node"])
        self.assertIsNone(gd._column_names)
        self.assertIsNone(gd._delimiter)
        self.assertIsNone(gd._quotechar)
        self.assertEqual(gd._header, "auto")
        self.assertFalse(gd._checked_header)

    def test_init_with_custom_options(self):
        gd = GraphData(
            options={
                "delimiter": ";",
                "column_names": ["src", "dst"],
                "source_node": 0,
                "destination_node": 1,
                "target_keywords": ["to"],
                "source_keywords": ["from"],
                "graph_keywords": ["vertex"],
                "header": 1,
                "quotechar": "'",
            }
        )
        self.assertEqual(gd._delimiter, ";")
        self.assertEqual(gd._column_names, ["src", "dst"])
        self.assertEqual(gd._source_node, 0)
        self.assertEqual(gd._destination_node, 1)
        self.assertEqual(gd._target_keywords, ["to"])
        self.assertEqual(gd._source_keywords, ["from"])
        self.assertEqual(gd._graph_keywords, ["vertex"])
        self.assertEqual(gd._header, 1)
        self.assertEqual(gd._quotechar, "'")
        self.assertTrue(gd._checked_header)

    def test_init_header_auto_is_not_marked_checked(self):
        gd = GraphData(options={"header": "auto"})
        self.assertEqual(gd._header, "auto")
        self.assertFalse(gd._checked_header)

    def test_init_with_networkx_data_loads_it(self):
        graph = nx.Graph()
        graph.add_edge(1, 2)
        gd = GraphData(data=graph)
        self.assertIs(gd._data, graph)


class TestFindTargetStringInColumn(unittest.TestCase):
    def test_finds_keyword_with_underscore_prefix(self):
        result = GraphData._find_target_string_in_column(
            ["id_target", "other"], ["target"]
        )
        self.assertEqual(result, 0)

    def test_finds_keyword_with_underscore_suffix(self):
        result = GraphData._find_target_string_in_column(
            ["src_node", "target_node"], ["target"]
        )
        self.assertEqual(result, 1)

    def test_finds_keyword_with_dot_separator(self):
        result = GraphData._find_target_string_in_column(["id.target", "x"], ["target"])
        self.assertEqual(result, 0)

    def test_finds_keyword_with_dash_separator(self):
        result = GraphData._find_target_string_in_column(
            ["x", "node-target"], ["target"]
        )
        self.assertEqual(result, 1)

    def test_returns_minus_one_when_no_match(self):
        result = GraphData._find_target_string_in_column(["foo", "bar"], ["target"])
        self.assertEqual(result, -1)

    def test_returns_minus_one_for_keyword_without_separator(self):
        # The function requires a separator symbol either before or after
        # the keyword, so a bare column name equal to the keyword does not match.
        result = GraphData._find_target_string_in_column(["target"], ["target"])
        self.assertEqual(result, -1)

    def test_multiple_keywords_returns_first_match(self):
        result = GraphData._find_target_string_in_column(
            ["a_src", "b_dst"], ["src", "dst"]
        )
        self.assertEqual(result, 0)


class TestCsvColumnNames(unittest.TestCase):
    def test_reads_header_row_zero(self):
        path = os.path.join(
            test_root_path,
            "data",
            "csv",
            "graph-differentiator-input-positive.csv",
        )
        names = GraphData.csv_column_names(path, header=0, delimiter=",")
        self.assertEqual(
            names,
            [
                "node_id_dst",
                "node_id_src",
                "attrib_id",
                "attrib_type",
                "edge_date",
                "open_date_src",
                "open_date_dst",
            ],
        )

    def test_reads_header_row_two(self):
        path = os.path.join(
            test_root_path,
            "data",
            "csv",
            "graph-data-input-positive-header.csv",
        )
        names = GraphData.csv_column_names(path, header=2, delimiter=",")
        self.assertIn("node_id_dst", names)
        self.assertIn("node_id_src", names)

    def test_returns_empty_when_header_is_none(self):
        path = os.path.join(
            test_root_path,
            "data",
            "csv",
            "graph-differentiator-input-positive.csv",
        )
        names = GraphData.csv_column_names(path, header=None, delimiter=",")
        self.assertEqual(names, [])

    def test_default_delimiter_used_when_none_provided(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("col1,col2,col3\n1,2,3\n")
            tmp_path = f.name
        try:
            names = GraphData.csv_column_names(tmp_path, header=0, delimiter=None)
            self.assertEqual(names, ["col1", "col2", "col3"])
        finally:
            os.unlink(tmp_path)

    def test_whitespace_stripped_from_names(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("col 1,col 2\n1,2\n")
            tmp_path = f.name
        try:
            names = GraphData.csv_column_names(tmp_path, header=0, delimiter=",")
            self.assertEqual(names, ["col1", "col2"])
        finally:
            os.unlink(tmp_path)


class TestIsMatch(unittest.TestCase):
    def test_positive_graph_file_matches(self):
        path = os.path.join(
            test_root_path,
            "data",
            "csv",
            "graph-differentiator-input-positive.csv",
        )
        self.assertTrue(GraphData.is_match(path))

    def test_negative_graph_file_does_not_match(self):
        path = os.path.join(
            test_root_path,
            "data",
            "csv",
            "graph-differentiator-input-negative.csv",
        )
        self.assertFalse(GraphData.is_match(path))

    def test_is_match_accepts_options(self):
        path = os.path.join(
            test_root_path,
            "data",
            "csv",
            "graph-differentiator-input-positive.csv",
        )
        options = {"header": 0, "delimiter": ","}
        self.assertTrue(GraphData.is_match(path, options))

    def test_is_match_populates_options_on_success(self):
        path = os.path.join(
            test_root_path,
            "data",
            "csv",
            "graph-differentiator-input-positive.csv",
        )
        options = {"header": 0, "delimiter": ","}
        GraphData.is_match(path, options)
        self.assertIn("source_node", options)
        self.assertIn("destination_node", options)
        self.assertIn("column_names", options)


class TestCheckInteger(unittest.TestCase):
    def test_integer_string_returns_int(self):
        gd = GraphData()
        self.assertEqual(gd.check_integer("123"), 123)
        self.assertIsInstance(gd.check_integer("123"), int)

    def test_non_integer_string_returns_string(self):
        gd = GraphData()
        result = gd.check_integer("abc")
        self.assertEqual(result, "abc")
        self.assertIsInstance(result, str)

    def test_zero_string_returns_int(self):
        gd = GraphData()
        self.assertEqual(gd.check_integer("0"), 0)

    def test_mixed_string_returns_string(self):
        gd = GraphData()
        self.assertEqual(gd.check_integer("12a"), "12a")


class TestLoadData(unittest.TestCase):
    def test_load_data_with_networkx_graph(self):
        gd = GraphData()
        graph = nx.Graph()
        graph.add_edge(1, 2)
        gd._load_data(graph)
        self.assertIs(gd._data, graph)

    def test_load_data_with_invalid_type_raises(self):
        gd = GraphData()
        with self.assertRaisesRegex(ValueError, "Only NetworkX Graph objects allowed"):
            gd._load_data("not a graph")

    def test_load_data_with_list_raises(self):
        gd = GraphData()
        with self.assertRaises(ValueError):
            gd._load_data([1, 2, 3])

    def test_load_data_with_dict_raises(self):
        gd = GraphData()
        with self.assertRaises(ValueError):
            gd._load_data({"nodes": [1, 2]})


if __name__ == "__main__":
    unittest.main()

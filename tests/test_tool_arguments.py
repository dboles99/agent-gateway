"""Tool schemas name their arguments, and misnamed arguments are refused with a fixable reason."""

from agent_gateway.agent.tools import TOOL_SCHEMAS, argument_problem


def test_every_schema_declares_properties_and_required():
    for schema in TOOL_SCHEMAS:
        params = schema["function"]["parameters"]
        assert "properties" in params, schema["function"]["name"]
        assert set(params["required"]) <= set(params["properties"])


def test_write_file_requires_path_and_content():
    params = next(s for s in TOOL_SCHEMAS if s["function"]["name"] == "write_file")["function"]["parameters"]
    assert params["required"] == ["path", "content"]


def test_correct_arguments_pass():
    assert argument_problem("read_file", {"path": "a.py"}) is None
    assert argument_problem("write_file", {"path": "a.py", "content": "x"}) is None
    assert argument_problem("list_files", {}) is None
    assert argument_problem("run_tests", {}) is None


def test_misnamed_argument_names_the_expected_ones():
    reason = argument_problem("write_file", {"file_path": "a.py", "content": "x"})
    assert reason is not None
    assert "'path'" in reason and "'file_path'" in reason
    assert "missing 'path'" in reason and "unknown 'file_path'" in reason


def test_unknown_tool_is_left_to_the_dispatcher():
    assert argument_problem("delete_everything", {"x": 1}) is None

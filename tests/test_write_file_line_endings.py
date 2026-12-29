"""write_file keeps an existing file's line endings and writes new files exactly as given (bytes, any platform)."""

from agent_gateway.agent.tools import WorkspaceTools


def _tools(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    return WorkspaceTools(workspace, tmp_path / "staging"), tmp_path / "staging"


def _seed(tools, staging, name, data: bytes):
    target = staging / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


def test_existing_lf_file_stays_lf(tmp_path):
    tools, staging = _tools(tmp_path)
    target = _seed(tools, staging, "a.py", b"one\ntwo\n")
    assert tools.write_file("a.py", "one\nTWO\n").ok
    assert target.read_bytes() == b"one\nTWO\n"


def test_existing_crlf_file_stays_crlf(tmp_path):
    tools, staging = _tools(tmp_path)
    target = _seed(tools, staging, "a.py", b"one\r\ntwo\r\n")
    assert tools.write_file("a.py", "one\nTWO\n").ok
    assert target.read_bytes() == b"one\r\nTWO\r\n"


def test_new_file_is_written_exactly_as_given(tmp_path):
    tools, staging = _tools(tmp_path)
    assert tools.write_file("lf.txt", "a\nb\n").ok
    assert tools.write_file("sub/crlf.txt", "a\r\nb\r\n").ok
    assert (staging / "lf.txt").read_bytes() == b"a\nb\n"
    assert (staging / "sub" / "crlf.txt").read_bytes() == b"a\r\nb\r\n"

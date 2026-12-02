"""The node is its own package: a machine that runs it gets no core code."""

import re
from pathlib import Path

NODE = Path(__file__).resolve().parents[1] / "node" / "src" / "prophet_node"
CORE_IMPORT = re.compile(r"^\s*(from|import)\s+prophet(\.|\s|$)", re.MULTILINE)


def test_the_node_never_imports_the_core():
    files = sorted(NODE.glob("*.py"))
    assert files
    offenders = [f.name for f in files if CORE_IMPORT.search(f.read_text())]
    assert offenders == []


def test_a_broken_config_names_the_place_not_the_content(tmp_path):
    import pytest

    from prophet_node.daemon import load_config

    path = tmp_path / "config.json"
    path.write_text('{\n  "token": "secret-token"\n  "name": "x"\n}')
    with pytest.raises(SystemExit) as caught:
        load_config(path)
    message = str(caught.value)
    assert "line 3, column 3" in message and "secret-token" not in message


def test_a_repeated_key_in_the_config_is_refused(tmp_path):
    import pytest

    from prophet_node.daemon import load_config

    path = tmp_path / "config.json"
    path.write_text('{"mcp_servers": {"ping": {}}, "name": "x", "mcp_servers": {}}')
    with pytest.raises(SystemExit, match="'mcp_servers' appears twice"):
        load_config(path)


def test_join_with_a_broken_config_keeps_the_code(tmp_path):
    import httpx
    import pytest

    from prophet_node.daemon import join

    asked = []
    core = httpx.MockTransport(lambda request: asked.append(request) or httpx.Response(500))
    path = tmp_path / "config.json"
    path.write_text('{"mcp_servers": {}\n "name": "x"}')
    with pytest.raises(SystemExit, match="not valid JSON"):
        join("http://core", "CODE", path=path, transport=core)
    assert asked == []  # the code is not spent, so the core keeps the old token

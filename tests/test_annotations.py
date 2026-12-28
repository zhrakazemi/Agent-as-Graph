import hashlib
import json
from pathlib import Path

import pytest

from aag.annotations import alignment, numbered, resolve
from aag.catalog import Catalog, Node


def test_names_do_not_replace_ownership_edges():
    a, b = Node("a", "agent", "A"), Node("b", "agent", "B")
    tools = Node("a", "tool", "read"), Node("b", "tool", "read"), Node("a", "tool", "load")
    g = Catalog((a, b), tools)
    assert g.owners["read"] == {"a", "b"}
    assert resolve(["load", "read"], g.owners) == (set(), "ambiguous")
    assert resolve(["load", "absent"], g.owners) == (set(), "missing")
    assert resolve(["load"], g.owners) == ({"a"}, "included")
    assert resolve([], g.owners) == (set(), "unassigned")
    with pytest.raises(ValueError):
        Catalog((a,), tools)
    with pytest.raises(ValueError):
        Catalog((a,), (tools[0], tools[0]))


def test_parse_and_remap_steps():
    steps = numbered("1. see 1.5\n  details\n 2) draft\n3. save")
    names = ["write", "get", "search"]
    row = {
        "steps": "2+3 - 1",
        "task_id": "a",
        "annotation_sha256": hashlib.sha256(json.dumps([steps, names]).encode()).hexdigest(),
    }
    assert steps == ["see 1.5\n  details", "draft", "save"]
    assert alignment(row, steps, names) == [["get", "search"], [], ["write"]]
    with pytest.raises(ValueError, match="changed"):
        alignment(row, steps, names[::-1])
    with pytest.raises(ValueError, match="Invalid"):
        alignment(dict(row, steps="2 - 1"), steps, names)


def test_manifest_ignores_configuration(tmp_path: Path):
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            [
                {
                    "name": "Server",
                    "description": "basic",
                    "config": "ignored",
                    "tools": {"a": {"tools": [{"name": "get", "inputSchema": {"secret": 1}}]}},
                }
            ]
        )
    )
    g = Catalog.load(path)
    assert g.tools[0].text == "get"
    assert g.agents[0].text == "Server basic"

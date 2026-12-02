"""~/Prophet: one folder for what a node keeps, and older nodes' folders moved into it."""

import json

import psycopg
import pytest
from fake_ollama import FakeOllama
from test_nodes import connected, enroll, live, wait_until  # noqa: F401  (live is a fixture)

from prophet.nodes import _moves
from prophet_node import commands, files, places
from prophet_node.daemon import Node


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    for key in ("PROPHET_NODE_HOME", "PROPHET_NODE_PLUGINS", "PROPHET_NODE_DATA"):
        monkeypatch.delenv(key, raising=False)
    return h


def _clone(folder, name):
    """A plugin clone this node made, with a .venv in it."""
    (folder / name / ".git").mkdir(parents=True)
    (folder / name / ".git" / "prophet-node-install").write_text("repo\n")
    (folder / name / ".venv" / "bin").mkdir(parents=True)
    (folder / name / "server.py").write_text("print('hi')\n")


def test_everything_the_owner_sees_is_under_one_prophet_folder(home):
    assert places.root() == home / "Prophet"
    assert places.files_dir() == home / "Prophet" / "Files"
    assert places.plugins_dir() == home / "Prophet" / "Plugins"
    config = {"mcp_servers": {"mail": {"command": "uvx", "args": [], "env": {}}}}
    node = Node(config)
    node.tools["mail_send"] = {"server": "mail"}
    assert node.shared_folder("mail_send") == home / "Prophet" / "Files"


def test_an_older_nodes_folders_move_into_prophet_and_the_core_hears_of_it(home):
    (home / "prophet-files" / "web").mkdir(parents=True)
    (home / "prophet-files" / "web" / "page.md").write_text("a page")
    _clone(home / "plugins", "voice")
    (home / "plugins" / "mine").mkdir()  # not made by the node: moved, .venv untouched
    (home / "plugins" / "mine" / ".venv").mkdir()

    done = places.move_old()

    root = (home / "Prophet").resolve()
    assert done == [
        [str((home / "prophet-files").resolve()), str(root / "Files")],
        [str((home / "plugins").resolve()), str(root / "Plugins")],
    ]
    assert not (home / "prophet-files").exists() and not (home / "plugins").exists()
    assert (root / "Files" / "web" / "page.md").read_text() == "a page"
    assert (root / "Plugins" / "voice" / "server.py").exists()
    assert not (root / "Plugins" / "voice" / ".venv").exists()  # uv makes it again
    assert (root / "Plugins" / "mine" / ".venv").exists()
    assert places.moved() == done
    assert Node({}).hello()["info"]["moved"] == done
    # Done once: the next start moves nothing and the core still hears of it.
    assert places.move_old() == [] and places.moved() == done


def test_a_move_into_a_folder_already_there_overwrites_nothing(home):
    (home / "prophet-files").mkdir()
    (home / "prophet-files" / "a.txt").write_text("old a")
    (home / "prophet-files" / "b.txt").write_text("old b")
    (home / "Prophet" / "Files").mkdir(parents=True)
    (home / "Prophet" / "Files" / "a.txt").write_text("new a")

    [[old, new]] = places.move_old()

    assert (home / "Prophet" / "Files" / "a.txt").read_text() == "new a"
    assert (home / "Prophet" / "Files" / "b.txt").read_text() == "old b"
    assert (home / "prophet-files" / "a.txt").read_text() == "old a"  # left for the owner
    assert not (home / "prophet-files" / "b.txt").exists()


def test_the_owners_own_places_and_links_stay(home, tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (home / "prophet-files").symlink_to(elsewhere)
    (home / "plugins").mkdir()
    monkeypatch.setenv("PROPHET_NODE_PLUGINS", str(home / "plugins"))

    assert places.move_old() == []
    assert (home / "prophet-files").is_symlink() and (home / "plugins").is_dir()
    assert places.plugins_dir() == home / "plugins"


def test_prophet_never_reads_or_changes_the_plugins_the_node_runs(home):
    _clone(places.plugins_dir(), "voice")
    clone = files.true_names(places.plugins_dir().resolve() / "voice")
    assert files.never(clone / "server.py") == "the plugins this node runs"
    assert files.never(files.true_names(places.root().resolve())) is None
    assert places.plugins_dir().resolve() in commands._hidden(files._home())


def test_the_core_takes_only_moves_that_check_out():
    good = [["/Users/a/prophet-files", "/Users/a/Prophet/Files"], ["/home/b/plugins", "/x/Plugins"]]
    assert _moves(good) == [tuple(p) for p in good]
    bad = [
        ["/Users/a/Work", "/Users/a/Prophet/Files"],
        ["/Users/a/prophet-files", "/"],
        ["/Users/a/prophet-files", "/Users/a/Prophet/Plugins"],
        ["prophet-files", "Prophet/Files"],
        ["/Users/a/plugins"],
        "nonsense",
        [1, 2],
    ]
    assert _moves(bad) == [] and _moves(None) == [] and _moves("x") == []


def test_grants_and_command_rules_follow_a_moved_folder(live, tmp_path, home, database_url):  # noqa: F811
    core = live(FakeOllama(replies=[]))
    config, _ = enroll(core, tmp_path)
    old = str(home / "prophet-files")
    new = str(home / "Prophet" / "Files")
    with psycopg.connect(database_url, autocommit=True) as db:
        node_id = db.execute("SELECT id FROM nodes WHERE name = 'mac'").fetchone()[0]
        for path in (old, old + "/web", str(home / "prophet-files-2"), str(home / "Work")):
            db.execute(
                "INSERT INTO node_folders (node_id, path, status) VALUES (%s, %s, 'granted')",
                (node_id, path),
            )
        db.execute(
            "INSERT INTO command_rules (node_id, root, prefix) VALUES (%s, %s, 'python3')",
            (node_id, old + "/web"),
        )
    data = home / ".local" / "share" / "prophet-node"
    data.mkdir(parents=True)
    (data / "moved.json").write_text(json.dumps([[old, new]]))

    core.start_node(config)
    wait_until(lambda: connected(core))

    with psycopg.connect(database_url) as db:
        paths = sorted(r[0] for r in db.execute("SELECT path FROM node_folders"))
        roots = [r[0] for r in db.execute("SELECT root FROM command_rules")]
    assert paths == sorted([new, new + "/web", str(home / "prophet-files-2"), str(home / "Work")])
    assert roots == [new + "/web"]

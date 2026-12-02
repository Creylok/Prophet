"""Plugins (Settings → Plugins): read at their source, manifests checked in code,
approved copies, keys, new versions found by checks."""

import hashlib
import json
import time

import httpx
import psycopg
import pytest
from fake_ollama import FakeOllama

from prophet import plugin_sources

ADDRESS = "http://10.0.0.77:8790"
SOURCE = "https://github.com/kote/voice/tree/main/src/voice"
HALF = {"type": "integer", "default": 1.5}
SCRIPT = "export function activate(prophet) { prophet.ui.composerButton({icon: 'mic'}); }"


class FakeGithub:
    """GitHub's commits API and raw files for a few repositories; it notes each
    token. Each put is a new commit on the branch."""

    def __init__(self):
        self.refs: dict[str, str] = {}  # "owner/repo/ref" -> commit
        self.files: dict[str, str] = {}  # "owner/repo/commit/path" -> text
        self.tokens: list[str | None] = []

    def put(self, man, script=SCRIPT, at="kote/voice/main/src/voice"):
        owner, repo, ref, *folder = at.split("/")
        text = json.dumps(man)
        commit = hashlib.sha1(f"{at}{text}{script}{len(self.refs)}".encode()).hexdigest()
        self.refs[f"{owner}/{repo}/{ref}"] = commit
        base = "/".join([owner, repo, commit, *folder])
        self.files[f"{base}/prophet-plugin.json"] = text
        if script is not None:
            self.files[f"{base}/omniscient.js"] = script
        return commit

    def transport(self):
        def handle(request: httpx.Request) -> httpx.Response:
            self.tokens.append(request.headers.get("authorization"))
            path = request.url.path.lstrip("/")
            if request.url.host == "api.github.com":
                _, owner, repo, _, ref = path.split("/", 4)
                commit = self.refs.get(f"{owner}/{repo}/{ref}")
                return httpx.Response(404) if commit is None else httpx.Response(200, text=commit)
            assert request.url.host == "raw.githubusercontent.com"
            text = self.files.get(path)
            return httpx.Response(404) if text is None else httpx.Response(200, text=text)

        return httpx.MockTransport(handle)


@pytest.fixture
def github():
    return FakeGithub()


@pytest.fixture
def make(make_client, github, database_url):
    """A signed-in client whose core reads GitHub from `github`, with a node mac
    that has joined (offline)."""

    def build():
        client = make_client(FakeOllama(), github=github.transport())
        with psycopg.connect(database_url) as conn:
            conn.execute(
                "INSERT INTO nodes (name, token_hash) VALUES ('mac', 'x') ON CONFLICT DO NOTHING"
            )
        return client

    return build


def manifest(**changes):
    base = {
        "id": "voice",
        "name": "Voice",
        "version": "0.1.0",
        "api_version": 1,
        "scopes": ["chat"],
        "script": "/omniscient.js",
        "connect": "/prophet/connect",
        "server": ADDRESS + "/",
        "settings": {
            "type": "object",
            "properties": {
                "language": {"type": "string", "enum": ["ru", "en"], "default": "ru"},
                "speak_answers": {"type": "boolean", "default": False, "title": "Read aloud"},
                "pause_ms": {"type": "integer", "minimum": 200, "maximum": 5000, "default": 800},
            },
        },
    }
    base.update(changes)
    return {k: v for k, v in base.items() if v is not None}


def add(client, github, man=None, script=SCRIPT, source=SOURCE, node="mac"):
    """Read the plugin on GitHub, as the owner does, then add what was read."""
    github.put(man or manifest(), script)
    read = client.post("/api/plugins/read", json={"source": source})
    if not read.is_success:
        return read
    body = {"source": source, "fingerprint": read.json()["fingerprint"], "install_node": node}
    return client.post("/api/plugins", json=body)


def change(client, github, plugin_id, man, script=SCRIPT):
    """A new version at the source, and a check that finds it."""
    github.put(man, script)
    response = client.post(f"/api/plugins/{plugin_id}/check")
    assert response.status_code == 200, response.text
    return response.json()


def test_owner_adds_a_plugin_from_github_and_it_gets_a_key_with_its_scopes(make, github):
    client = make()
    response = add(client, github)
    assert response.status_code == 200, response.text
    made = response.json()
    assert made["key"].startswith("pk_")
    plugin = made["plugin"]
    assert plugin["name"] == "voice" and plugin["base_url"] == ADDRESS and plugin["enabled"]
    assert plugin["source"] == SOURCE and plugin["manifest"]["server"] == ADDRESS
    assert plugin["source_commit"] == github.refs["kote/voice/main"]
    assert plugin["install_node"] == "mac"
    assert plugin["checked_at"] and plugin["check_error"] is None
    assert plugin["script_sha256"] == hashlib.sha256(SCRIPT.encode()).hexdigest()
    assert plugin["manifest"]["settings"]["properties"]["pause_ms"]["maximum"] == 5000
    assert plugin["update"] is None

    [key] = client.get("/api/clients").json()["keys"]
    assert key["name"] == "voice" and key["scopes"] == ["chat"]
    assert (
        client.get("/api/v1/me", headers={"Authorization": f"Bearer {made['key']}"}).json()["name"]
        == "voice"
    )

    listed = client.get("/api/plugins").json()
    assert listed["api_version"] == 1
    [row] = listed["plugins"]
    assert row["key_hint"] == made["key"][-4:] and "script" not in row

    assert add(client, github).status_code == 422  # added already


def test_a_new_key_for_a_plugin_whose_server_missed_the_first(make, github):
    client = make()
    made = add(client, github).json()
    plugin_id, old = made["plugin"]["id"], made["key"]
    renewed = client.post(f"/api/plugins/{plugin_id}/key")
    assert renewed.status_code == 200, renewed.text
    done = renewed.json()
    assert done["key"].startswith("pk_") and done["key"] != old
    assert done["plugin"]["base_url"] == ADDRESS and done["plugin"]["manifest"]["connect"]
    me = client.get("/api/v1/me", headers={"Authorization": f"Bearer {done['key']}"})
    assert me.json() == {"name": "voice", "scopes": ["chat"]}  # the same client
    assert client.get("/api/v1/me", headers={"Authorization": f"Bearer {old}"}).status_code == 401
    [row] = client.get("/api/plugins").json()["plugins"]
    assert row["key_hint"] == done["key"][-4:]
    assert client.post("/api/plugins/999/key").status_code == 404


def test_a_plugin_without_scopes_script_or_server_gets_no_key(make, github):
    client = make()
    bare = manifest(scopes=[], script=None, connect=None, server=None)
    made = add(client, github, bare, script=None).json()
    assert client.post(f"/api/plugins/{made['plugin']['id']}/key").status_code == 409
    assert made["plugin"]["base_url"] is None
    assert made["key"] is None and made["plugin"]["client_key_id"] is None
    assert made["plugin"]["script_sha256"] is None
    assert client.get("/api/clients").json()["keys"] == []


@pytest.mark.parametrize(
    ("man", "script", "says"),
    [
        (manifest(extra=1), SCRIPT, "unknown extra"),
        (manifest(id="Voice"), SCRIPT, "id is"),
        (manifest(api_version=2), SCRIPT, "needs Omniscient API 2"),
        (manifest(scopes=["settings"]), SCRIPT, "unknown scope settings"),
        (manifest(script="/../x.js"), SCRIPT, "script is a path"),
        (manifest(script="https://evil.example/x.js"), SCRIPT, "script is a path"),
        (manifest(), "", "is empty"),
        (manifest(), None, "no script at"),
        (manifest(name=""), SCRIPT, "name is text"),
        (manifest(homepage="javascript:alert(1)"), SCRIPT, "homepage"),
        (manifest(run="uv run voice"), SCRIPT, "run is"),
        (manifest(run={"command": "uv", "env": {}}), SCRIPT, "run is"),
        (manifest(run={"command": ""}), SCRIPT, "run.command"),
        (manifest(run={"command": "uv", "args": "run"}), SCRIPT, "run.args"),
        (
            manifest(settings={"type": "object", "properties": {"key": {"type": "secret"}}}),
            SCRIPT,
            "type is one of",
        ),
        (
            manifest(settings={"type": "object", "properties": {"n": HALF}}),
            SCRIPT,
            "default does not fit",
        ),
        (
            manifest(
                settings={
                    "type": "object",
                    "properties": {"l": {"type": "string", "enum": ["ru"], "default": "en"}},
                }
            ),
            SCRIPT,
            "default does not fit",
        ),
    ],
)
def test_a_bad_manifest_is_refused_and_says_why(make, github, man, script, says):
    client = make()
    response = add(client, github, man, script)
    assert response.status_code == 422 and says in response.json()["detail"], response.text
    assert client.get("/api/plugins").json()["plugins"] == []
    assert client.get("/api/clients").json()["keys"] == []


@pytest.mark.parametrize("address", ["ftp://x", "http://user:pw@x:1", "http://x/?a=1", "x", 8790])
def test_a_bad_server_address_in_the_manifest_is_refused(make, github, address):
    response = add(make(), github, manifest(server=address))
    assert response.status_code == 422 and "server" in response.json()["detail"]


def test_a_plugin_is_installed_on_a_node_that_joined(make, github):
    client = make()
    assert add(client, github, node="nas").json()["detail"] == "there is no node nas"
    github.put(manifest())
    read = client.post("/api/plugins/read", json={"source": SOURCE}).json()
    response = client.post(
        "/api/plugins", json={"source": SOURCE, "fingerprint": read["fingerprint"]}
    )
    assert response.status_code == 422  # no node chosen
    assert client.get("/api/plugins").json()["plugins"] == []


@pytest.mark.parametrize(
    ("source", "canonical", "raw"),
    [
        ("https://github.com/kote/voice", "https://github.com/kote/voice", "kote/voice/HEAD/"),
        ("github.com/kote/voice.git/", "https://github.com/kote/voice", "kote/voice/HEAD/"),
        ("https://github.com/kote/voice/tree/v0.4.0/src/voice",
         "https://github.com/kote/voice/tree/v0.4.0/src/voice", "kote/voice/v0.4.0/src/voice/"),
        ("https://github.com/kote/voice/blob/main/src/voice/prophet-plugin.json",
         "https://github.com/kote/voice/tree/main/src/voice", "kote/voice/main/src/voice/"),
    ],
)  # fmt: skip
def test_a_source_is_a_folder_on_github(source, canonical, raw):
    where = plugin_sources.parse(source)
    assert where["source"] == canonical
    path = "/".join([where["owner"], where["repo"], where["ref"], where["folder"]])
    assert path.rstrip("/") + "/" == raw


@pytest.mark.parametrize(
    ("source", "says"),
    [
        ("", "give the plugin's GitHub address"),
        ("https://github.com/kote", "a GitHub address is"),
        ("https://github.com/kote/voice/tree/main/../../etc", "no . or .."),
        ("https://github.com/kote/voice?x=1", "a GitHub address is"),
        ("~/Projects/voice", "a plugin comes from GitHub"),
        ("https://gitlab.com/kote/voice", "a plugin comes from GitHub"),
    ],
)
def test_a_bad_source_is_refused(make, source, says):
    response = make().post("/api/plugins/read", json={"source": source or " "})
    assert response.status_code == 422 and says in response.json()["detail"], response.text


def test_read_shows_what_the_owner_approves_and_keeps_nothing(make, github):
    client = make()
    github.put(manifest())
    response = client.post("/api/plugins/read", json={"source": SOURCE})
    assert response.status_code == 200
    got = response.json()
    assert got["script_sha256"] == hashlib.sha256(SCRIPT.encode()).hexdigest()
    assert got["source"] == SOURCE and "script" not in got
    assert client.get("/api/plugins").json()["plugins"] == []  # nothing kept

    # The plugin changed between reading and adding: the owner looks again.
    github.put(manifest(version="0.2.0"))
    body = {"source": SOURCE, "fingerprint": got["fingerprint"], "install_node": "mac"}
    assert client.post("/api/plugins", json=body).status_code == 409
    assert client.get("/api/plugins").json()["plugins"] == []


def test_a_missing_plugin_says_where_it_looked_and_a_token_opens_a_private_one(make, github):
    client = make()
    response = client.post("/api/plugins/read", json={"source": "https://github.com/kote/secret"})
    detail = response.json()["detail"]
    assert response.status_code == 422
    assert "no HEAD in github.com/kote/secret" in detail
    assert "needs a GitHub token for kote" in detail
    assert github.tokens == [None]
    github.refs["kote/empty/HEAD"] = "a" * 40
    response = client.post("/api/plugins/read", json={"source": "https://github.com/kote/empty"})
    assert (
        f"raw.githubusercontent.com/kote/empty/{'a' * 40}/prophet-plugin.json"
        in (response.json()["detail"])
    )

    token = "github_pat_" + "a" * 30
    assert client.put("/api/settings/github", json={"token": token, "owner": "kote"}).is_success
    github.put(manifest(), at="kote/secret/HEAD")
    response = client.post("/api/plugins/read", json={"source": "https://github.com/kote/secret"})
    assert response.status_code == 200, response.text
    # The commit, the manifest and the script.
    assert github.tokens[-3:] == [f"Bearer {token}"] * 3


def test_a_client_key_with_the_same_name_blocks_the_plugin(make, github):
    client = make()
    client.post("/api/clients", json={"name": "voice", "scopes": ["chat"]})
    response = add(client, github)
    assert response.status_code == 422 and "Settings → Clients" in response.json()["detail"]
    assert client.get("/api/plugins").json()["plugins"] == []


def test_a_changed_plugin_waits_for_the_owner(make, github):
    client = make()
    made = add(client, github).json()
    plugin_id = made["plugin"]["id"]

    same = client.post(f"/api/plugins/{plugin_id}/check")
    assert same.status_code == 200 and same.json()["update"] is None

    newer = manifest(version="0.2.0", scopes=["chat", "tasks"])
    found = change(client, github, plugin_id, newer, SCRIPT + "\n")
    update = found["update"]
    assert update["version"] == ["0.1.0", "0.2.0"]
    assert update["scopes_added"] == ["tasks"] and update["scopes_removed"] == []
    assert update["script_changed"] and not update["settings_changed"]
    # The approved version stays until the owner approves the new one.
    assert found["manifest"]["version"] == "0.1.0"
    assert found["script_sha256"] == made["plugin"]["script_sha256"]

    wrong = client.post(f"/api/plugins/{plugin_id}/approve", json={"fingerprint": "x"})
    assert wrong.status_code == 409
    approved = client.post(
        f"/api/plugins/{plugin_id}/approve", json={"fingerprint": update["fingerprint"]}
    ).json()
    assert approved["key"] is None  # the same key, with new scopes
    assert approved["plugin"]["manifest"]["version"] == "0.2.0"
    assert approved["plugin"]["script_sha256"] == update["script_sha256"]
    assert approved["plugin"]["update"] is None
    [key] = client.get("/api/clients").json()["keys"]
    assert key["scopes"] == ["chat", "tasks"]
    again = client.post(
        f"/api/plugins/{plugin_id}/approve", json={"fingerprint": update["fingerprint"]}
    )
    assert again.status_code == 409  # nothing pending

    # Dropping every scope revokes the key; asking again makes a new one.
    bare = manifest(version="0.3.0", scopes=[])
    update = change(client, github, plugin_id, bare)["update"]
    client.post(f"/api/plugins/{plugin_id}/approve", json={"fingerprint": update["fingerprint"]})
    assert client.get("/api/clients").json()["keys"] == []
    update = change(client, github, plugin_id, manifest())["update"]
    approved = client.post(
        f"/api/plugins/{plugin_id}/approve", json={"fingerprint": update["fingerprint"]}
    ).json()
    assert approved["key"].startswith("pk_")


def test_a_plugin_that_became_another_one_is_kept_as_a_failed_check(make, github):
    client = make()
    plugin_id = add(client, github).json()["plugin"]["id"]
    checked = change(client, github, plugin_id, manifest(id="other"))
    assert "now other" in checked["check_error"] and checked["update"] is None
    # The plugin's server at its old address says the same, read by the browser.
    response = client.post(
        f"/api/plugins/{plugin_id}/found", json={"manifest": manifest(id="other"), "script": SCRIPT}
    )
    assert response.status_code == 422 and "now other" in response.json()["detail"]
    assert client.post("/api/plugins/999/found", json={"manifest": manifest()}).status_code in (
        404,
        422,
    )
    assert client.post("/api/plugins/999/check").status_code == 404
    # Back to itself: the error goes.
    assert change(client, github, plugin_id, manifest())["check_error"] is None


def test_a_new_version_shows_a_dot_until_the_owner_puts_it_off_or_approves_it(make, github):
    client = make()
    plugin_id = add(client, github).json()["plugin"]["id"]
    assert client.get("/api/unread").json()["plugins"] == []

    update = change(client, github, plugin_id, manifest(version="0.2.0"))["update"]
    assert not update["later"]
    assert client.get("/api/unread").json()["plugins"] == [plugin_id]

    # Later: no dot, the version still waits and can be approved.
    wrong = client.post(f"/api/plugins/{plugin_id}/later", json={"fingerprint": "x"})
    assert wrong.status_code == 409
    later = client.post(
        f"/api/plugins/{plugin_id}/later", json={"fingerprint": update["fingerprint"]}
    ).json()
    assert later["update"]["later"] and later["update"]["manifest"]["version"] == "0.2.0"
    assert client.get("/api/unread").json()["plugins"] == []
    # The same version found again stays put off...
    assert change(client, github, plugin_id, manifest(version="0.2.0"))["update"]["later"]
    assert client.get("/api/unread").json()["plugins"] == []
    # ...the next one asks again.
    update = change(client, github, plugin_id, manifest(version="0.3.0"))["update"]
    assert not update["later"]
    assert client.get("/api/unread").json()["plugins"] == [plugin_id]

    client.post(f"/api/plugins/{plugin_id}/approve", json={"fingerprint": update["fingerprint"]})
    assert client.get("/api/unread").json()["plugins"] == []
    nothing = client.post(
        f"/api/plugins/{plugin_id}/later", json={"fingerprint": update["fingerprint"]}
    )
    assert nothing.status_code == 409


def test_the_owner_sets_how_often_plugins_are_checked(make):
    client = make()
    assert client.get("/api/plugins").json()["check_minutes"] == 24 * 60  # a day
    for bad in (-1, 7 * 24 * 60 + 1, 1.5, "60"):
        assert client.put("/api/settings/plugin-check", json={"minutes": bad}).status_code == 422
    assert client.put("/api/settings/plugin-check", json={"minutes": 0}).json() == {"minutes": 0}
    assert client.get("/api/plugins").json()["check_minutes"] == 0


def test_the_core_looks_for_new_versions_when_a_plugin_is_due(
    make, github, database_url, monkeypatch
):
    monkeypatch.setattr(plugin_sources, "LOOP_SECONDS", 0.05)
    client = make()
    plugin_id = add(client, github).json()["plugin"]["id"]
    github.put(manifest(version="0.2.0"))

    def last_checked(ago: str):
        with psycopg.connect(database_url) as conn:
            conn.execute(
                "UPDATE plugins SET checked_at = now() - %s::interval WHERE id = %s",
                (ago, plugin_id),
            )

    def update():
        return client.get("/api/plugins").json()["plugins"][0]["update"]

    last_checked("23 hours")  # not due yet with a day
    time.sleep(0.3)
    assert update() is None
    client.put("/api/settings/plugin-check", json={"minutes": 0})
    last_checked("30 days")  # never with 0
    time.sleep(0.3)
    assert update() is None
    client.put("/api/settings/plugin-check", json={"minutes": 60})
    deadline = time.monotonic() + 5
    while update() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert update()["manifest"]["version"] == "0.2.0"
    assert client.get("/api/unread").json()["plugins"] == [plugin_id]

    # A switched-off plugin is not checked.
    client.put(f"/api/plugins/{plugin_id}", json={"enabled": False})
    github.put(manifest(version="0.3.0"))
    last_checked("30 days")
    time.sleep(0.3)
    assert update()["manifest"]["version"] == "0.2.0"


def test_owner_switches_off_and_removes_a_plugin(make, github):
    client = make()
    made = add(client, github).json()
    plugin_id = made["plugin"]["id"]
    assert client.put(f"/api/plugins/{plugin_id}", json={"enabled": False}).status_code == 200
    assert not client.get("/api/plugins").json()["plugins"][0]["enabled"]

    assert client.delete(f"/api/plugins/{plugin_id}").status_code == 200
    assert client.get("/api/plugins").json()["plugins"] == []
    assert client.get("/api/clients").json()["keys"] == []
    me = client.get("/api/v1/me", headers={"Authorization": f"Bearer {made['key']}"})
    assert me.status_code == 401
    assert client.delete(f"/api/plugins/{plugin_id}").status_code == 404
    assert client.put(f"/api/plugins/{plugin_id}", json={"enabled": True}).status_code == 404


def test_the_plugins_list_follows_changes_without_a_reload(make, github, monkeypatch):
    import json

    from prophet import app as core

    monkeypatch.setattr(core, "NODES_POLL", 0.05)
    client = make()
    plugin_id = add(client, github).json()["plugin"]["id"]
    with client.stream("GET", "/api/plugins/events") as events:
        lines = events.iter_lines()
        data = lambda: json.loads(next(line for line in lines if line.startswith("data:"))[5:])  # noqa: E731
        assert data()["plugins"][0]["enabled"] is True
        client.put(f"/api/plugins/{plugin_id}", json={"enabled": False})
        assert data()["plugins"][0]["enabled"] is False


def test_plugins_are_the_owners_only(make_client):
    client = make_client(FakeOllama())
    key = client.post("/api/clients", json={"name": "bot", "scopes": ["chat"]}).json()["key"]
    client.cookies.clear()
    assert client.get("/api/plugins").status_code == 401
    assert client.get("/api/plugins", headers={"Authorization": f"Bearer {key}"}).status_code == 401


def test_owner_sets_settings_and_the_plugin_reads_them(make, github):
    client = make()
    made = add(client, github).json()
    plugin_id, key = made["plugin"]["id"], made["key"]
    # Defaults first.
    assert made["plugin"]["settings"] == {"language": "ru", "speak_answers": False, "pause_ms": 800}

    saved = client.put(
        f"/api/plugins/{plugin_id}/settings", json={"values": {"language": "en", "pause_ms": 1200}}
    )
    assert saved.status_code == 200
    assert saved.json()["settings"] == {"language": "en", "speak_answers": False, "pause_ms": 1200}
    for bad, says in (
        ({"language": "de"}, "does not fit"),
        ({"pause_ms": 100}, "does not fit"),
        ({"pause_ms": 1.5}, "does not fit"),
        ({"speak_answers": "yes"}, "does not fit"),
        ({"token": "x"}, "no setting token"),
    ):
        response = client.put(f"/api/plugins/{plugin_id}/settings", json={"values": bad})
        assert response.status_code == 422 and says in response.json()["detail"]
    assert client.put("/api/plugins/999/settings", json={"values": {}}).status_code == 404

    auth = {"Authorization": f"Bearer {key}"}
    got = client.get("/api/v1/plugin/settings", headers=auth).json()
    assert got == {
        "plugin": "voice",
        "enabled": True,
        "settings": {"language": "en", "speak_answers": False, "pause_ms": 1200},
    }

    # A newer manifest that no longer allows a value: its default takes over.
    narrower = manifest(
        version="0.2.0",
        settings={
            "type": "object",
            "properties": {"language": {"type": "string", "enum": ["ru"], "default": "ru"}},
        },
    )
    update = change(client, github, plugin_id, narrower)["update"]
    assert update["settings_changed"]
    client.post(f"/api/plugins/{plugin_id}/approve", json={"fingerprint": update["fingerprint"]})
    assert client.get("/api/v1/plugin/settings", headers=auth).json()["settings"] == {
        "language": "ru"
    }


def test_a_key_that_is_not_a_plugins_has_no_plugin_settings(make_client):
    client = make_client(FakeOllama())
    key = client.post("/api/clients", json={"name": "bot", "scopes": ["chat"]}).json()["key"]
    response = client.get("/api/v1/plugin/settings", headers={"Authorization": f"Bearer {key}"})
    assert response.status_code == 404


def test_omniscient_loads_the_approved_copy_of_an_enabled_script(make, github):
    client = make()
    plugin_id = add(client, github).json()["plugin"]["id"]
    response = client.get("/api/plugins/voice/script.js")
    assert response.status_code == 200 and response.text == SCRIPT
    assert response.headers["content-type"].startswith("text/javascript")

    # A new version found but not approved: still the approved copy.
    change(client, github, plugin_id, manifest(version="0.2.0"), "export function activate() {}")
    assert client.get("/api/plugins/voice/script.js").text == SCRIPT

    client.put(f"/api/plugins/{plugin_id}", json={"enabled": False})
    assert client.get("/api/plugins/voice/script.js").status_code == 404
    assert client.get("/api/plugins/nobody/script.js").status_code == 404
    client.cookies.clear()
    assert client.get("/api/plugins/voice/script.js").status_code == 401


def test_the_example_plugin_passes_the_checks():
    """examples/plugin is what plugin authors copy: keep it valid."""
    import json
    from pathlib import Path

    from prophet import plugins

    folder = Path(__file__).parent.parent / "examples" / "plugin"
    manifest = plugins.check_manifest(json.loads((folder / "prophet-plugin.json").read_text()))
    script, sha = plugins.check_script(manifest, (folder / "omniscient.js").read_text())
    assert sha and "export function activate(prophet)" in script
    assert plugins.settings_now(manifest, {}) == {
        "greeting": "Hello, Prophet!",
        "send_at_once": False,
    }


def test_a_plugin_from_github_is_installed_on_a_node_at_the_approved_commit(make, github):
    from prophet.nodes import NodeHub

    client = make()
    run = {"command": "uv", "args": ["run", "voice"]}
    body = {"source": SOURCE, "install_node": "mac"}
    github.put(manifest(run=run))
    read = client.post("/api/plugins/read", json={"source": SOURCE}).json()
    assert read["manifest"]["run"] == run and read["commit"] == github.refs["kote/voice/main"]

    plugin = client.post("/api/plugins", json={**body, "fingerprint": read["fingerprint"]})
    plugin = plugin.json()["plugin"]
    first = plugin["source_commit"]
    assert plugin["install_node"] == "mac" and first == read["commit"]

    rows = [{"name": "voice", "enabled": True, "source": SOURCE, "source_commit": first,
             "install_node": "mac", "run": run}]  # fmt: skip
    message = json.loads(NodeHub._plugins_message(rows, "mac"))
    assert message["installs"] == {
        "voice": {"repo": "https://github.com/kote/voice", "commit": first, "run": run}
    }
    assert json.loads(NodeHub._plugins_message(rows, "nas"))["installs"] == {}

    # A new version waits with its commit; the node moves only when it is approved.
    newer = manifest(
        version="0.2.0",
        run={"command": "uv", "args": ["run", "voice", "-q"]},
        server="http://127.0.0.1:8792",
    )
    found = change(client, github, plugin["id"], newer)
    assert found["source_commit"] == first
    assert found["update"]["run_changed"] and found["update"]["commit"] != first
    approved = client.post(
        f"/api/plugins/{plugin['id']}/approve",
        json={"fingerprint": found["update"]["fingerprint"]},
    ).json()["plugin"]
    assert approved["source_commit"] == found["update"]["commit"]
    assert approved["base_url"] == "http://127.0.0.1:8792"  # where the new manifest says

    # A commit that changes neither the manifest nor the script is no new version.
    github.put(newer, SCRIPT + " ")
    github.put(newer)
    assert change(client, github, plugin["id"], newer)["update"] is None

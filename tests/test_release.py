"""New releases on a server and the owner's Update button (release.py, deploy/upgrade.sh)."""

import json
import subprocess
from pathlib import Path

import pytest
from fake_ollama import FakeOllama

from prophet import release

ROOT = Path(__file__).parent.parent
UPGRADE = ROOT / "deploy" / "upgrade.sh"


def git(where: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(where), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def write_release(where: Path, version: str, migrations: int, note: str) -> None:
    (where / "pyproject.toml").write_text(f'[project]\nname = "prophet"\nversion = "{version}"\n')
    old = (where / "CHANGELOG.md").read_text() if (where / "CHANGELOG.md").exists() else ""
    body = old.split("## Unreleased\n", 1)[-1]
    head = f"# Changelog\n\n## Unreleased\n\n## {version}\n\n{note}\n"
    (where / "CHANGELOG.md").write_text(head + body)
    folder = where / "src" / "prophet" / "migrations"
    folder.mkdir(parents=True, exist_ok=True)
    for n in range(1, migrations + 1):
        (folder / f"{n:04d}_m.sql").write_text("SELECT 1;\n")
    git(where, "add", "-A")
    git(where, "commit", "-qm", version)


@pytest.fixture
def server(tmp_path):
    """A developer's clone that publishes `release`, and a server's clone of it at 1.0.0."""
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
    dev = tmp_path / "dev"
    subprocess.run(["git", "init", "-q", "-b", "main", str(dev)], check=True)
    git(dev, "config", "user.email", "t@example.com")
    git(dev, "config", "user.name", "T")
    write_release(dev, "1.0.0", 2, "- First.")
    git(dev, "remote", "add", "origin", str(origin))
    git(dev, "push", "-q", "origin", "main:release")
    clone = tmp_path / "server"
    subprocess.run(["git", "clone", "-q", "-b", "release", str(origin), str(clone)], check=True)

    def publish(version: str, migrations: int, note: str) -> None:
        write_release(dev, version, migrations, note)
        git(dev, "push", "-q", "origin", "main:release")
        git(clone, "fetch", "-q", "origin", "release")  # what release-check.sh does

    return clone, publish


def test_notes_are_the_sections_after_the_running_version():
    text = (
        "# Changelog\n\n## Unreleased\n\n- soon\n\n"
        "## 1.2.0\n\n- b\n\n## 1.1.0\n\n- a\n\n## 1.0.0\n\n- old\n"
    )
    assert release.notes(text, "1.0.0") == "## 1.2.0\n\n- b\n\n## 1.1.0\n\n- a"


def test_a_newer_release_on_the_branch_is_available(server):
    clone, publish = server
    assert release.available(clone, "1.0.0") is None  # nothing new fetched
    publish("1.1.0", 2, "- New button.")
    found = release.available(clone, "1.0.0")
    assert found["version"] == "1.1.0" and "- New button." in found["notes"]
    assert "- First." not in found["notes"]
    assert release.available(clone, "1.1.0") is None  # not newer than what runs


def run_upgrade(clone: Path, tmp_path: Path, step_exit: str) -> dict:
    step = tmp_path / "step.sh"
    step.write_text(f"#!/bin/sh\n{step_exit}\n")
    step.chmod(0o755)
    deploy = clone / "deploy"
    deploy.mkdir(exist_ok=True)
    (deploy / "upgrade.sh").write_bytes(UPGRADE.read_bytes())
    (deploy / "upgrade.sh").chmod(0o755)
    state = tmp_path / "state"
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "XDG_STATE_HOME": str(state)}
    env["PROPHET_UPDATE_STEP"] = str(step)
    subprocess.run([str(deploy / "upgrade.sh")], env=env, capture_output=True, check=False)
    return json.loads((state / "prophet" / "update.json").read_text())


def test_update_takes_the_release(server, tmp_path):
    clone, publish = server
    publish("1.1.0", 3, "- More.")
    status = run_upgrade(clone, tmp_path, "exit 0")
    assert status["state"] == "done" and (status["from"], status["to"]) == ("1.0.0", "1.1.0")
    assert git(clone, "rev-parse", "HEAD") == git(clone, "rev-parse", "origin/release")


def test_a_release_that_does_not_start_goes_back_when_it_added_no_migrations(server, tmp_path):
    clone, publish = server
    before = git(clone, "rev-parse", "HEAD")
    publish("1.0.1", 2, "- Fix.")
    status = run_upgrade(clone, tmp_path, "exit 1")
    assert status["state"] == "failed"  # the stand-in fails on the old code too
    assert git(clone, "rev-parse", "HEAD") == before

    step_once = 'f="$HOME/ran"; if [ -f "$f" ]; then exit 0; fi; touch "$f"; exit 1'
    status = run_upgrade(clone, tmp_path, step_once)
    assert status["state"] == "rolled_back" and "back on 1.0.0" in status["note"]
    assert git(clone, "rev-parse", "HEAD") == before


def test_a_release_with_new_migrations_stays_and_points_at_the_backup(server, tmp_path):
    clone, publish = server
    publish("1.1.0", 3, "- Schema.")
    status = run_upgrade(clone, tmp_path, "exit 1")
    assert status["state"] == "failed" and "backup" in status["note"]
    assert git(clone, "rev-parse", "HEAD") == git(clone, "rev-parse", "origin/release")


def test_the_update_button_needs_a_server_install_and_a_new_release(
    make_client, server, tmp_path, monkeypatch
):
    clone, publish = server
    client = make_client(FakeOllama())
    monkeypatch.setattr(release, "repo", lambda: clone)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    started = []
    monkeypatch.setattr(release, "start", lambda: started.append(True))

    body = client.get("/api/release").json()
    assert body["deployed"] is False and body["available"] is None
    assert client.post("/api/release/update").json()["detail"] == "not_a_server_install"

    unit = tmp_path / "config" / "systemd" / "user" / release.UNIT
    unit.parent.mkdir(parents=True)
    unit.write_text("[Service]\n")
    current = client.get("/api/release").json()["version"]
    assert client.post("/api/release/update").json()["detail"] == "no_new_release"

    newer = ".".join([str(int(current.split(".")[0]) + 1), "0", "0"])
    publish(newer, 2, "- Next.")
    body = client.get("/api/release").json()
    assert body["available"]["version"] == newer and body["checked_at"]
    assert client.post("/api/release/update").json() == {"started": True, "to": newer}
    assert started == [True]

    state = tmp_path / "state" / "prophet"
    state.mkdir(parents=True)
    (state / "update.json").write_text(json.dumps({"state": "running", "to": newer}))
    assert client.post("/api/release/update").json()["detail"] == "update_running"
    assert started == [True]


def test_check_now_starts_the_release_check_outside_the_core(
    make_client, server, tmp_path, monkeypatch
):
    clone, _ = server
    client = make_client(FakeOllama())
    monkeypatch.setattr(release, "repo", lambda: clone)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    started = []
    monkeypatch.setattr(release, "start", lambda unit=release.UNIT: started.append(unit))

    assert client.post("/api/release/check").json()["detail"] == "not_a_server_install"
    unit = tmp_path / "config" / "systemd" / "user" / release.UNIT
    unit.parent.mkdir(parents=True)
    unit.write_text("[Service]\n")
    body = client.post("/api/release/check").json()
    assert body["started"] is True and started == [release.CHECK_UNIT]

    state = tmp_path / "state" / "prophet"
    state.mkdir(parents=True)
    (state / "update.json").write_text(json.dumps({"state": "running", "to": "9.0.0"}))
    assert client.post("/api/release/check").json()["detail"] == "update_running"
    assert started == [release.CHECK_UNIT]

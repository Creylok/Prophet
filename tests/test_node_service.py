"""prophet-node as a service: the launchd and systemd files, and the commands run."""

import plistlib

import pytest

from prophet_node.service import service


class Recorder:
    def __init__(self, fail=()):
        self.calls, self.fail = [], fail

    def __call__(self, cmd):
        self.calls.append(cmd)
        return not any(word in cmd for word in self.fail)


def test_linux_gets_a_systemd_user_service(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "/home/u/.local/bin:/usr/bin")
    run = Recorder(fail=("is-active",))  # no system-wide service
    said = service("install", system="Linux", home=tmp_path, run=run)
    unit = (tmp_path / ".config/systemd/user/prophet-node.service").read_text()
    assert " run\n" in unit and "Restart=always" in unit and "WantedBy=default.target" in unit
    assert 'Environment="PATH=/home/u/.local/bin:/usr/bin"' in unit
    assert ["systemctl", "--user", "enable", "prophet-node.service"] in run.calls
    assert ["systemctl", "--user", "restart", "prophet-node.service"] in run.calls
    assert run.calls[-1][:2] == ["loginctl", "enable-linger"]
    assert "runs as a service" in said and "journalctl" in said

    run = Recorder()
    assert "removed" in service("remove", system="Linux", home=tmp_path, run=run)
    assert not (tmp_path / ".config/systemd/user/prophet-node.service").exists()
    assert "no prophet-node service" in service("restart", system="Linux", home=tmp_path, run=run)


def test_linux_refuses_next_to_a_system_wide_service(tmp_path):
    with pytest.raises(SystemExit, match="system-wide"):
        service("install", system="Linux", home=tmp_path, run=Recorder())


def test_macos_gets_a_launchd_agent_that_keeps_running(tmp_path):
    run = Recorder(fail=("bootout",))  # not loaded yet
    service("install", system="Darwin", home=tmp_path, run=run)
    plist = plistlib.loads((tmp_path / "Library/LaunchAgents/com.prophet.node.plist").read_bytes())
    assert plist["ProgramArguments"][1:] == ["run"]
    assert plist["RunAtLoad"] is True and plist["KeepAlive"] is True
    assert "PATH" in plist["EnvironmentVariables"]
    assert [c[1] for c in run.calls] == ["bootout", "bootstrap"]


def test_a_failing_start_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr("prophet_node.service.time.sleep", lambda s: None)
    with pytest.raises(SystemExit, match="bootstrap"):
        service("install", system="Darwin", home=tmp_path, run=Recorder(fail=("bootstrap",)))


def test_windows_has_no_service(tmp_path):
    with pytest.raises(SystemExit, match="Windows"):
        service("install", system="Windows", home=tmp_path, run=Recorder())

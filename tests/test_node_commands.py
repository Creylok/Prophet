"""Shell commands on a node: in a sandbox, in a granted folder, nothing else."""

import asyncio
import os
import re
from pathlib import Path

import pytest

from prophet_node import commands, files

needs_sandbox = pytest.mark.skipif(
    commands.sandbox() != "bubblewrap", reason="needs bubblewrap (Linux) to run commands"
)


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    project = h / "Work" / "notes"
    (project / "sub").mkdir(parents=True)
    (project / "a.txt").write_text("alpha\nbeta\n")
    (project / ".env").write_text("TOKEN=s3cret\n")
    (project / ".git" / "hooks").mkdir(parents=True)
    (project / ".git" / "config").write_text("[core]\n")
    (h / ".ssh").mkdir()
    (h / ".ssh" / "id_ed25519").write_text("PRIVATE KEY\n")
    (h / ".aws").mkdir()
    (h / ".aws" / "credentials").write_text("aws secret\n")
    (h / "Private").mkdir()
    (h / "Private" / "diary.txt").write_text("dear diary\n")
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("PROPHET_NODE_DATA", str(h / ".local" / "share" / "prophet-node"))
    monkeypatch.setenv("SOME_TOKEN", "leaked-if-seen")
    return h


def run(home, command, **kw):
    root = str(home / "Work" / "notes")
    return asyncio.run(
        commands.run({"root": root, "cwd": kw.pop("cwd", root), "command": command, **kw})
    )


def test_arguments_and_folder_are_checked(home):
    for bad, match in [
        ({"command": ""}, "command"),
        ({"command": "ls", "timeout": 0}, "timeout"),
        ({"command": "ls", "timeout": 7201}, "timeout"),
        ({"command": "ls", "write": "yes"}, "write and network"),
        ({"command": "ls", "cwd": str(home / "Private")}, "outside the granted folder"),
        ({"command": "ls", "cwd": str(home / "Work" / "notes" / "a.txt")}, "not a folder"),
    ]:
        args = {"root": str(home / "Work" / "notes"), "cwd": str(home / "Work" / "notes"), **bad}
        with pytest.raises(commands.CommandError, match=match):
            asyncio.run(commands.run(args))
    with pytest.raises(commands.CommandError, match="never gives out"):
        asyncio.run(commands.run({"root": str(home / ".ssh"), "command": "ls"}))


def test_no_sandbox_no_command(home, monkeypatch):
    monkeypatch.setattr(commands, "sandbox", lambda: None)
    with pytest.raises(commands.CommandError, match="no sandbox"):
        run(home, "echo hi")


def test_the_seatbelt_profile_hides_the_home_and_keeps_writes_in(home):
    root, tmp = home / "Work" / "notes", Path("/private/tmp/x")
    read = commands.seatbelt_profile(root, tmp, home, False, False, [home / ".cargo"])
    assert "(allow default)" in read and "(deny network*)" in read
    assert '(deny file-read-data file-read-xattr (subpath "/Users")' in read
    assert f'(subpath "{root}")' in read and f'(subpath "{home / ".ssh"}")' in read
    assert "\\.env" in read
    assert f'(allow file-write* (subpath "{root}"))' not in read
    write = commands.seatbelt_profile(root, tmp, home, True, True, [])
    assert f'(allow file-write* (subpath "{root}"))' in write
    assert '(regex #"/\\.git/hooks/")' in write and "(deny network*)" not in write
    # macOS's bash 3.2 writes a here document in /var/tmp or /tmp (task #116).
    assert '(regex #"^/private/var/tmp/sh-thd")' in read
    # Seatbelt's regex has no optional groups or alternation: they match nothing.
    for profile in (read, write):
        for rule in re.findall(r'#"([^"]*)"', profile):
            assert "?" not in rule and "|" not in rule, rule
    # A deny names file-read-data: Seatbelt lets the folder's file-read-data allow
    # beat a bare file-read* deny (seen on the owner's Mac).
    assert "(deny file-read* file-read-data file-read-metadata file-read-xattr" in read
    # .env files found in the folder are named one by one, after the folder is allowed.
    env = root / ".env"
    named = commands.seatbelt_profile(root, tmp, home, False, False, [], [env])
    assert named.index(f'(subpath "{env}")') > named.index(f'(subpath "{root}")')
    # Later rules win: the secrets are denied after the folder is allowed.
    assert write.rindex(str(home / ".ssh")) > write.index(f'(allow file-write* (subpath "{root}"))')


@needs_sandbox
def test_a_command_reads_the_folder_and_nothing_else(home):
    out = run(home, "cat a.txt; pwd; echo HOME=$HOME; env | grep -c TOKEN || true")
    assert out["exit_code"] == 0 and out["sandbox"] == "bubblewrap"
    assert "alpha" in out["output"] and str(home / "Work" / "notes") in out["output"]
    assert "HOME=/tmp/home" in out["output"] and "leaked" not in out["output"]
    for secret in [
        ".env",
        "../../.ssh/id_ed25519",
        "../../.aws/credentials",
        "../../Private/diary.txt",
    ]:
        got = run(home, f"cat {secret}")
        assert got["exit_code"] != 0 and "s3cret" not in got["output"], secret
        assert "PRIVATE" not in got["output"] and "dear diary" not in got["output"]


@needs_sandbox
def test_without_write_nothing_is_written(home):
    out = run(home, "echo x > new.txt")
    assert out["exit_code"] != 0 and not (home / "Work" / "notes" / "new.txt").exists()
    assert "files" not in out and "snapshot" not in out
    out = run(home, "echo x > /tmp/scratch && cat /tmp/scratch")  # its own temporary folder
    assert out["exit_code"] == 0 and out["output"].strip() == "x"


@needs_sandbox
def test_python_compiles_in_a_read_only_folder(home):
    """Task #115: `python3 -m py_compile` wrote __pycache__ in the folder and failed."""
    (home / "Work" / "notes" / "ok.py").write_text("x = 1\n")
    out = run(home, "python3 -m py_compile ok.py && python3 -c 'import ok'")
    assert out["exit_code"] == 0, out
    assert not (home / "Work" / "notes" / "__pycache__").exists()


@needs_sandbox
def test_with_write_the_folder_changes_with_a_snapshot_and_a_list(home):
    project = home / "Work" / "notes"
    out = run(home, "echo new > b.txt && echo more >> a.txt && rm -r sub", write=True)
    assert out["exit_code"] == 0
    assert out["files"] == {"created": ["b.txt"], "changed": ["a.txt"], "deleted": []}
    assert (project / "b.txt").read_text() == "new\n"
    snap = Path(out["snapshot"])
    assert snap.is_relative_to(files.data_dir()) and (snap / "a.txt").read_text() == "alpha\nbeta\n"
    # Outside the folder, git's hooks and config and the secrets stay as they were.
    for target in ["../../Private/x", ".git/hooks/pre-commit", ".git/config", ".env"]:
        got = run(home, f"echo evil > {target}", write=True)
        assert got["exit_code"] != 0, target
    assert (project / ".git" / "config").read_text() == "[core]\n"
    assert (project / ".env").read_text() == "TOKEN=s3cret\n"
    assert not (project / ".git" / "hooks" / "pre-commit").exists()


NETS = "tail -n +3 /proc/net/dev | cut -d: -f1"


@needs_sandbox
def test_no_network_unless_asked(home):
    assert run(home, NETS)["output"].split() == ["lo"]
    assert "lo" in run(home, NETS, network=True)["output"].split()
    assert len(run(home, NETS, network=True)["output"].split()) > 1


@needs_sandbox
def test_timeout_kills_everything_and_output_is_cut(home):
    out = run(home, "sleep 30 & sleep 30", timeout=1)
    assert out["timed_out"] and out["seconds"] < 10
    out = run(home, "yes 0123456789 | head -c 200000")
    assert out["cut"] and out["output_bytes"] == 200000
    assert len(out["output"]) < commands.OUTPUT_HEAD + commands.OUTPUT_TAIL + 100
    assert "bytes cut" in out["output"]


@needs_sandbox
def test_background_work_does_not_outlive_the_command(home):
    marker = home / "Work" / "notes" / "late.txt"
    out = run(home, "(sleep 2; echo late > late.txt) & echo done", write=True)
    assert out["exit_code"] == 0 and out["seconds"] < 6
    import time

    time.sleep(3)
    assert not marker.exists()
    assert os.environ["SOME_TOKEN"]  # the node's own environment is untouched


@needs_sandbox
def test_normal_mode_opens_env_files_and_config_but_masks_the_values(home):
    (home / ".config" / "app").mkdir(parents=True)
    (home / ".config" / "app" / "settings.toml").write_text("theme = dark\n")
    (home / ".config" / "gh").mkdir()
    (home / ".config" / "gh" / "hosts.yml").write_text("oauth_token: gho_secret\n")
    out = run(home, "cat .env && cat $XDG_CONFIG_HOME/app/settings.toml", mode="normal")
    assert out["exit_code"] == 0, out["output"]
    assert "TOKEN=***" in out["output"] and "s3cret" not in out["output"]
    assert "theme = dark" in out["output"] and out["mode"] == "normal"
    # A program still gets the value: only the output is masked.
    out = run(home, "grep -c s3cret .env", mode="normal")
    assert out["output"].strip() == "1"
    for secret in ["$XDG_CONFIG_HOME/gh/hosts.yml", "../../.ssh/id_ed25519"]:
        got = run(home, f"cat {secret}", mode="normal")
        assert got["exit_code"] != 0 and "secret" not in got["output"].replace("cat", "")
        assert "PRIVATE" not in got["output"]
    # Safe mode still hides them.
    assert run(home, "cat .env")["exit_code"] != 0
    # Writing .env needs write, as any file.
    out = run(home, "echo TOKEN=new > .env", mode="normal", write=True)
    assert out["exit_code"] == 0 and (home / "Work" / "notes" / ".env").read_text() == "TOKEN=new\n"


def test_wild_mode_runs_anywhere_as_this_user(home):
    private = home / "Private"
    out = run(
        home,
        "cat diary.txt; echo HOME=$HOME; echo T=$SOME_TOKEN; echo D=$PROPHET_NODE_DATA",
        mode="wild",
        cwd=str(private),
    )
    assert out["exit_code"] == 0 and out["sandbox"] == "none" and out["mode"] == "wild"
    text = out["output"]
    assert "dear diary" in text and f"HOME={home}" in text and "T=leaked-if-seen" in text
    assert "D=\n" in text or text.rstrip().endswith("D=")  # the node's own variables stay out
    with pytest.raises(commands.CommandError, match="full path"):
        asyncio.run(commands.run({"command": "ls", "cwd": "notes", "mode": "wild"}))
    with pytest.raises(commands.CommandError, match="mode"):
        run(home, "ls", mode="crazy")


def test_env_values_are_read_for_masking():
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / ".env"
        p.write_text('# c\nA="long-secret-1"\nexport B=another1\nPORT=8080\nEMPTY=\n')
        assert commands._secrets([p]) == ["long-secret-1", "another1"]
        assert commands._mask("a long-secret-1 b another1 8080", commands._secrets([p])) == (
            "a *** b *** 8080"
        )


def test_the_seatbelt_profile_in_normal_mode_opens_env_and_config(home):
    root, tmp = home / "Work" / "notes", Path("/private/tmp/x")
    env = root / ".env"
    safe = commands.seatbelt_profile(root, tmp, home, False, False, [], [env])
    normal = commands.seatbelt_profile(root, tmp, home, False, False, [], [env], normal=True)
    assert "\\.env" in safe and f'(subpath "{env}")' in safe
    assert "\\.env" not in normal and f'(subpath "{env}")' not in normal
    assert f'(subpath "{home / ".config"}")' in normal and f'(subpath "{home / ".ssh"}")' in normal
    # gh's token stays hidden: denied after ~/.config is allowed.
    assert normal.rindex(str(home / ".config" / "gh")) > normal.index(str(home / ".config"))


def test_python_packages_have_a_folder_of_their_own(home):
    """pip installs into the packages folder (with the network) and every later
    command's Python sees it: a script can import a library without wild mode."""
    root, tmp = home / "Work" / "notes", Path("/private/tmp/x")
    pkgs = commands.packages(home)
    assert pkgs == home / ".local" / "share" / "prophet-packages" and pkgs.is_dir()
    assert not commands._inside(pkgs, commands.files.data_dir())  # not the node's hidden data
    env = commands._env(home, "/tmp/home", "/tmp", pkgs=pkgs)
    assert env["PYTHONUSERBASE"] == str(pkgs) and env["PIP_USER"] == "1"
    assert env["PATH"].split(":")[0] == str(pkgs / "bin")
    assert "PYTHONUSERBASE" not in commands._env(home, "/tmp/home", "/tmp")
    offline = commands.seatbelt_profile(root, tmp, home, False, False, [], pkgs=pkgs)
    online = commands.seatbelt_profile(root, tmp, home, False, True, [], pkgs=pkgs)
    allow_read = next(x for x in offline.splitlines() if x.startswith("(allow file-read-data"))
    assert f'(subpath "{pkgs}")' in allow_read
    assert f'(allow file-write* (subpath "{pkgs}"))' not in offline
    assert f'(allow file-write* (subpath "{pkgs}"))' in online
    args = commands.bwrap_args(root, root, home, False, False, [], [], [], pkgs=pkgs)
    assert ["--ro-bind", str(pkgs), str(pkgs)] == args[args.index(str(pkgs)) - 1 :][:3]
    args = commands.bwrap_args(root, root, home, False, True, [], [], [], pkgs=pkgs)
    assert ["--bind", str(pkgs), str(pkgs)] == args[args.index(str(pkgs)) - 1 :][:3]


@needs_sandbox
def test_the_packages_folder_is_written_only_with_the_network(home):
    pkgs = commands.packages(home)
    probe = "python3 -c 'import site; print(site.USER_BASE)' && touch \"$PYTHONUSERBASE/x\""
    out = run(home, probe)
    assert out["output"].splitlines()[0] == str(pkgs) and out["exit_code"] != 0
    assert not (pkgs / "x").exists()
    assert run(home, probe, network=True)["exit_code"] == 0
    assert (pkgs / "x").exists()

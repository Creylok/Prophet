"""One release number: the core, the node and the CHANGELOG agree, and Omniscient shows it."""

import re
import tomllib
from pathlib import Path

from fake_ollama import FakeOllama

from prophet import __version__

ROOT = Path(__file__).parent.parent


def project_version(path: Path) -> str:
    return tomllib.loads(path.read_text("utf-8"))["project"]["version"]


def test_the_core_and_the_node_share_one_version():
    core = project_version(ROOT / "pyproject.toml")
    assert re.fullmatch(r"\d+\.\d+\.\d+", core)
    assert project_version(ROOT / "node" / "pyproject.toml") == core


def test_the_changelog_names_the_version_after_unreleased():
    headings = re.findall(r"^## (.+)$", (ROOT / "CHANGELOG.md").read_text("utf-8"), re.M)
    released = [h for h in headings if h != "Unreleased"]
    assert headings.index(released[0]) <= 1  # only Unreleased may stand above it
    assert released[0] == project_version(ROOT / "pyproject.toml")


def test_health_reports_the_installed_version(make_client):
    body = make_client(FakeOllama()).get("/health").json()
    assert body["version"] == __version__ == project_version(ROOT / "pyproject.toml")


def test_a_node_reports_its_release_without_the_build_id():
    from prophet_node import daemon

    assert daemon._info()["version"] == project_version(ROOT / "node" / "pyproject.toml")

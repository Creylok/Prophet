"""Every test run gets its own throwaway database.

`PROPHET_TEST_ADMIN_URL` points at a Postgres server where the tests may
create and drop databases (default: the local dev server from
`compose.dev.yaml`). Tests never touch a database they did not create.
"""

import os
import uuid

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

ADMIN_URL = os.environ.get(
    "PROPHET_TEST_ADMIN_URL", "postgresql://postgres:postgres@localhost:5432/postgres"
)


@pytest.fixture(autouse=True)
def memory_off_unless_asked(monkeypatch):
    """Memory is on by default for the owner; in tests the Memory role would take
    the fake model's queued replies, so a test switches it on when it is about it."""
    from prophet import facts

    monkeypatch.setattr(facts, "DEFAULT_ON", False)


@pytest.fixture(autouse=True)
def goal_loop_off(monkeypatch):
    """The goal loop would start checks on its own; a test calls tick() instead."""
    from prophet import goals

    monkeypatch.setattr(goals, "LOOP_ON", False)


@pytest.fixture(autouse=True)
def no_retry_waits(monkeypatch):
    """Retries of failed model and tool calls happen at once in tests."""
    from prophet import agent

    monkeypatch.setattr(agent, "MODEL_RETRY_WAITS", (0.0, 0.0))
    monkeypatch.setattr(agent, "OFFLINE_WAITS", (0.0, 0.0, 0.0))
    monkeypatch.setattr(agent, "TOOL_RETRY_WAITS", (0.0, 0.0, 0.0))


@pytest.fixture(autouse=True)
def vault_key(tmp_path, monkeypatch):
    """Every app in a test encrypts with a throwaway key, never the owner's."""
    from prophet import app
    from prophet.vault import Vault

    path = tmp_path / "vault" / "secret.key"
    monkeypatch.setattr(app, "Vault", lambda _key_file: Vault(path))
    return path


@pytest.fixture
def database_url():
    name = f"prophet_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    try:
        yield make_conninfo(ADMIN_URL, dbname=name)
    finally:
        with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
            admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


@pytest.fixture
def make_client(database_url):
    """Build a signed-in client for an app that talks to a FakeOllama."""
    from fastapi.testclient import TestClient

    from prophet.app import create_app
    from prophet.auth import set_password
    from prophet.config import Settings
    from prophet.migrate import migrate

    migrate(database_url)
    set_password(database_url, "correct horse")
    clients = []

    def build(fake, model="qwen:27b", nodes=(("gpu", "http://gpu:11434"),), github=None):
        app = create_app(
            Settings(database_url=database_url),
            llm_transport=fake.transport(),
            github_transport=github,
        )
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        assert client.post("/api/login", json={"password": "correct horse"}).status_code == 200
        for name, url in nodes:
            assert client.post("/api/llm-nodes", json={"name": name, "base_url": url}).is_success
        if model:
            assert client.put("/api/settings/model", json={"model": model}).is_success
        return client

    yield build
    for client in clients:
        client.__exit__(None, None, None)

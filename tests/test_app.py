from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from prophet.app import create_app
from prophet.config import Settings, load_settings
from prophet.migrate import latest_version, migrate


def test_health_reports_schema(database_url):
    migrate(database_url)
    with TestClient(create_app(Settings(database_url=database_url))) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["schema"] == latest_version()


def test_omniscient_page_is_served(database_url):
    migrate(database_url)
    with TestClient(create_app(Settings(database_url=database_url))) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "Omniscient" in response.text


def test_omniscient_css_is_served(database_url):
    migrate(database_url)
    with TestClient(create_app(Settings(database_url=database_url))) as client:
        response = client.get("/static/app.css")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/css")
    assert ".btn" in response.text


def test_soul_script_is_served_with_an_etag(database_url):
    migrate(database_url)
    with TestClient(create_app(Settings(database_url=database_url))) as client:
        page = client.get("/")
        first = client.get("/static/soul.js")
        again = client.get("/static/soul.js", headers={"If-None-Match": first.headers["etag"]})
    assert 'data-tab="soul"' in page.text
    assert first.status_code == 200
    assert first.headers["content-type"].startswith("text/javascript")
    assert "export{" in first.text.replace(" ", "")  # the module's open()
    assert again.status_code == 304
    assert again.content == b""


def test_fonts_are_served_from_a_fixed_list(database_url):
    migrate(database_url)
    with TestClient(create_app(Settings(database_url=database_url))) as client:
        ok = client.get("/static/fonts/geist-cyrillic-wght-normal.woff2")
        missing = client.get("/static/fonts/nope.woff2")
        outside = client.get("/static/fonts/..%2Findex.html")
    assert ok.status_code == 200
    assert ok.headers["content-type"] == "font/woff2"
    assert ok.content[:4] == b"wOF2"
    assert missing.status_code == 404
    assert outside.status_code == 404
    css = (Path(__file__).parents[1] / "src/prophet/web/app.css").read_text()
    assert "/static/fonts/geist-cyrillic-wght-normal.woff2" in css


def test_refuses_to_start_on_an_old_schema(database_url):
    with pytest.raises(RuntimeError, match="prophet migrate"):
        with TestClient(create_app(Settings(database_url=database_url))):
            pass


def test_database_url_is_required():
    with pytest.raises(SystemExit):
        load_settings({})


def test_chat_messages_page_back_and_refresh_from_an_id(make_client, database_url):
    import psycopg
    from fake_ollama import FakeOllama

    client = make_client(FakeOllama())
    with psycopg.connect(database_url, autocommit=True) as conn:
        ids = [
            conn.execute(
                "INSERT INTO messages (conversation_id, role, content, channel)"
                " VALUES (1, 'user', %s, 'web') RETURNING id",
                (f"m{n}",),
            ).fetchone()[0]
            for n in range(50)
        ]

    def said(**params):
        return [m["content"] for m in client.get("/api/messages", params=params).json()]

    # The chat opens on its latest 20, oldest first.
    assert said(limit=20) == [f"m{n}" for n in range(30, 50)]
    # Scrolled to the top: the 20 before the first one shown.
    assert said(limit=20, before=ids[30]) == [f"m{n}" for n in range(10, 30)]
    assert said(limit=20, before=ids[10]) == [f"m{n}" for n in range(10)]
    assert said(limit=20, before=ids[0]) == []
    # A refresh keeps everything from the oldest message shown.
    assert said(limit=2000, since=ids[10]) == [f"m{n}" for n in range(10, 50)]

from fastapi.testclient import TestClient

from prophet.app import create_app
from prophet.auth import hash_password, set_password, verify_password
from prophet.config import Settings
from prophet.migrate import migrate


def test_password_hash_round_trip():
    stored = hash_password("correct horse")
    assert verify_password("correct horse", stored)
    assert not verify_password("wrong horse", stored)
    assert not verify_password("correct horse", "garbage")


def test_api_needs_a_session(database_url):
    migrate(database_url)
    set_password(database_url, "correct horse")
    with TestClient(create_app(Settings(database_url=database_url))) as client:
        assert client.get("/api/me").status_code == 401
        assert client.post("/api/messages", json={"text": "hi"}).status_code == 401
        assert client.post("/api/login", json={"password": "nope"}).status_code == 401
        assert client.get("/api/me").status_code == 401
        assert client.post("/api/login", json={"password": "correct horse"}).status_code == 200
        assert client.get("/api/me").status_code == 200
        assert client.post("/api/logout").status_code == 200
        assert client.get("/api/me").status_code == 401


def test_new_password_signs_everyone_out(database_url):
    migrate(database_url)
    set_password(database_url, "correct horse")
    with TestClient(create_app(Settings(database_url=database_url))) as client:
        client.post("/api/login", json={"password": "correct horse"})
        set_password(database_url, "battery staple")
        assert client.get("/api/me").status_code == 401


def test_no_password_set_means_no_login(database_url):
    migrate(database_url)
    with TestClient(create_app(Settings(database_url=database_url))) as client:
        assert client.post("/api/login", json={"password": ""}).status_code == 401


def test_wrong_passwords_make_an_address_wait(database_url, monkeypatch):
    import prophet.app

    async def no_sleep(_):
        return None

    monkeypatch.setattr(prophet.app.asyncio, "sleep", no_sleep)
    migrate(database_url)
    set_password(database_url, "correct horse")
    with TestClient(create_app(Settings(database_url=database_url))) as client:
        for _ in range(5):
            assert client.post("/api/login", json={"password": "nope"}).status_code == 401
        refused = client.post("/api/login", json={"password": "correct horse"})
        assert refused.status_code == 429 and refused.json()["detail"] == "too_many_attempts"
        assert 0 < int(refused.headers["Retry-After"]) <= 60
        client.app.state.attempts.failed.clear()  # the minute has passed
        assert client.post("/api/login", json={"password": "correct horse"}).status_code == 200
        cookie = client.post("/api/login", json={"password": "correct horse"})
        assert "secure" not in cookie.headers["set-cookie"].lower()  # plain HTTP on the LAN
        https = client.post(
            "/api/login",
            json={"password": "correct horse"},
            headers={"X-Forwarded-Proto": "https"},
        )
        assert "secure" in https.headers["set-cookie"].lower()


def test_attempts_wait_a_minute_then_a_quarter_hour():
    from prophet.auth import Attempts

    now = [1000.0]
    a = Attempts(clock=lambda: now[0])
    for _ in range(4):
        a.fail("10.0.0.5")
    assert a.wait("10.0.0.5") == 0
    a.fail("10.0.0.5")
    assert a.wait("10.0.0.5") == 60 and a.wait("10.0.0.6") == 0
    for _ in range(15):
        now[0] += 55
        a.fail("10.0.0.5")
    now[0] += 61
    assert 800 < a.wait("10.0.0.5") <= 900  # 20 in a quarter of an hour
    a.ok("10.0.0.5")
    assert a.wait("10.0.0.5") == 0


def test_answers_carry_safety_headers_and_a_slow_check_blocks_nothing(database_url, monkeypatch):
    import time

    import prophet.auth

    migrate(database_url)
    set_password(database_url, "correct horse")
    real = prophet.auth.verify_password

    def slow(password, stored):
        time.sleep(1.0)
        return real(password, stored)

    monkeypatch.setattr(prophet.auth, "verify_password", slow)
    with TestClient(create_app(Settings(database_url=database_url))) as client:
        page = client.get("/")
        assert page.headers["x-frame-options"] == "DENY"
        assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
        assert page.headers["x-content-type-options"] == "nosniff"

        import threading

        started = time.monotonic()
        t = threading.Thread(
            target=lambda: client.post("/api/login", json={"password": "correct horse"})
        )
        t.start()
        time.sleep(0.2)
        assert client.get("/api/me").status_code == 401  # answered while scrypt runs
        assert time.monotonic() - started < 0.9
        t.join()

"""Settings → Telemetry: every machine's load for Prometheus at /metrics."""

import psycopg
from fake_ollama import FakeOllama

from prophet import __version__, telemetry


def test_the_text_format_has_each_metric_once_and_escaped_labels():
    report = {
        "at": "2026-12-02T10:00:00+00:00",
        "cpu": 12.5,
        "ram_used": 8e9,
        "ram_total": 32e9,
        "swap_used": 0,
        "swap_total": 2e9,
        "uptime": 3600.0,
        "net_recv": 1000,
        "net_sent": 2000,
        "load": [0.5, 0.25, None],
        "disks": [{"mount": '/mnt/"x"', "used": 1e9, "total": 2e9}],
        "gpus": [
            {
                "name": "RTX 4090",
                "util": 87,
                "temp": 71,
                "mem_used": 1,
                "mem_total": 2,
                "power": 312.4,
            }
        ],
    }
    text = telemetry.render(
        "1.2.3",
        ["gpu", "mac"],
        {"gpu": report, "mac": None},
        [{"name": "ollama", "healthy": True, "busy": 1, "slots": 2}],
    )
    assert 'prophet_info{version="1.2.3"} 1' in text
    assert 'prophet_node_up{node="gpu"} 1' in text and 'prophet_node_up{node="mac"} 0' in text
    assert 'prophet_node_cpu_percent{node="gpu"} 12.5' in text
    assert 'prophet_node_memory_total_bytes{node="gpu"} 32000000000' in text
    assert 'prophet_node_load5{node="gpu"} 0.25' in text and "prophet_node_load15" not in text
    assert 'prophet_node_disk_used_bytes{mount="/mnt/\\"x\\"",node="gpu"} 1000000000' in text
    assert 'prophet_node_gpu_power_watts{node="gpu",gpu="0",name="RTX 4090"} 312.4' in text
    assert "# TYPE prophet_node_network_received_bytes_total counter" in text
    assert 'prophet_node_network_sent_bytes_total{node="gpu"} 2000' in text
    assert 'prophet_model_server_busy{server="ollama"} 1' in text
    assert text.count("# TYPE prophet_node_up gauge") == 1
    assert text.count('node="mac"') == 1  # an offline node: only up 0


def test_metrics_need_the_owners_key(make_client, database_url):
    client = make_client(FakeOllama())
    with psycopg.connect(database_url) as conn:
        conn.execute("INSERT INTO nodes (name, token_hash) VALUES ('mac', 'x')")
    assert client.get("/api/telemetry").json() == {"on": False}
    assert client.get("/metrics").status_code == 404  # off: there is no such page

    key = client.post("/api/telemetry/key").json()["key"]
    state = client.get("/api/telemetry").json()
    assert state["on"] and state["hint"] == "…" + key[-4:] and key not in str(state)

    client.cookies.clear()  # Prometheus has no session, only the key
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer pt_wrong"}).status_code == 401
    answer = client.get("/metrics", headers={"Authorization": f"Bearer {key}"})
    assert answer.status_code == 200 and answer.headers["content-type"].startswith("text/plain")
    assert f'prophet_info{{version="{__version__}"}} 1' in answer.text
    assert 'prophet_node_up{node="mac"} 0' in answer.text
    assert 'prophet_model_server_slots{server="gpu"}' in answer.text
    assert client.get("/api/telemetry").status_code == 401  # the key is not a sign-in

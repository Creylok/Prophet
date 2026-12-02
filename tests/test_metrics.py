"""A node's load report: read on the node, checked by the core."""

import asyncio

from prophet.app import _machine_of
from prophet.nodes import _metrics
from prophet_node import metrics


def test_nvidia_smi_rows_are_parsed():
    text = (
        "NVIDIA GeForce RTX 4090, 87, 71, 20480, 24564, 312.45\n"
        "Tesla T4, [N/A], 40, 100, 15360\n\n"  # an older row without power
    )
    assert metrics.parse_gpus(text) == [
        {
            "name": "NVIDIA GeForce RTX 4090",
            "util": 87.0,
            "temp": 71.0,
            "mem_used": 20480 * 2**20,
            "mem_total": 24564 * 2**20,
            "power": 312.45,
        },
        {
            "name": "Tesla T4",
            "util": None,
            "temp": 40.0,
            "mem_used": 100 * 2**20,
            "mem_total": 15360 * 2**20,
            "power": None,
        },
    ]
    assert metrics.parse_gpus("garbage") == []


def test_a_machine_without_nvidia_smi_reports_no_gpus(monkeypatch):
    monkeypatch.setattr(metrics.shutil, "which", lambda name: None)
    load = asyncio.run(metrics.collect())
    assert load["gpus"] == []
    assert 0 <= load["cpu"] <= 100 and 0 < load["ram_used"] <= load["ram_total"]
    assert load["uptime"] > 0 and load["net_recv"] >= 0 and load["disks"]
    assert all(0 < d["used"] <= d["total"] for d in load["disks"] if d["used"])


def test_the_core_keeps_only_numbers_it_expects():
    kept = _metrics(
        {
            "type": "metrics",
            "cpu": 12.5,
            "ram_used": True,  # not a number
            "ram_total": -1,
            "gpus": [{"name": "x" * 200, "util": 50, "temp": "hot", "cmd": "rm"}, "junk"],
            "extra": "dropped",
        }
    )
    assert kept["cpu"] == 12.5 and kept["ram_used"] is None and kept["ram_total"] is None
    assert kept["gpus"] == [
        {
            "name": "x" * 80,
            "util": 50,
            "temp": None,
            "mem_used": None,
            "mem_total": None,
            "power": None,
        }
    ]
    assert kept["load"] is None and kept["disks"] == [] and kept["net_recv"] is None
    assert set(kept) == {
        "at",
        "cpu",
        "ram_used",
        "ram_total",
        "swap_used",
        "swap_total",
        "uptime",
        "net_recv",
        "net_sent",
        "load",
        "disks",
        "gpus",
    }
    more = _metrics(
        {
            "load": [0.5, 1, "x"],
            "disks": [{"mount": "/", "used": 5, "total": 10}, {"used": 1}, "junk"],
            "net_recv": 123,
        }
    )
    assert more["load"] == [0.5, 1, None] and more["net_recv"] == 123
    assert more["disks"] == [{"mount": "/", "used": 5, "total": 10}]


def test_a_model_server_is_matched_to_the_node_it_runs_on():
    nodes = [
        {"name": "mac", "info": {"hostname": "Alexs-MacBook.local", "addresses": ["10.0.0.5"]}},
        {"name": "gpu", "info": {"hostname": "GPU-PC", "addresses": ["10.0.0.100"]}},
        {"name": "old", "info": {}},
    ]
    assert _machine_of("http://10.0.0.100:11434", nodes) == "gpu"
    assert _machine_of("http://gpu-pc:11434", nodes) == "gpu"
    assert _machine_of("http://alexs-macbook:11434", nodes) == "mac"
    assert _machine_of("http://127.0.0.1:11434", nodes) is None  # the core's own machine
    assert _machine_of("http://10.0.0.9:11434", nodes) is None

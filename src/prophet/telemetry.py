"""Settings → Telemetry: the load of every machine for Prometheus.

The core already gets a load report from each node every few seconds (CPU,
RAM, swap, load, disks, network, NVIDIA GPUs; `prophet_node/metrics.py`) and
knows how busy each model server is. `GET /metrics` gives the latest of it in
Prometheus's text format, to a Prometheus that has the owner's telemetry key
(`Authorization: Bearer <key>`). Without a key the page does not exist. It
keeps no history: Prometheus does (`deploy/telemetry/`).
"""

import hashlib
import hmac
import math
import secrets
from datetime import UTC, datetime

from psycopg.types.json import Jsonb

PREFIX = "pt_"
SETTING = "telemetry"


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


async def _stored(db) -> dict:
    async with db.connection() as conn:
        row = await (
            await conn.execute("SELECT value FROM settings WHERE key = %s", (SETTING,))
        ).fetchone()
    return row["value"] if row and isinstance(row["value"], dict) else {}


async def state(db) -> dict:
    stored = await _stored(db)
    if not stored.get("key_hash"):
        return {"on": False}
    return {"on": True, "hint": stored.get("hint"), "created_at": stored.get("created_at")}


async def new_key(db) -> str:
    """A new key, shown once; the old one stops working."""
    key = PREFIX + secrets.token_urlsafe(32)
    value = {
        "key_hash": _hash(key),
        "hint": "…" + key[-4:],
        "created_at": datetime.now(UTC).isoformat(),
    }
    async with db.connection() as conn:
        await conn.execute(
            "INSERT INTO settings (key, value) VALUES (%s, %s)"
            " ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
            (SETTING, Jsonb(value)),
        )
    return key


async def turn_off(db) -> None:
    async with db.connection() as conn:
        await conn.execute("DELETE FROM settings WHERE key = %s", (SETTING,))


async def check(db, key: str | None) -> bool | None:
    """True for the key, False for a wrong one, None when telemetry is off."""
    stored = (await _stored(db)).get("key_hash")
    if not stored:
        return None
    if not key or len(key) > 200:
        return False
    return hmac.compare_digest(stored, _hash(key))


def _label(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _number(value) -> str:
    """Exact: byte counters must keep every digit for Prometheus's rate()."""
    value = float(value)
    return str(int(value)) if value.is_integer() and abs(value) < 2**53 else repr(value)


class _Out:
    """Prometheus text format: each metric's HELP and TYPE once, then its samples."""

    def __init__(self):
        self.metrics: dict[str, tuple[str, str, list[str]]] = {}

    def add(self, name: str, kind: str, help_: str, value, /, **labels) -> None:
        if value is None or isinstance(value, bool) or not math.isfinite(value):
            return
        if name not in self.metrics:
            self.metrics[name] = (kind, help_, [])
        tags = ",".join(f'{k}="{_label(v)}"' for k, v in labels.items())
        self.metrics[name][2].append(
            f"{name}{{{tags}}} {_number(value)}" if tags else f"{name} {_number(value)}"
        )

    def text(self) -> str:
        lines = []
        for name, (kind, help_, samples) in self.metrics.items():
            lines += [f"# HELP {name} {help_}", f"# TYPE {name} {kind}", *samples]
        return "\n".join(lines) + "\n"


def render(
    version: str, nodes: list[str], reports: dict[str, dict | None], servers: list[dict]
) -> str:
    """`nodes`: every node the core knows; `reports`: the latest load report of
    those online; `servers`: the model servers' load (`Pool.load`)."""
    out = _Out()
    out.add("prophet_info", "gauge", "The Prophet core, with its version.", 1, version=version)
    now = datetime.now(UTC)
    for name in nodes:
        m = reports.get(name)
        out.add(
            "prophet_node_up",
            "gauge",
            "1 when the node is connected to the core.",
            1 if m else 0,
            node=name,
        )
        if not m:
            continue
        node = {"node": name}
        if m.get("at"):
            age = (now - datetime.fromisoformat(m["at"])).total_seconds()
            out.add(
                "prophet_node_report_age_seconds",
                "gauge",
                "Seconds since the node's last load report.",
                age,
                **node,
            )
        out.add("prophet_node_cpu_percent", "gauge", "CPU in use, percent.", m.get("cpu"), **node)
        for key, metric, help_ in (
            ("ram_used", "prophet_node_memory_used_bytes", "RAM in use."),
            ("ram_total", "prophet_node_memory_total_bytes", "RAM in all."),
            ("swap_used", "prophet_node_swap_used_bytes", "Swap in use."),
            ("swap_total", "prophet_node_swap_total_bytes", "Swap in all."),
            ("uptime", "prophet_node_uptime_seconds", "Seconds since the machine booted."),
        ):
            out.add(metric, "gauge", help_, m.get(key), **node)
        for key, metric, help_ in (
            ("net_recv", "prophet_node_network_received_bytes_total", "Bytes received since boot."),
            ("net_sent", "prophet_node_network_sent_bytes_total", "Bytes sent since boot."),
        ):
            out.add(metric, "counter", help_, m.get(key), **node)
        for minutes, value in zip((1, 5, 15), m.get("load") or (), strict=False):
            out.add(
                f"prophet_node_load{minutes}",
                "gauge",
                f"Load average over {minutes} min.",
                value,
                **node,
            )
        for d in m.get("disks") or ():
            out.add(
                "prophet_node_disk_used_bytes",
                "gauge",
                "Disk space in use.",
                d.get("used"),
                mount=d["mount"],
                **node,
            )
            out.add(
                "prophet_node_disk_total_bytes",
                "gauge",
                "Disk space in all.",
                d.get("total"),
                mount=d["mount"],
                **node,
            )
        for i, g in enumerate(m.get("gpus") or ()):
            gpu = {**node, "gpu": str(i), "name": g.get("name", "")}
            out.add(
                "prophet_node_gpu_utilization_percent",
                "gauge",
                "GPU in use, percent.",
                g.get("util"),
                **gpu,
            )
            out.add(
                "prophet_node_gpu_temperature_celsius",
                "gauge",
                "GPU temperature.",
                g.get("temp"),
                **gpu,
            )
            out.add(
                "prophet_node_gpu_memory_used_bytes",
                "gauge",
                "GPU memory in use.",
                g.get("mem_used"),
                **gpu,
            )
            out.add(
                "prophet_node_gpu_memory_total_bytes",
                "gauge",
                "GPU memory in all.",
                g.get("mem_total"),
                **gpu,
            )
            out.add(
                "prophet_node_gpu_power_watts", "gauge", "GPU power draw.", g.get("power"), **gpu
            )
    for s in servers:
        server = {"server": s["name"]}
        out.add(
            "prophet_model_server_up",
            "gauge",
            "1 when the model server answers.",
            1 if s["healthy"] else 0,
            **server,
        )
        out.add(
            "prophet_model_server_busy",
            "gauge",
            "Model calls running on the server.",
            s["busy"],
            **server,
        )
        out.add(
            "prophet_model_server_slots",
            "gauge",
            "Calls the server may run at once.",
            s["slots"],
            **server,
        )
    return out.text()

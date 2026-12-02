"""How busy this machine is: CPU, RAM, swap, load, disks, network and NVIDIA GPUs.

All but the GPUs come from psutil. GPUs come from `nvidia-smi`, which ships
with the NVIDIA driver, run with fixed arguments: nothing from the core
or a task reaches the command line. A machine without NVIDIA GPUs (a Mac,
say) reports no GPUs.
"""

import asyncio
import logging
import os
import shutil
import time

log = logging.getLogger("prophet_node")

GPU_QUERY = "name,utilization.gpu,temperature.gpu,memory.used,memory.total,power.draw"
DISKS_MAX = 8
GPU_TIMEOUT = 5.0


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:  # "[N/A]", "[Not Supported]"
        return None


def parse_gpus(text: str) -> list[dict]:
    """Rows of `nvidia-smi --query-gpu=GPU_QUERY --format=csv,noheader,nounits`."""
    gpus = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) not in (5, 6) or not parts[0]:
            continue
        util, temp, used, total = (_number(p) for p in parts[1:5])
        power = _number(parts[5]) if len(parts) == 6 else None
        gpus.append(
            {
                "name": parts[0],
                "util": util,  # percent
                "temp": temp,  # °C
                "mem_used": int(used * 2**20) if used is not None else None,  # bytes
                "mem_total": int(total * 2**20) if total is not None else None,
                "power": power,  # watts
            }
        )
    return gpus


async def gpus() -> list[dict]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    try:
        proc = await asyncio.create_subprocess_exec(
            exe,
            f"--query-gpu={GPU_QUERY}",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), GPU_TIMEOUT)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return []
    except OSError as exc:
        log.debug("nvidia-smi failed: %s", exc)
        return []
    return parse_gpus(out.decode(errors="replace")) if proc.returncode == 0 else []


def cpu_ram() -> dict:
    try:
        import psutil
    except ImportError:  # the node still runs, without these numbers
        return {"cpu": None, "ram_used": None, "ram_total": None}
    memory = psutil.virtual_memory()
    return {
        "cpu": psutil.cpu_percent(interval=None),  # percent since the previous call
        "ram_used": memory.total - memory.available,
        "ram_total": memory.total,
    }


def system() -> dict:
    """Swap, load, uptime, disks and network: what a server's dashboard shows
    besides CPU and RAM. Network bytes are totals since boot (Prometheus
    turns them into a rate)."""
    try:
        import psutil
    except ImportError:
        return {}
    out: dict = {}
    swap = psutil.swap_memory()
    out["swap_used"], out["swap_total"] = swap.used, swap.total
    try:
        out["load"] = list(os.getloadavg())
    except OSError:  # Windows
        pass
    out["uptime"] = max(0.0, time.time() - psutil.boot_time())
    disks, seen = [], set()
    for part in psutil.disk_partitions(all=False):
        if part.device in seen or part.mountpoint.startswith(("/snap", "/boot", "/System/Volumes")):
            continue
        try:
            usage = psutil.disk_usage(part.mountpoint)
        except OSError:  # a drive that went away, a CD tray
            continue
        seen.add(part.device)
        disks.append({"mount": part.mountpoint, "used": usage.used, "total": usage.total})
        if len(disks) == DISKS_MAX:
            break
    out["disks"] = disks
    counters = psutil.net_io_counters(pernic=True)
    lan = [c for name, c in counters.items() if not name.startswith(("lo", "docker", "veth"))]
    out["net_recv"] = sum(c.bytes_recv for c in lan)
    out["net_sent"] = sum(c.bytes_sent for c in lan)
    return out


async def collect() -> dict:
    return {**cpu_ram(), **system(), "gpus": await gpus()}


def addresses() -> list[str]:
    """This machine's network addresses, so the core can tell which model server runs here."""
    try:
        import psutil
    except ImportError:
        return []
    found = set()
    for addrs in psutil.net_if_addrs().values():
        for a in addrs:
            local = a.address.startswith(("127.", "::1", "fe80"))
            if a.family.name in ("AF_INET", "AF_INET6") and not local:
                found.add(a.address.split("%")[0])
    return sorted(found)

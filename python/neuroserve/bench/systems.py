"""Compares whole servers on the same workloads (Day 64, docs/comparison.md).

    uv run --no-project --python 3.12 --with httpx --with nvidia-ml-py --with pyyaml \\
        python python/neuroserve/bench/systems.py --plan benchmarks/systems/day64.yaml \\
        --out-dir benchmarks/results/raw/systems-day64

Where compare.py switches the policy of one running server, this starts and stops whole servers,
one at a time on the one GPU: NeuroServe at older tags (their own worktrees, built in the dev
container), today's build with one optimization switched off at a time, and vLLM. Every server gets
the same seeded schedules (workload.py), sent by the same client (loadgen.py), measured on the
client so every server is measured the same way:

- TTFT: sent -> first text;  e2e: sent -> [DONE];
- TPOT: (e2e - TTFT) / (output tokens - 1), per request: the mean time per output token after the
  first (a server's streamed chunks can hold several tokens, so per-chunk gaps are not comparable);
- output tokens/s over the run, and failures, and requests that did not return max_tokens tokens.

For every round, each server is started, warmed up (a short run, discarded), runs every profile
with that round's seed, and is stopped; the order of the servers follows a balanced (Williams)
design from round to round. GPU clocks, temperature and power are sampled (NVML) during each run.
Runs from the host (WSL), not the dev container: it starts the containers and vLLM itself.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # run as a script: import the bench package without neuroserve's
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import bench  # noqa: F401  (the compiled engine is not needed on the host)

    __package__ = "bench"

import httpx
import yaml

from . import loadgen
from .compare import balanced_orders
from .gpu_monitor import GpuSampler
from .workload import (
    DATASET_SHA256,
    DATASET_VERSION,
    PROFILES,
    PlannedRequest,
    build_schedule,
    schedule_digest,
)

REPO = Path(__file__).resolve().parents[3]

# (key, label, lower is better)
METRICS = (
    ("ttft_p50_ms", "TTFT P50", True), ("ttft_p95_ms", "TTFT P95", True), ("ttft_p99_ms", "TTFT P99", True),
    ("tpot_p50_ms", "TPOT P50", True), ("tpot_p95_ms", "TPOT P95", True),
    ("e2e_p50_ms", "e2e P50", True), ("e2e_p95_ms", "e2e P95", True),
    ("output_tokens_per_s", "output tok/s", False),
)


# ---- Requests -------------------------------------------------------------------------------------

def for_server(schedule: list[PlannedRequest], kind: str) -> list[PlannedRequest]:
    """The schedule as this kind of server takes it: the same prompts, lengths and times. vLLM reads
    ignore_eos at the top level of the body (NeuroServe in its "neuroserve" block), and gets
    temperature 0: NeuroServe decodes greedily, and vLLM would otherwise sample (temperature 1)."""
    if kind == "neuroserve":
        return schedule
    if kind != "vllm":
        raise ValueError(f"unknown server kind {kind!r}")
    out = []
    for p in schedule:
        body = {k: v for k, v in p.body.items() if k != "neuroserve"}
        body["ignore_eos"] = bool((p.body.get("neuroserve") or {}).get("ignore_eos"))
        body.setdefault("temperature", 0.0)
        out.append(PlannedRequest(p.index, p.at_s, p.endpoint, p.prompt_id, p.max_tokens, body))
    return out


def run_metrics(results: list[loadgen.RequestResult], schedule: list[PlannedRequest],
                duration_s: float) -> dict[str, Any]:
    """The compared numbers of one run, all measured on the client."""
    ok = [r for r in results if r.ok]
    wanted = {p.index: p.max_tokens for p in schedule}

    def pct(values: list[float], q: float) -> float | None:
        v = loadgen.percentile(values, q)
        return round(v, 3) if v is not None else None

    ttft = [r.ttft_ms for r in ok if r.ttft_ms is not None]
    e2e = [r.e2e_ms for r in ok if r.e2e_ms is not None]
    tpot = [(r.e2e_ms - r.ttft_ms) / (r.completion_tokens - 1) for r in ok
            if r.e2e_ms is not None and r.ttft_ms is not None and (r.completion_tokens or 0) > 1]
    tokens = sum(r.completion_tokens or 0 for r in ok)
    short = sum(1 for r in ok if r.completion_tokens != wanted[r.index])
    errors: dict[str, int] = {}
    for r in results:
        if not r.ok:
            code = r.error or f"http_{r.status}"
            errors[code] = errors.get(code, 0) + 1
    return {
        "requests": len(results), "succeeded": len(ok), "failed": len(results) - len(ok), "errors": errors,
        "wrong_length": short,
        "ttft_p50_ms": pct(ttft, 0.5), "ttft_p95_ms": pct(ttft, 0.95), "ttft_p99_ms": pct(ttft, 0.99),
        "tpot_p50_ms": pct(tpot, 0.5), "tpot_p95_ms": pct(tpot, 0.95),
        "e2e_p50_ms": pct(e2e, 0.5), "e2e_p95_ms": pct(e2e, 0.95),
        "output_tokens_per_s": round(tokens / duration_s, 1) if duration_s > 0 else None,
    }


# ---- Host memory ----------------------------------------------------------------------------------

def host_memory(meminfo: str | None = None, vmstat: str | None = None) -> dict[str, float]:
    """RAM available and swap in use (MiB), and the pages swapped in and out since boot (Linux).
    A run during which the host swapped is slow for reasons that are not the server's."""
    def read(path: str) -> str:
        try:
            return Path(path).read_text(encoding="utf-8")
        except OSError:
            return ""

    fields: dict[str, float] = {}
    for line in (meminfo if meminfo is not None else read("/proc/meminfo")).splitlines():
        key, _, rest = line.partition(":")
        if rest.strip():
            fields[key.strip()] = float(rest.split()[0])  # kB
    counters = {}
    for line in (vmstat if vmstat is not None else read("/proc/vmstat")).splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in ("pswpin", "pswpout"):
            counters[parts[0]] = float(parts[1])
    out: dict[str, float] = {}
    if "MemAvailable" in fields:
        out["available_mib"] = round(fields["MemAvailable"] / 1024, 1)
    if "SwapTotal" in fields and "SwapFree" in fields:
        out["swap_used_mib"] = round((fields["SwapTotal"] - fields["SwapFree"]) / 1024, 1)
    out.update(counters)
    return out


def swap_during(before: dict[str, float], after: dict[str, float]) -> dict[str, float | None]:
    """MiB swapped in and out between two host_memory() readings (4 KiB pages)."""
    def delta(key: str) -> float | None:
        if key not in before or key not in after:
            return None
        return round((after[key] - before[key]) * 4 / 1024, 1)

    return {"swap_in_mib": delta("pswpin"), "swap_out_mib": delta("pswpout"),
            "available_mib_start": before.get("available_mib"), "available_mib_end": after.get("available_mib")}


def wait_gpu_idle(gpu_index: int, timeout_s: float = 120.0, idle_mib: float = 300.0) -> float | None:
    """Until the GPU's used memory falls to idle_mib (a stopped server's processes have let go of
    it); returns the used MiB at the end, or None without NVML."""
    try:
        import pynvml  # nvidia-ml-py
        pynvml.nvmlInit()
    except Exception:  # noqa: BLE001  (no NVML: nothing to wait for)
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        start = time.monotonic()
        while True:
            used = pynvml.nvmlDeviceGetMemoryInfo(handle).used / 2**20
            if used <= idle_mib or time.monotonic() - start > timeout_s:
                return round(used, 1)
            time.sleep(1.0)
    finally:
        pynvml.nvmlShutdown()


# ---- Servers --------------------------------------------------------------------------------------

def neuroserve_config(base: dict[str, Any], system: dict[str, Any], port: int) -> dict[str, Any]:
    """configs/dev.yaml of the system's tree, with the plan's overrides, served on all interfaces of
    the container (the port is published on the host's localhost only, by dev.sh)."""
    cfg = json.loads(json.dumps(base))
    for section in ("model", "engine", "limits", "logging"):
        if system.get(section):
            cfg.setdefault(section, {}).update(system[section])
    cfg.setdefault("server", {}).update(host="0.0.0.0", port=port)
    cfg.setdefault("logging", {}).update(level="WARNING")
    return cfg


def server_command(system: dict[str, Any], port: int, config_rel: str | None) -> tuple[list[str], dict, Path]:
    """The command that starts the server in the foreground, its environment, and its directory."""
    env = dict(os.environ)
    if system["kind"] == "neuroserve":
        root = (REPO / system.get("root", ".")).resolve()
        env["NS_PUBLISH_PORT"] = str(port)
        inner = f"PYTHONPATH=python exec python3 -m neuroserve.server --config {shlex.quote(config_rel or '')}"
        return ["bash", str(root / "scripts" / "dev.sh"), "bash", "-c", inner], env, root
    cmd = [os.path.expanduser(str(c)) for c in system["command"]]
    cmd = [c.replace("{port}", str(port)) for c in cmd]
    env.update({k: str(v) for k, v in (system.get("env") or {}).items()})
    return cmd, env, REPO


class Running:
    """One server process, started in its own process group and stopped with SIGINT (then SIGKILL)."""

    def __init__(self, system: dict[str, Any], port: int, log_path: Path) -> None:
        self.system, self.port = system, port
        self.url = f"http://127.0.0.1:{port}"
        self.config_path: Path | None = None
        config_rel = None
        if system["kind"] == "neuroserve":
            root = (REPO / system.get("root", ".")).resolve()
            base = yaml.safe_load((root / "configs" / "dev.yaml").read_text(encoding="utf-8"))
            self.config_path = root / f".bench-{system['name']}.yaml"
            self.config_path.write_text(yaml.safe_dump(neuroserve_config(base, system, port), sort_keys=False),
                                        encoding="utf-8")
            config_rel = self.config_path.name
        cmd, env, cwd = server_command(system, port, config_rel)
        self.log = log_path.open("w", encoding="utf-8")
        self.log.write("$ " + shlex.join(cmd) + "\n")
        self.log.flush()
        self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=self.log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)

    def wait_ready(self, timeout_s: float) -> float:
        start = time.monotonic()
        while time.monotonic() - start < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.system['name']} exited with {self.proc.returncode} before it was "
                                   f"ready; see {self.log.name}")
            try:
                r = httpx.get(self.url + "/v1/models", timeout=2.0)
                if r.status_code == 200 and r.json().get("data"):
                    return time.monotonic() - start
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(1.0)
        raise RuntimeError(f"{self.system['name']} not ready after {timeout_s:.0f} s; see {self.log.name}")

    def stop(self, timeout_s: float = 60.0) -> None:
        try:
            if self.proc.poll() is None:
                os.killpg(self.proc.pid, signal.SIGINT)
                try:
                    self.proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    pass
            # Whatever is left of the group (vLLM's engine runs in a child process): it would hold
            # RAM, CPU or GPU memory through the next server's runs.
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            self.proc.wait(timeout=30)
        except ProcessLookupError:
            pass
        finally:
            self.log.close()
            if self.config_path is not None:
                self.config_path.unlink(missing_ok=True)


def wait_port_free(port: int, timeout_s: float = 60.0) -> None:
    """Until nothing answers on the port (a stopped container can take a moment to go)."""
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        try:
            httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=1.0)
        except httpx.HTTPError:
            return
        time.sleep(1.0)
    raise RuntimeError(f"port {port} still answers {timeout_s:.0f} s after the server was stopped")


# ---- Report ---------------------------------------------------------------------------------------

def aggregate(runs: list[dict[str, Any]], systems: list[str], reference: str) -> dict[str, Any]:
    """Per profile and system: median and range of each metric over the rounds, and the median of
    the per-round change against the reference system (paired by round)."""
    out: dict[str, Any] = {}
    for profile in dict.fromkeys(r["profile"] for r in runs):
        out[profile] = {}
        by = {s: {r["round"]: r for r in runs if r["profile"] == profile and r["system"] == s} for s in systems}
        for s in systems:
            rounds = by[s]
            if not rounds:
                continue
            entry: dict[str, Any] = {"rounds": len(rounds),
                                     "failed": sum(r["metrics"]["failed"] for r in rounds.values()),
                                     "wrong_length": sum(r["metrics"]["wrong_length"] for r in rounds.values())}
            for key, _, _ in METRICS:
                vals = [r["metrics"][key] for r in rounds.values() if r["metrics"][key] is not None]
                ratios = [rounds[k]["metrics"][key] / by[reference][k]["metrics"][key]
                          for k in rounds if k in by[reference] and rounds[k]["metrics"][key] is not None
                          and by[reference][k]["metrics"][key]]
                entry[key] = {"median": round(statistics.median(vals), 3) if vals else None,
                              "min": min(vals) if vals else None, "max": max(vals) if vals else None,
                              "vs_reference": round(statistics.median(ratios), 4) if ratios else None}
            swapped = [(r.get("host") or {}).get("swap_in_mib") for r in rounds.values()]
            swapped = [v for v in swapped if v is not None]
            entry["swap_in_mib_max"] = max(swapped) if swapped else None
            entry["timed_out"] = sum(1 for r in rounds.values() if r["metrics"].get("errors", {}).get("run_timeout"))
            clocks = [r["gpu"]["summary"].get("sm_clock_mhz_median") for r in rounds.values()
                      if r.get("gpu", {}).get("summary")]
            clocks = [c for c in clocks if c]
            entry["sm_clock_mhz"] = round(statistics.median(clocks)) if clocks else None
            out[profile][s] = entry
    return out


def _fmt(v: float | None, digits: int = 1) -> str:
    return "-" if v is None else f"{v:,.{digits}f}"


def _change(ratio: float | None, lower_is_better: bool) -> str:
    if ratio is None:
        return "-"
    pct = (ratio - 1) * 100
    better = (pct < 0) == lower_is_better
    mark = "" if abs(pct) < 3 else (" ✓" if better else " ✗")
    return f"{pct:+.0f}%{mark}"


def render_markdown(summary: dict[str, Any]) -> str:
    meta, agg = summary["meta"], summary["aggregate"]
    ref = meta["reference"]
    lines = [
        "# NeuroServe against its earlier versions and vLLM",
        "",
        (f"- Servers, one at a time on one GPU: {', '.join(f'`{s}`' for s in meta['systems'])}. "
         f"Reference: `{ref}`."),
        (f"- {meta['measured_rounds']} rounds; in each, every server was started, warmed up "
         f"({meta['warmup_requests']} requests, discarded), ran every profile with the round's seed, and was "
         "stopped; the server order is balanced across rounds. Medians over rounds; the change against the "
         "reference is the median of per-round ratios (paired). ✓ / ✗: better / worse by 3% or more."),
        ("- Measured on the client, identically for every server: TTFT (sent -> first text), TPOT "
         "((e2e - TTFT) / (output tokens - 1), per request), e2e, output tokens/s."),
        (f"- Dataset {meta['dataset']['version']}; every request asks for exactly max_tokens tokens "
         "(ignore_eos)."),
        "",
    ]
    for profile, systems in agg.items():
        desc = PROFILES[profile].description if profile in PROFILES else ""
        lines += [f"## {profile}", "", desc, "",
                  ("| server | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 | e2e P95 | tok/s | TTFT P95 vs ref | "
                   "TPOT P50 vs ref | e2e P95 vs ref | tok/s vs ref | failed | SM MHz | swapped in (MiB, max) |"),
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for s, e in systems.items():
            def m(key: str, e: dict[str, Any] = e) -> str:
                return _fmt(e[key]["median"], 0 if "ttft" in key or "e2e" in key else 1)

            def c(key: str, e: dict[str, Any] = e, s: str = s) -> str:
                return "" if s == ref else _change(e[key]["vs_reference"], key != "output_tokens_per_s")

            failed = f"{e['failed']}" + (f" ({e['wrong_length']} short)" if e["wrong_length"] else "")
            if e.get("timed_out"):
                failed += f", {e['timed_out']} run(s) timed out"
            swap = "-" if e.get("swap_in_mib_max") is None else _fmt(e["swap_in_mib_max"], 0)
            lines.append(f"| `{s}` | {m('ttft_p50_ms')} | {m('ttft_p95_ms')} | {m('tpot_p50_ms')} | "
                         f"{m('tpot_p95_ms')} | {m('e2e_p95_ms')} | {m('output_tokens_per_s')} | "
                         f"{c('ttft_p95_ms')} | {c('tpot_p50_ms')} | {c('e2e_p95_ms')} | "
                         f"{c('output_tokens_per_s')} | {failed} | {e['sm_clock_mhz'] or '-'} | {swap} |")
        lines.append("")
    lines += [("Times in ms. TPOT: time per output token after the first. Swapped in: the most the host paged "
               "back from swap during one of the server's runs (a run that swapped is slowed by the host, not "
               "the server)."), ""]
    if summary.get("startup"):
        lines += ["## Startup (s, to /v1/models answering)", "", "| server | median | max |", "| --- | --- | --- |"]
        for s, times in summary["startup"].items():
            lines.append(f"| `{s}` | {_fmt(statistics.median(times))} | {_fmt(max(times))} |")
        lines.append("")
    return "\n".join(lines)


def write_summary(out_dir: Path, summary: dict[str, Any]) -> None:
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")


def rerender(out_dir: Path) -> dict[str, Any]:
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    summary["aggregate"] = aggregate(summary["runs"], summary["meta"]["systems"], summary["meta"]["reference"])
    write_summary(out_dir, summary)
    return summary


# ---- Main -----------------------------------------------------------------------------------------

def load_runs(runs_dir: Path) -> list[dict[str, Any]]:
    """The runs already saved in runs_dir, without their per-request detail (for --resume)."""
    runs = []
    for path in sorted(runs_dir.glob("r*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data.pop("requests", None)
        data["gpu"] = {k: v for k, v in (data.get("gpu") or {}).items() if k != "samples"}
        runs.append(data)
    return runs


def load_plan(path: Path) -> dict[str, Any]:
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    systems = plan.get("systems") or []
    names = [s.get("name") for s in systems]
    if len(systems) < 2 or len(set(names)) != len(names) or not all(names):
        raise ValueError("a plan needs 2+ systems with distinct names")
    for s in systems:
        if s.get("kind") not in ("neuroserve", "vllm"):
            raise ValueError(f"{s['name']}: kind must be neuroserve or vllm")
        if s["kind"] == "vllm" and not s.get("command"):
            raise ValueError(f"{s['name']}: a vllm system needs a command")
        if s["kind"] == "neuroserve":
            root = (REPO / s.get("root", ".")).resolve()
            if not (root / "scripts" / "dev.sh").exists():
                raise ValueError(f"{s['name']}: no scripts/dev.sh under {root}")
    plan.setdefault("reference", names[0])
    if plan["reference"] not in names:
        raise ValueError(f"reference {plan['reference']!r} is not a system")
    unknown = [p for p in plan.get("profiles", []) if p not in PROFILES]
    if unknown:
        raise ValueError(f"unknown profiles {unknown}")
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="systems.py", description=__doc__.split("\n")[0])
    parser.add_argument("--plan", type=Path, help="YAML: systems, profiles, reference")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--only", help="comma-separated system names: run just these (a smoke test)")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1, help="round r (from 1) uses seed + r - 1")
    parser.add_argument("--requests", type=int, help="override each profile's number of requests")
    parser.add_argument("--warmup-requests", type=int, default=16)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ready-timeout-s", type=float, default=900.0)
    parser.add_argument("--cooldown-s", type=float, default=5.0)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--run-timeout-s", type=float, default=600.0,
                        help="a run still going this long after its last request is due is cut off (run_timeout)")
    parser.add_argument("--resume", action="store_true", help="keep the runs already in --out-dir and do the rest")
    parser.add_argument("--rerender", type=Path, metavar="DIR", help="rebuild DIR's report from its runs")
    args = parser.parse_args(argv)
    if args.rerender:
        rerender(args.rerender)
        print((args.rerender / "summary.md").read_text(encoding="utf-8"))
        return 0
    if not args.plan or not args.out_dir:
        parser.error("--plan and --out-dir are required (or --rerender DIR)")
    plan = load_plan(args.plan)
    systems = plan["systems"]
    if args.only:
        keep = {n.strip() for n in args.only.split(",")}
        systems = [s for s in systems if s["name"] in keep]
        if not systems:
            parser.error(f"--only matches no system in {args.plan}")
    names = [s["name"] for s in systems]
    reference = plan["reference"] if plan["reference"] in names else names[0]
    profiles = plan.get("profiles") or ["short", "mixed", "long_prompt"]
    model = plan.get("model", "llama-3.2-1b-instruct")
    orders = balanced_orders(names) if len(names) > 1 else [names]
    runs_dir, logs_dir = args.out_dir / "runs", args.out_dir / "logs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    meta = {"started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "plan": str(args.plan),
            "systems": names, "reference": reference, "profiles": profiles, "model": model,
            "measured_rounds": args.rounds, "seeds": [args.seed + r for r in range(args.rounds)],
            "orders": orders, "warmup_requests": args.warmup_requests, "requests_override": args.requests,
            "dataset": {"version": DATASET_VERSION, "sha256": DATASET_SHA256},
            "plan_systems": systems}
    total = args.rounds * len(names) * len(profiles)
    print(f"{total} runs: {args.rounds} rounds x {len(names)} servers x {len(profiles)} profiles", flush=True)
    runs: list[dict[str, Any]] = load_runs(runs_dir) if args.resume else []
    done = {(r["round"], r["system"], r["profile"]) for r in runs}
    if runs:
        print(f"resuming: {len(runs)} runs already done", flush=True)
    startup: dict[str, list[float]] = {}
    started, measured_here = time.monotonic(), 0
    for round_index in range(args.rounds):
        seed = args.seed + round_index
        for name in orders[round_index % len(orders)]:
            system = next(s for s in systems if s["name"] == name)
            todo = [p for p in profiles if (round_index + 1, name, p) not in done]
            if not todo:
                continue
            wait_port_free(args.port)
            wait_gpu_idle(args.gpu_index)
            server = Running(system, args.port, logs_dir / f"r{round_index + 1:02d}-{name}.log")
            try:
                ready_s = server.wait_ready(args.ready_timeout_s)
                startup.setdefault(name, []).append(round(ready_s, 1))
                warm = for_server(build_schedule(PROFILES[profiles[0]], 0, model,
                                                 num_requests=args.warmup_requests), system["kind"])
                asyncio.run(loadgen.run_schedule(server.url, warm))
                for profile in todo:
                    schedule = build_schedule(PROFILES[profile], seed, model, num_requests=args.requests)
                    sent = for_server(schedule, system["kind"])
                    time.sleep(args.cooldown_s)
                    limit = schedule[-1].at_s + args.run_timeout_s
                    before = host_memory()
                    with GpuSampler(args.gpu_index) as sampler:
                        try:
                            results, duration = asyncio.run(
                                asyncio.wait_for(loadgen.run_schedule(server.url, sent), timeout=limit))
                        except TimeoutError:
                            results = [loadgen.RequestResult(p.index, p.prompt_id, p.at_s, error="run_timeout")
                                       for p in schedule]
                            duration = limit
                    gpu = sampler.result()
                    record = {"round": round_index + 1, "system": name, "kind": system["kind"],
                              "profile": profile, "seed": seed, "schedule_sha256": schedule_digest(schedule),
                              "duration_s": round(duration, 3),
                              "metrics": run_metrics(results, schedule, duration),
                              "host": swap_during(before, host_memory()),
                              "gpu": {k: v for k, v in gpu.items() if k != "samples"}}
                    runs.append(record)
                    measured_here += 1
                    (runs_dir / f"r{round_index + 1:02d}-{profile}-{name}.json").write_text(json.dumps(
                        {**record, "gpu": gpu, "requests": [asdict(r) for r in results]}, indent=2) + "\n",
                        encoding="utf-8")
                    m, g, h = record["metrics"], gpu.get("summary") or {}, record["host"]
                    left = (time.monotonic() - started) / measured_here * (total - len(runs)) / 60
                    clock = f" sm={g['sm_clock_mhz_median']:.0f}MHz" if g.get("sm_clock_mhz_median") else ""
                    if h.get("swap_in_mib"):
                        clock += f" swapped_in={h['swap_in_mib']:.0f}MiB"
                    print(f"[{len(runs):3d}/{total}] round {round_index + 1} {name:<22} {profile:<12} "
                          f"ok={m['succeeded']}/{m['requests']} ttft_p95={_fmt(m['ttft_p95_ms'], 0)} "
                          f"tpot_p50={_fmt(m['tpot_p50_ms'])} tok/s={_fmt(m['output_tokens_per_s'])}{clock} "
                          f"(~{left:.0f} min left)", flush=True)
                    if m["errors"].get("run_timeout"):
                        print(f"{name}: run cut off after {limit:.0f} s; skipping its other profiles this round",
                              flush=True)
                        break
            finally:
                server.stop()
    meta["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary = {"meta": meta, "startup": startup, "aggregate": aggregate(runs, names, reference), "runs": runs}
    write_summary(args.out_dir, summary)
    print(render_markdown(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())

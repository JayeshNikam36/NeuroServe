"""The servers comparison (Day 64, docs/comparison.md): the request bodies each kind of server gets,
the client-side metrics, the paired aggregation and the plan checks. No server, no GPU."""

import json
from pathlib import Path

import pytest
from neuroserve.bench import systems
from neuroserve.bench.loadgen import RequestResult
from neuroserve.bench.workload import PROFILES, build_schedule


def _schedule(n=6):
    return build_schedule(PROFILES["mixed"], 3, "m", num_requests=n)


def test_vllm_gets_the_same_requests_with_ignore_eos_at_the_top_level():
    schedule = _schedule()
    sent = systems.for_server(schedule, "vllm")
    assert systems.for_server(schedule, "neuroserve") is schedule
    for planned, v in zip(schedule, sent):
        assert "neuroserve" not in v.body and v.body["ignore_eos"] is True
        assert v.body["temperature"] == 0.0  # greedy, as NeuroServe decodes
        assert {k: x for k, x in v.body.items() if k not in ("ignore_eos", "temperature")} == \
            {k: x for k, x in planned.body.items() if k != "neuroserve"}
        assert "temperature" not in planned.body  # NeuroServe's own requests are unchanged
        assert (v.at_s, v.endpoint, v.max_tokens) == (planned.at_s, planned.endpoint, planned.max_tokens)
    with pytest.raises(ValueError):
        systems.for_server(schedule, "other")


def test_metrics_are_measured_on_the_client():
    schedule = _schedule(4)
    results = []
    for p in schedule:
        r = RequestResult(p.index, p.prompt_id, p.at_s, status=200, ttft_ms=100.0,
                          e2e_ms=100.0 + 10.0 * (p.max_tokens - 1), completion_tokens=p.max_tokens)
        results.append(r)
    results[1].completion_tokens -= 1           # one request came back one token short
    results[2].status, results[2].error = 503, "queue_timeout"
    m = systems.run_metrics(results, schedule, duration_s=2.0)
    assert m["succeeded"] == 3 and m["failed"] == 1 and m["errors"] == {"queue_timeout": 1}
    assert m["wrong_length"] == 1
    assert m["ttft_p50_ms"] == 100.0
    assert m["tpot_p50_ms"] == pytest.approx(10.0, rel=0.05)
    tokens = sum(r.completion_tokens for i, r in enumerate(results) if i != 2)
    assert m["output_tokens_per_s"] == round(tokens / 2.0, 1)


def _run(system, profile, rnd, ttft, tok_s):
    metrics = {k: None for k, _, _ in systems.METRICS}
    metrics.update(ttft_p95_ms=ttft, output_tokens_per_s=tok_s, failed=0, wrong_length=0)
    return {"system": system, "profile": profile, "round": rnd, "metrics": metrics,
            "gpu": {"summary": {"sm_clock_mhz_median": 2600}}}


def test_changes_are_paired_by_round_against_the_reference():
    runs = [_run("main", "short", 1, 100, 50), _run("main", "short", 2, 200, 50),
            _run("old", "short", 1, 150, 25), _run("old", "short", 2, 300, 25)]
    agg = systems.aggregate(runs, ["main", "old"], "main")
    old = agg["short"]["old"]
    assert old["ttft_p95_ms"]["median"] == 225 and old["ttft_p95_ms"]["vs_reference"] == 1.5
    assert old["output_tokens_per_s"]["vs_reference"] == 0.5
    md = systems.render_markdown({"meta": {"reference": "main", "systems": ["main", "old"], "measured_rounds": 2,
                                           "warmup_requests": 16, "dataset": {"version": "v1"}},
                                  "aggregate": agg, "startup": {"main": [10.0, 12.0]}})
    row = next(line for line in md.splitlines() if line.startswith("| `old`"))
    assert "+50% ✗" in row and "-50% ✗" in row  # slower TTFT and fewer tokens/s: both worse
    assert "| `main` | 11.0 | 12.0 |" in md


def test_neuroserve_config_keeps_the_tree_settings_and_applies_overrides():
    base = {"engine": {"num_pages": 2048, "cuda_graphs": True}, "server": {"host": "127.0.0.1", "port": 1}}
    cfg = systems.neuroserve_config(base, {"engine": {"cuda_graphs": False}}, 8123)
    assert cfg["engine"] == {"num_pages": 2048, "cuda_graphs": False}
    assert cfg["server"] == {"host": "0.0.0.0", "port": 8123}
    assert base["engine"]["cuda_graphs"] is True  # the base is not modified


def test_the_day64_plan_is_valid_where_its_trees_exist(tmp_path):
    plan = Path(__file__).resolve().parents[2] / "benchmarks" / "systems" / "day64.yaml"
    text = plan.read_text(encoding="utf-8")
    own = tmp_path / "plan.yaml"  # the plan without the tag worktrees, which a CI checkout lacks
    own.write_text(text.replace("root: ../NeuroServe-v0.1.0", "root: .").replace(
        "root: ../NeuroServe-v0.1.5-kv", "root: ."), encoding="utf-8")
    loaded = systems.load_plan(own)
    assert loaded["reference"] == "main" and len(loaded["systems"]) == 8
    bad = tmp_path / "bad.yaml"
    bad.write_text("systems: [{name: a, kind: neuroserve}, {name: a, kind: neuroserve}]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        systems.load_plan(bad)


def test_host_memory_and_swap_during_a_run():
    meminfo = "MemTotal: 8000000 kB\nMemAvailable: 2048000 kB\nSwapTotal: 4194304 kB\nSwapFree: 3145728 kB\n"
    before = systems.host_memory(meminfo, "pswpin 100\npswpout 50\nother 1\n")
    assert before == {"available_mib": 2000.0, "swap_used_mib": 1024.0, "pswpin": 100.0, "pswpout": 50.0}
    after = systems.host_memory(meminfo, "pswpin 612\npswpout 50\n")
    during = systems.swap_during(before, after)
    assert during["swap_in_mib"] == 2.0 and during["swap_out_mib"] == 0.0  # 512 pages of 4 KiB
    assert systems.swap_during({}, after)["swap_in_mib"] is None


def test_resume_reads_saved_runs_without_their_requests(tmp_path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    record = _run("main", "short", 1, 100, 50)
    record["gpu"]["samples"] = [1, 2]
    (runs_dir / "r01-short-main.json").write_text(json.dumps({**record, "requests": [{"index": 0}]}))
    (runs_dir / "notes.txt").write_text("ignored")
    loaded = systems.load_runs(runs_dir)
    assert len(loaded) == 1 and "requests" not in loaded[0] and "samples" not in loaded[0]["gpu"]
    assert (loaded[0]["round"], loaded[0]["system"], loaded[0]["profile"]) == (1, "main", "short")


def test_swap_and_timeouts_show_in_the_report():
    run = _run("main", "short", 1, 100, 50)
    run["host"] = {"swap_in_mib": 812.0}
    run["metrics"]["errors"] = {"run_timeout": 120}
    run["metrics"]["failed"] = 120
    agg = systems.aggregate([run], ["main"], "main")
    md = systems.render_markdown({"meta": {"reference": "main", "systems": ["main"], "measured_rounds": 1,
                                           "warmup_requests": 16, "dataset": {"version": "v1"}},
                                  "aggregate": agg})
    row = next(line for line in md.splitlines() if line.startswith("| `main`"))
    assert "120, 1 run(s) timed out" in row and row.rstrip(" |").endswith("812")


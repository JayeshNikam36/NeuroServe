"""scripts/ncu_summary.py (Day 63, docs/profiles/README.md): the table it builds from Nsight
Compute's raw CSV export. No GPU: a hand-written export in ncu's layout."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("ncu_summary", ROOT / "scripts" / "ncu_summary.py")
ncu_summary = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ncu_summary)

HEADER = [
    "ID", "Kernel Name", "Block Size", "Grid Size", "gpu__time_duration.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed", "dram__bytes_read.sum", "dram__bytes_write.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed", "lts__t_sector_hit_rate.pct",
    "launch__registers_per_thread", "launch__shared_mem_per_block_static", "launch__shared_mem_per_block_dynamic",
    "sm__maximum_warps_per_active_cycle_pct", "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__occupancy_limit_registers", "launch__occupancy_limit_shared_mem", "launch__occupancy_limit_warps",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_selected_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_long_scoreboard_not_issued_per_issue_active.ratio",
]
UNITS = ["", "", "", "", "usecond", "%", "Mbyte", "Kbyte", "%", "%", "register/thread", "byte", "Kbyte",
         "%", "%", "block", "block", "block", "", "", "", "", ""]
ROW = ["0", "attention_decode_split_kernel(const __half *, int)", "(128, 1, 1)", "(64, 16, 1)", "20",
       "71.5", "4", "500", "12.3", "8.25", "40", "1024", "1", "100", "62.5", "6", "6", "12",
       "6.0", "2.0", "1.0", "1.0", "99"]


def _write(tmp_path, name, rows):
    def line(cells):
        return ",".join(f'"{c}"' for c in cells)
    text = "==PROF== noise before the table\n" + "\n".join(line(r) for r in [HEADER, UNITS, *rows]) + "\n"
    (tmp_path / f"{name}.raw.csv").write_text(text, encoding="utf-8")


def test_a_kernel_row_has_throughput_occupancy_and_stalls(tmp_path):
    _write(tmp_path, "decode-b1-c512", [ROW])
    md = ncu_summary.summarize(tmp_path, ["decode-b1-c512"])
    perf = next(line for line in md.splitlines() if line.startswith("| decode-b1-c512") and "DRAM" not in line)
    assert "`attention_decode_split_kernel`" in perf
    assert "| 20.0 |" in perf and "| 71.5 |" in perf
    assert "| 225.0 |" in perf  # (4 MB + 500 KB) / 20 us = 225 GB/s
    assert "8.2%" in perf or "8.3%" in perf
    occ = [line for line in md.splitlines() if line.startswith("| decode-b1-c512")][1]
    assert "| 40 |" in occ and "2.0 KiB" in occ  # 1,024 B static + 1 KiB dynamic
    assert "100% / 62.5%" in occ
    assert "registers, shared memory (6 blocks/SM)" in occ
    # Of 9 stall cycles, long scoreboard 6; "selected" (issuing) and *_not_issued are not stalls.
    assert occ.rstrip(" |").endswith("long scoreboard 6.0 (67%), barrier 2.0 (22%), wait 1.0 (11%)")


def test_missing_metrics_and_reports_show_as_dashes(tmp_path):
    _write(tmp_path, "prefill-b1-t512", [["1", "k", "(1,1,1)", "(1,1,1)"] + [""] * (len(HEADER) - 4)])
    md = ncu_summary.summarize(tmp_path, ["prefill-b1-t512", "absent"])
    assert "| absent | (no kernels in the report) |" in md
    row = next(line for line in md.splitlines() if line.startswith("| prefill-b1-t512"))
    assert "| - |" in row


def test_kernel_names_lose_namespaces_templates_and_arguments():
    def name(text):
        return ncu_summary.kernel_name({"Kernel Name": (text, "")})

    assert (
        name(
            "void neuroserve::kernels::<unnamed>::attention_prefill_varlen_tiled_kernel"
            "<(int)64, (int)32>(neuroserve::kernels::VarlenAttentionArgs, const int*)"
        )
        == "attention_prefill_varlen_tiled_kernel"
    )
    assert name("void (anonymous namespace)::k<4>(float*)") == "k"
    assert name("decode_split_kernel(const __half *, int)") == "decode_split_kernel"
    assert name("") == "?"


def test_dram_percent_falls_back_across_ncu_versions(tmp_path):
    header = [*HEADER, "dram__cycles_active.avg.pct_of_peak_sustained_elapsed"]
    header[HEADER.index("dram__throughput.avg.pct_of_peak_sustained_elapsed")] = "unrelated"
    row = [*ROW, "88.8"]

    def line(cells):
        return ",".join(f'"{c}"' for c in cells)

    text = "\n".join(line(r) for r in [header, [*UNITS, "%"], row]) + "\n"
    (tmp_path / "c.raw.csv").write_text(text, encoding="utf-8")
    md = ncu_summary.summarize(tmp_path, ["c"])
    assert "| 88.8 |" in next(line for line in md.splitlines() if line.startswith("| c |"))


def test_units_per_block_are_scaled():
    row = {"launch__shared_mem_per_block_dynamic": ("36.86", "Kbyte/block")}
    assert ncu_summary.scaled(row, "launch__shared_mem_per_block_dynamic", ncu_summary._BYTES) == 36860.0

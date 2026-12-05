"""One table across Nsight Compute reports (Day 63, docs/profiles/README.md).

    python3 scripts/ncu_summary.py docs/profiles decode-b1-c512 prefill-b8-t512 ... > summary.md

Reads <dir>/<case>.raw.csv, the output of `ncu --import <case>.ncu-rep --page raw --csv` (one row
per profiled kernel, a header row of metric names and a row of units), and prints Markdown: per
kernel, the time and throughput against the GPU's peaks, cache hit rates, occupancy and what limits
it, and the three largest warp stall reasons. A metric a report lacks shows as "-".
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

_BYTES = {"byte": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "KB": 1e3, "MB": 1e6, "GB": 1e9}
_TIME_US = {"nsecond": 1e-3, "usecond": 1.0, "msecond": 1e3, "second": 1e6}
_STALL = re.compile(r"^smsp__average_warps_issue_stalled_(\w+?)_per_issue_active\.ratio$")
_LIMITS = {
    "launch__occupancy_limit_registers": "registers",
    "launch__occupancy_limit_shared_mem": "shared memory",
    "launch__occupancy_limit_warps": "warps",
    "launch__occupancy_limit_blocks": "blocks",
}


def read_report(path: Path) -> list[dict[str, tuple[str, str]]]:
    """Rows of {metric: (value, unit)}, one per kernel."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith('"ID"')), None)
    if start is None:
        return []
    rows = list(csv.reader(lines[start:]))
    if len(rows) < 2:
        return []
    header, units = rows[0], rows[1]
    out = []
    for row in rows[2:]:
        if len(row) != len(header):
            continue
        out.append({h: (v, units[i] if i < len(units) else "") for i, (h, v) in enumerate(zip(header, row))})
    return out


def number(row: dict[str, tuple[str, str]], metric: str) -> float | None:
    if metric not in row:
        return None
    text = row[metric][0].replace(",", "").strip()
    try:
        return float(text)
    except ValueError:
        return None


def scaled(row: dict[str, tuple[str, str]], metric: str, table: dict[str, float]) -> float | None:
    v = number(row, metric)
    if v is None:
        return None
    unit = row[metric][1].split("/")[0].strip()  # "Kbyte/block" -> "Kbyte"
    return v * table.get(unit, 1.0)


def fmt(v: float | None, digits: int = 1, suffix: str = "") -> str:
    return "-" if v is None else f"{v:.{digits}f}{suffix}"


def kernel_name(row: dict[str, tuple[str, str]]) -> str:
    """The function's own name: "void ns::<unnamed>::k<(int)64>(Args)" -> "k"."""
    name = row.get("Kernel Name", ("?", ""))[0]
    for anonymous in ("<unnamed>::", "(anonymous namespace)::"):
        name = name.replace(anonymous, "")
    name = name.split("(")[0].split("<")[0].strip()
    name = name.rsplit("::", 1)[-1].split(" ")[-1]
    return name or "?"


def first_number(row: dict[str, tuple[str, str]], metrics: tuple[str, ...]) -> float | None:
    """The first of `metrics` the report has (names differ between ncu versions)."""
    for metric in metrics:
        v = number(row, metric)
        if v is not None:
            return v
    return None


_DRAM_PCT = (
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__cycles_active.avg.pct_of_peak_sustained_elapsed",
)


def occupancy_limiter(row: dict[str, tuple[str, str]]) -> str:
    """The resources that allow the fewest blocks per SM (ties are all named)."""
    limits = {label: number(row, m) for m, label in _LIMITS.items()}
    known = {k: v for k, v in limits.items() if v is not None}
    if not known:
        return "-"
    low = min(known.values())
    return ", ".join(k for k, v in known.items() if v == low) + f" ({low:g} blocks/SM)"


def top_stalls(row: dict[str, tuple[str, str]], n: int = 3) -> str:
    stalls = []
    for metric in row:
        m = _STALL.match(metric)
        # "selected" is the warp issuing, not a stall; *_not_issued repeats a stall's count.
        if m and m.group(1) != "selected" and not m.group(1).endswith("_not_issued"):
            v = number(row, metric)
            if v is not None and v > 0:
                stalls.append((v, m.group(1).replace("_", " ")))
    stalls.sort(reverse=True)
    total = sum(v for v, _ in stalls)
    if not stalls or total <= 0:
        return "-"
    return ", ".join(f"{name} {v:.1f} ({v / total:.0%})" for v, name in stalls[:n])


def summarize(directory: Path, cases: list[str]) -> str:
    perf = [
        (
            "| case | kernel | grid x block | time (us) | DRAM (% peak) | DRAM GB/s | memory (% peak) | "
            "SM (% peak) | tensor pipe (% active) | L1 hit | L2 hit |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    occ = [
        (
            "| case | kernel | registers | shared memory / block | occupancy: theoretical / achieved | limited by | "
            "top warp stalls (cycles per issued instruction) |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for case in cases:
        path = directory / f"{case}.raw.csv"
        rows = read_report(path) if path.exists() else []
        if not rows:
            perf.append(f"| {case} | (no kernels in the report) | | | | | | | | | |")
            continue
        for row in rows:
            name = kernel_name(row)
            us = scaled(row, "gpu__time_duration.sum", _TIME_US)
            read = scaled(row, "dram__bytes_read.sum", _BYTES)
            write = scaled(row, "dram__bytes_write.sum", _BYTES)
            gbps = (read + write) / (us * 1e3) if us and read is not None and write is not None else None
            grid = row.get("launch__grid_size", row.get("Grid Size", ("-", "")))[0]
            block = row.get("launch__block_size", row.get("Block Size", ("-", "")))[0]
            perf.append(
                f"| {case} | `{name}` | {grid} x {block} | {fmt(us)} | "
                f"{fmt(first_number(row, _DRAM_PCT))} | {fmt(gbps)} | "
                f"{fmt(number(row, 'gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed'))} | "
                f"{fmt(number(row, 'sm__throughput.avg.pct_of_peak_sustained_elapsed'))} | "
                f"{fmt(number(row, 'sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active'))} | "
                f"{fmt(number(row, 'l1tex__t_sector_hit_rate.pct'), suffix='%')} | "
                f"{fmt(number(row, 'lts__t_sector_hit_rate.pct'), suffix='%')} |"
            )
            # What the kernel asks for: static + dynamic (launch__shared_mem_per_block can read 0).
            static = scaled(row, "launch__shared_mem_per_block_static", _BYTES)
            dynamic = scaled(row, "launch__shared_mem_per_block_dynamic", _BYTES)
            smem = None if static is None and dynamic is None else (static or 0) + (dynamic or 0)
            if not smem:
                smem = scaled(row, "launch__shared_mem_per_block", _BYTES) or smem
            occ.append(
                f"| {case} | `{name}` | {fmt(number(row, 'launch__registers_per_thread'), 0)} | "
                f"{fmt(None if smem is None else smem / 1024, 1, ' KiB')} | "
                f"{fmt(number(row, 'sm__maximum_warps_per_active_cycle_pct'), 0, '%')} / "
                f"{fmt(number(row, 'sm__warps_active.avg.pct_of_peak_sustained_active'), 1, '%')} | "
                f"{occupancy_limiter(row)} | {top_stalls(row)} |"
            )
    return (
        "# Nsight Compute: attention kernels\n\n"
        "Generated by `scripts/ncu_profile.sh` (`ncu --set full`, SM clock locked at base by ncu, caches "
        "flushed before each kernel). Peaks are the GPU's; L1 and L2 hit rates are of sectors.\n\n"
        "## Throughput\n\n" + "\n".join(perf) + "\n\n## Occupancy and stalls\n\n" + "\n".join(occ) + "\n"
    )


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    print(summarize(Path(argv[1]), argv[2:]), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

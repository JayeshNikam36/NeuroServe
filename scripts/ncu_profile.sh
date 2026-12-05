#!/usr/bin/env bash
# Nsight Compute reports of the attention kernels (Day 63, docs/profiles/README.md):
#   bash scripts/dev.sh bash scripts/ncu_profile.sh [cases]
#   bash scripts/dev.sh bash scripts/ncu_profile.sh --summary-only [cases]   (the table again from the
#                                                                         saved reports, no profiling)
# Runs ns_kernel_profile once per case under `ncu --set full` (every section: speed of light,
# memory workload, occupancy, warp state and stall reasons, source counters), and writes to
# docs/profiles/:
#   <case>.ncu-rep   the full report (opens in the Nsight Compute GUI)
#   <case>.txt       its details page as text
#   summary.md       one table across the cases (scripts/ncu_summary.py)
# Needs GPU performance counters allowed for all users (Windows: NVIDIA Control Panel ->
# Developer -> Manage GPU Performance Counters), else ncu stops with ERR_NVGPUCTRPERM. ncu locks the
# SM clock at base for repeatable counters, so durations are longer than in normal runs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

NCU="${NCU:-$(command -v ncu || true)}"
if [[ -z "${NCU}" ]]; then
    echo "ncu (Nsight Compute CLI) not found; set NCU=/path/to/ncu. See docs/profiles/README.md." >&2
    exit 2
fi
BIN="build/dev-cuda/benchmarks/attention/ns_kernel_profile"
if [[ ! -x "${BIN}" ]]; then
    echo "${BIN} not built: bash scripts/build.sh dev-cuda" >&2
    exit 2
fi
SUMMARY_ONLY=0
if [[ "${1:-}" == "--summary-only" ]]; then
    SUMMARY_ONLY=1
    shift
fi
CASES="${1:-decode-b1-c512,decode-b16-c512,decode-b16-c2048,prefill-b1-t512,prefill-b8-t512,prefill-b1-t2048}"
OUT="docs/profiles"
mkdir -p "${OUT}"
echo "== $("${NCU}" --version | tail -1)"

IFS=',' read -ra LIST <<< "${CASES}"
for c in "${LIST[@]}"; do
    echo "== ${c}"
    if [[ "${SUMMARY_ONLY}" == 1 ]]; then
        "${NCU}" --import "${OUT}/${c}.ncu-rep" --page raw --csv > "${OUT}/${c}.raw.csv"
        continue
    fi
    "${NCU}" --set full --import-source no --force-overwrite --export "${OUT}/${c}" \
        "${BIN}" --case "${c}" > "${OUT}/${c}.log" 2>&1 || { cat "${OUT}/${c}.log" >&2; exit 1; }
    grep -E "^(decode|prefill):" "${OUT}/${c}.log" || true
    rm -f "${OUT}/${c}.log"
    "${NCU}" --import "${OUT}/${c}.ncu-rep" --page details > "${OUT}/${c}.txt"
    "${NCU}" --import "${OUT}/${c}.ncu-rep" --page raw --csv > "${OUT}/${c}.raw.csv"
done
python3 scripts/ncu_summary.py "${OUT}" "${LIST[@]}" > "${OUT}/summary.md"
rm -f "${OUT}"/*.raw.csv
cat "${OUT}/summary.md"
echo "wrote ${OUT}/summary.md and ${OUT}/<case>.{ncu-rep,txt}"

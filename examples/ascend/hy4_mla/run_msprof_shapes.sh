#!/usr/bin/env bash
# Sweep Hy4 shapes with `msprof op`, write latency, then print TFLOPS/MFU table.
#
# Usage (from TileLang repo root, env already sourced):
#   export ASCEND_RT_VISIBLE_DEVICES=0
#   export PYTHONPATH=.
#   bash examples/ascend/hy4_mla/run_msprof_shapes.sh
#   bash examples/ascend/hy4_mla/run_msprof_shapes.sh --aic 28 --shapes 0,6,7
#   bash examples/ascend/hy4_mla/run_msprof_shapes.sh --outdir ./msprof_hy4 --warm-up 5

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${ROOT}"

OUTDIR="${OUTDIR:-./msprof_hy4}"
AIC="${AIC:-28}"
WARM_UP="${WARM_UP:-5}"
KERNEL_NAME="${KERNEL_NAME:-main}"
PYTHON="${PYTHON:-python}"
SHAPES_CSV=""

usage() {
  cat <<'EOF'
Usage: run_msprof_shapes.sh [options]

  --outdir DIR       msprof output root (default: ./msprof_hy4)
  --aic N            Cube AIC count for MFU peak (default: 28)
  --warm-up N        msprof --warm-up (default: 5)
  --kernel-name NAME msprof --kernel-name (default: main)
  --shapes LIST      comma-separated shape indices (default: all from --list)
  --python BIN       python executable (default: python)
  -h, --help         show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --outdir) OUTDIR="$2"; shift 2 ;;
    --aic) AIC="$2"; shift 2 ;;
    --warm-up) WARM_UP="$2"; shift 2 ;;
    --kernel-name) KERNEL_NAME="$2"; shift 2 ;;
    --shapes) SHAPES_CSV="$2"; shift 2 ;;
    --python) PYTHON="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown arg: $1" >&2; usage >&2; exit 1 ;;
  esac
done

export PYTHONPATH="${PYTHONPATH:-.}"
mkdir -p "${OUTDIR}"
RESULTS="${OUTDIR}/results.txt"
: > "${RESULTS}"
echo "# shape_idx  latency_us" >> "${RESULTS}"

if [[ -n "${SHAPES_CSV}" ]]; then
  IFS=',' read -r -a SHAPE_IDS <<< "${SHAPES_CSV}"
else
  mapfile -t SHAPE_IDS < <("${PYTHON}" -m examples.ascend.hy4_mla.bench_msprof --list | awk '{print $1}')
fi

extract_latency_us() {
  local out_dir="$1"
  local kernel_name="$2"
  "${PYTHON}" - "${out_dir}" "${kernel_name}" <<'PY'
import csv, glob, os, sys

out_dir, kernel_name = sys.argv[1], sys.argv[2]
patterns = [
    os.path.join(out_dir, "**", "op_summary_*.csv"),
    os.path.join(out_dir, "**", "OpBasicInfo*.csv"),
]
csvs = []
for pattern in patterns:
    csvs.extend(glob.glob(pattern, recursive=True))
csvs = sorted(set(csvs), key=os.path.getmtime, reverse=True)
if not csvs:
    raise SystemExit(f"no op_summary/OpBasicInfo csv under {out_dir}")

def rows_of(path):
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        return list(csv.DictReader(fh))

def duration(row):
    for key in ("Task Duration(us)", "Task Duration(us) ", "Task Duration", "Block Dim*Task Duration(us)"):
        if key in row and row[key] not in (None, ""):
            try:
                return float(row[key])
            except ValueError:
                continue
    return None

best = None
for path in csvs:
    for row in rows_of(path):
        name = (row.get("Op Name") or row.get("Kernel Name") or row.get("op_name") or "").strip()
        dur = duration(row)
        if dur is None or dur <= 0:
            continue
        task = row.get("Task Type") or row.get("task_type") or ""
        compute = ("AI_CORE" in task) or ("AIV" in task) or ("MIX" in task) or (not task)
        if not compute:
            continue
        score = (kernel_name.lower() in name.lower(), dur)
        if best is None or score > best[0]:
            best = (score, dur, name, path)

if best is None:
    raise SystemExit(f"no compute Task Duration in csvs under {out_dir}")
print(f"{best[1]:.6f}")
print(f"# matched op={best[2]!r} csv={best[3]}", file=sys.stderr)
PY
}

for idx in "${SHAPE_IDS[@]}"; do
  idx="$(echo "${idx}" | tr -d '[:space:]')"
  [[ -z "${idx}" ]] && continue
  shape_out="${OUTDIR}/s${idx}"
  rm -rf "${shape_out}"
  mkdir -p "${shape_out}"
  echo "==> shape-idx ${idx}  output=${shape_out}"

  set +e
  msprof op \
    --output="${shape_out}" \
    --warm-up="${WARM_UP}" \
    --kernel-name="${KERNEL_NAME}" \
    --application="${PYTHON} -m examples.ascend.hy4_mla.bench_msprof --shape-idx ${idx}"
  status=$?
  set -e
  if [[ ${status} -ne 0 ]]; then
    echo "msprof failed for shape-idx ${idx} (exit ${status})" >&2
    continue
  fi

  if ! latency_us="$(extract_latency_us "${shape_out}" "${KERNEL_NAME}")"; then
    echo "failed to parse latency for shape-idx ${idx}" >&2
    continue
  fi
  echo "${idx}  ${latency_us}" | tee -a "${RESULTS}"
done

echo
echo "results: ${RESULTS}"
"${PYTHON}" -m examples.ascend.hy4_mla.bench_msprof --fill "${RESULTS}" --aic "${AIC}"

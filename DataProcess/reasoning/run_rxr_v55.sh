#!/usr/bin/env bash
# Generate full RxR with the single-GPU v5.5 teacher and the prepared episode list.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
runs="${RUNS_ROOT:-/data/duyingjie/runs}"
out="${OUTPUT_DIR:-$runs/outputs/reasoning/canonical_v55_rxr_full}"
prep="${PREPARATION:-$runs/outputs/reasoning/full_qwen35_27b/preparation/rxr}"
python="${PIPELINE_PYTHON:-/root/miniforge3/envs/simplevln-server/bin/python}"
model="${MODEL_PATH:-$runs/checkpoints/Qwen3.5-27B}"
port="${PORT:-22995}"
repair_args=()
case "$#:${1:-}" in
  0:) ;;
  1:--failed-progress-prompt)
    repair_args=(--failed-progress-prompt --output-dir "$out/generation/rxr" --workers 3 --retries 3)
    test -f "$out/generation/rxr/manifest.json" || { echo "Missing previous RxR run in $out" >&2; exit 2; }
    ;;
  *) echo "Usage: $0 [--failed-progress-prompt]" >&2; exit 2 ;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU:-4}" PYTHONUNBUFFERED=1
mkdir -p "$out/logs"
exec 9>"$out/.run.lock"
flock -n 9 || exit 1
"$python" -m vllm.entrypoints.openai.api_server --model "$model" --served-model-name qwen35-27b \
  --tensor-parallel-size 1 --gpu-memory-utilization 0.91 --max-model-len 32768 \
  --max-num-seqs 3 --max-num-batched-tokens 4096 --limit-mm-per-prompt '{"image":16,"video":0}' \
  --mm-processor-kwargs '{"max_pixels":262144}' --skip-mm-profiling --enforce-eager \
  --no-enable-prefix-caching --host 127.0.0.1 --port "$port" >>"$out/logs/teacher.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" || true' EXIT
for ((i=0; i<450; i++)); do
  kill -0 "$server"
  if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then break; fi
  sleep 2
done
curl -fsS "http://127.0.0.1:$port/health" >/dev/null
if ((${#repair_args[@]})); then
  "$python" "$here/annotate.py" "${repair_args[@]}" >>"$out/logs/repair_rxr.log" 2>&1
  exit
fi
"$python" "$here/generate.py" --canonical-v5 --dataset rxr --annotations "$prep/annotations.ready.json" \
  --image-root "${IMAGE_ROOT:-/data/vln/images/rxr}" --events-json "$prep/events.json" \
  --output-dir "$out/generation/rxr" --model "$model" --backend vllm --base-url "http://127.0.0.1:$port/v1" \
  --workers 3 --history-frames 8 --max-new-tokens 512 --max-context 32768 --retries 3 \
  --retry-failed --exclude-nodes "$here/excluded_nodes.json" >>"$out/logs/generate_rxr.log" 2>&1

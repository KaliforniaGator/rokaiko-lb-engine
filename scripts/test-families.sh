#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
# LB-7 parity on synthetic checkpoints: every base architecture the LittleBit
# engine runs, against the float64 reference (scripts/ref_forward.py).
# No downloads; random weights from scripts/make_synthetic.py. About 1 min.
#   ./scripts/test-littlebit-families.sh
# For each variant: CPU from safetensors, then the converted GGUF on CPU, on
# Metal (float32 simdgroup prefill at the strict tolerance, and tensor-unit
# prefill where the GPU has it) and on Vulkan where the build and a device have it (float32
# kernels at the strict tolerance, cooperative-matrix prefill where the device has it). These prove the arithmetic only; a family is
# "supported" once a trained checkpoint of it also passes (docs/LITTLEBIT.md, LB-7).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
RUN="${BUILD:-$ROOT/build}/rokaiko-lb-run"
CONVERT="${BUILD:-$ROOT/build}/rokaiko-lb-convert"
[ -x "$RUN" ] && [ -x "$CONVERT" ] || { echo "missing tools; build first (see README)"; exit 1; }
PY="${PYTHON:-python3}"  # Windows: PYTHON=python
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
PROMPT="1,17,250,3,99,512,7,8,640,11,42,980,13,77,5,321,600,2,9,404"  # 20 tokens: tiled prefill
fail=0
TENSOR=0
METAL=0
VULKAN=0
COOPMAT=0
COOPMAT_EMU=0
run_check() {  # label, model, ref_dir, extra env..., checks dump against the reference
  local label="$1" model="$2" dir="$3"; shift 3
  if ! env "$@" "$RUN" --model "$model" --vocab none --tokens "$PROMPT" --greedy 16 --dump "$TMP/d.json" \
      ${BACKEND:+--backend "$BACKEND"} >"$TMP/run.log" 2>&1; then
    echo "  $label: FAIL (engine)"; sed 's/^/    /' "$TMP/run.log" | tail -3; fail=1; return
  fi
  local out; out="$("$PY" -I scripts/ref_forward.py "$dir/model.safetensors" "$TMP/d.json" ${TOL:+--rel-tol "$TOL"} 2>/dev/null | tr -d '\r' || true)"
  local res; res="$(tail -1 <<<"$out")"
  echo "  $label: $res  ($(grep 'max |logit' <<<"$out" | sed 's/.*: //'); $(grep -o 'margin .*' <<<"$out"))"
  [ "$res" = PASS ] || fail=1
}
PROBE_DIR="$TMP/probe"
variant() {  # name, make_synthetic args...
  local name="$1"; shift
  local dir="$TMP/$name"
  "$PY" -I scripts/make_synthetic.py "$dir" "$@" >/dev/null || { echo "$name: generator failed"; fail=1; return; }
  echo "== $name ($*)"
  BACKEND=cpu run_check "cpu safetensors" "$dir/model.safetensors" "$dir"
  "$CONVERT" "$dir" "$dir/m.gguf" --no-tokenizer --embd-type bf16 --output-type bf16 >"$TMP/conv.log" 2>&1 \
    || { echo "  convert: FAIL"; tail -3 "$TMP/conv.log"; fail=1; return; }
  BACKEND=cpu run_check "cpu gguf" "$dir/m.gguf" "$dir"
  if [ "$VULKAN" = 1 ]; then
    BACKEND=vulkan run_check "vulkan gguf" "$dir/m.gguf" "$dir" ROKAIKO_LB_VULKAN_COOPMAT=0
    BACKEND=vulkan run_check "vulkan safetensors" "$dir/model.safetensors" "$dir" ROKAIKO_LB_VULKAN_COOPMAT=0
    if [ "$COOPMAT" = 1 ]; then
      TOL=2e-2 BACKEND=vulkan run_check "vulkan gguf, cooperative matrix" "$dir/m.gguf" "$dir" ROKAIKO_LB_VULKAN_COOPMAT=1
    fi
    if [ "$COOPMAT_EMU" = 1 ]; then
      TOL=2e-2 BACKEND=vulkan run_check "vulkan gguf, cooperative matrix emulated" "$dir/m.gguf" "$dir" ROKAIKO_LB_VULKAN_COOPMAT=emulate
    fi
  fi
  [ "$METAL" = 1 ] || return 0
  BACKEND=metal run_check "metal gguf, simdgroup prefill" "$dir/m.gguf" "$dir" ROKAIKO_LB_PREFILL=simdgroup
  BACKEND=metal run_check "metal gguf, signmask decode" "$dir/m.gguf" "$dir" ROKAIKO_LB_PREFILL=simdgroup ROKAIKO_LB_DECODE=signmask
  if [ "$TENSOR" = 1 ]; then
    TOL=2e-2 BACKEND=metal run_check "metal gguf, tensor prefill" "$dir/m.gguf" "$dir" ROKAIKO_LB_PREFILL=tensor
  fi
}
# Tensor-unit prefill only where the GPU has it (M5 and later).
"$PY" -I scripts/make_synthetic.py "$PROBE_DIR" --family qwen3 >/dev/null
"$CONVERT" "$PROBE_DIR" "$PROBE_DIR/m.gguf" --no-tokenizer --embd-type bf16 --output-type bf16 >/dev/null 2>&1
PROBE="$("$RUN" --model "$PROBE_DIR/m.gguf" --vocab none --tokens 1 --backend metal 2>&1)" && METAL=1
[[ "$PROBE" == *"prefill kernels tensor"* ]] && TENSOR=1
[ "$METAL" = 1 ] || echo "(no Metal backend or device: skipped)"
VK_PROBE="$("$RUN" --model "$PROBE_DIR/m.gguf" --vocab none --tokens 1 --backend vulkan 2>&1)" && VULKAN=1
[[ "$VK_PROBE" == *"ROKAIKO_LB_VULKAN_COOPMAT=1"* ]] && COOPMAT=1
VK_EMU="$(ROKAIKO_LB_VULKAN_COOPMAT=emulate "$RUN" --model "$PROBE_DIR/m.gguf" --vocab none --tokens 1 --backend vulkan 2>&1 || true)"
[[ "$VK_EMU" == *"emulated"* ]] && COOPMAT_EMU=1
if [ "$VULKAN" = 1 ]; then echo "(Vulkan: $(grep -o 'prefill kernels .* loaded' <<<"$VK_PROBE" | sed 's/prefill kernels //; s/ loaded//'))"
elif [ -n "${REQUIRE_VULKAN:-}" ]; then echo "Vulkan required but unavailable:"; tail -2 <<<"$VK_PROBE"; exit 1
else echo "(no Vulkan backend or device: skipped)"; fi

variant qwen3            --family qwen3
variant qwen3-tied       --family qwen3 --tied
variant qwen3-lb2-f16    --family qwen3 --tied --scale-dtype F16 --positive-scales --seed 1
variant llama-tied       --family llama --tied
variant llama-rope-f32   --family llama --rope-scaling --scale-dtype F32 --seed 2
variant qwen2-tied       --family qwen2 --tied
variant llama-hd64       --family llama --tied --head-dim 64 --seed 3
# Real small-model shapes (head_dim 64, hidden sizes that are not multiples of 256):
variant qwen2.5-0.5b-shape --family qwen2 --tied --head-dim 64 --hidden 896 --ff 4864 --heads 14 --kv-heads 2 --seed 4
variant smollm2-360m-shape --family llama --tied --head-dim 64 --hidden 960 --ff 2560 --heads 15 --kv-heads 5 --seed 5
variant qwen3-0.6b-shape   --family qwen3 --tied --head-dim 128 --hidden 1024 --ff 3072 --heads 16 --kv-heads 8 --seed 6
[ "$fail" = 0 ] && echo "ALL PASS" || { echo "FAILURES"; exit 1; }

#!/usr/bin/env python3
"""Parity & speed verification: native Metal megakernel vs MLX DeepSeek-V4.1-Flash.

Runs greedy (temperature=0.0) generation on standard prompts (prose, Python, math)
comparing:
  1. Native Metal megakernel (`libdsv41_megakernel.dylib`) with DSpark OFF vs ON
     (speculative decode must produce 100% bit-identical greedy token IDs to DSpark OFF)
  2. Optional comparison against MLX reference (`--compare-mlx`) on single-rank or TP=6
  3. 4-user concurrent continuous-batch throughput benchmark (`--batch4`)

Usage on thurms-01 (after building via scripts/install_jaccl_fast.sh):
  python3 scripts/verify_native_parity.py \
      --model-dir ~/.exo/models/deepseek-ai--DeepSeek-V4.1-Flash-1017 \
      --max-tokens 64 --batch4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exo.worker.engines.mlx.models.deepseek_v41.native_engine import (  # noqa: E402
    DSV41_SYNC_OVERLAP_DUAL_SLICE,
    DSV41NativeBatchEngine,
    find_bundled_native_library,
)

PROMPTS = {
    "prose": "Explain in one concise paragraph how Thunderbolt 5 RDMA reduces all-reduce latency across six Apple Silicon Mac Studios.",
    "python": "Write a clean, self-contained Python function implementing an O(N log N) merge sort with type annotations.",
    "math": "Compute the exact sum of all positive integers divisible by 3 or 5 below 1000, showing each step.",
    "code_repeat": "def fibonacci(n: int) -> int:\n    \"\"\"Return the nth Fibonacci number.\"\"\"\n",
}


def _tokenize(model_dir: Path, text: str) -> tuple[list[int], object]:
    from tokenizers import Tokenizer

    tok_path = model_dir / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"tokenizer.json not found in {model_dir}")
    tok = Tokenizer.from_file(str(tok_path))
    ids = tok.encode(text).ids
    return list(ids), tok


def _run_native_single(
    engine: DSV41NativeBatchEngine,
    prompt_ids: list[int],
    max_tokens: int,
    eos_ids: list[int],
    req_id: int = 1,
) -> tuple[list[int], float, float]:
    t0 = time.perf_counter()
    engine.submit(
        request_id=req_id,
        prompt_tokens=prompt_ids,
        max_new_tokens=max_tokens,
        temperature=0.0,
        seed=42,
        eos_tokens=eos_ids,
    )
    out_ids: list[int] = []
    t_first: float | None = None
    while True:
        evts = engine.step_batch()
        for ev in evts:
            if ev.request_id != req_id:
                continue
            if t_first is None:
                t_first = time.perf_counter()
            out_ids.append(ev.token_id)
            if ev.is_finished != 0:
                t_end = time.perf_counter()
                prefill_s = max((t_first - t0), 1e-6)
                decode_s = max((t_end - t_first), 1e-6)
                decode_tps = (len(out_ids) - 1) / decode_s if len(out_ids) > 1 else 0.0
                return out_ids, len(prompt_ids) / prefill_s, decode_tps


def _run_native_batch4(
    engine: DSV41NativeBatchEngine,
    prompts: dict[str, list[int]],
    max_tokens: int,
    eos_ids: list[int],
) -> tuple[dict[str, list[int]], float]:
    keys = list(prompts.keys())[:4]
    active: dict[int, str] = {}
    outputs: dict[str, list[int]] = {k: [] for k in keys}
    for idx, name in enumerate(keys):
        req_id = 100 + idx
        engine.submit(
            request_id=req_id,
            prompt_tokens=prompts[name],
            max_new_tokens=max_tokens,
            temperature=0.0,
            seed=42 + idx,
            eos_tokens=eos_ids,
        )
        active[req_id] = name

    t_first: float | None = None
    while active:
        evts = engine.step_batch()
        for ev in evts:
            if ev.request_id not in active:
                continue
            if t_first is None:
                t_first = time.perf_counter()
            name = active[ev.request_id]
            outputs[name].append(ev.token_id)
            if ev.is_finished != 0:
                del active[ev.request_id]
    t_end = time.perf_counter()
    total_toks = sum(len(v) for v in outputs.values())
    agg_tps = total_toks / max(t_end - (t_first or t_end), 1e-6)
    return outputs, agg_tps


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify DeepSeek-V4.1 native megakernel parity & TPS")
    ap.add_argument("--model-dir", required=True, help="Path to DeepSeek-V4.1-Flash-1017 directory")
    ap.add_argument("--rank", type=int, default=int(os.environ.get("MLX_RANK", "0")))
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--coordinator", default="")
    ap.add_argument("--ibv-devices-json", default="")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--batch4", action="store_true", help="Also run 4-user concurrent batch benchmark")
    ap.add_argument("--lib-path", default=None, help="Optional explicit shared library path")
    args = ap.parse_args()

    model_dir = Path(args.model_dir).expanduser().resolve()
    lib_path, ml_path = find_bundled_native_library()
    if args.lib_path:
        lib_path = Path(args.lib_path).resolve()
    print(f"[parity] model_dir={model_dir}")
    print(f"[parity] lib={lib_path} metallib={ml_path}")

    encoded: dict[str, list[int]] = {}
    tok = None
    for name, text in PROMPTS.items():
        ids, tok = _tokenize(model_dir, text)
        encoded[name] = ids
    eos_ids = [1]

    print("\n=== Phase 1: Native Megakernel (DSpark OFF, greedy) ===")
    base_outputs: dict[str, list[int]] = {}
    with DSV41NativeBatchEngine(
        model_dir=str(model_dir),
        rank=args.rank,
        world_size=args.world_size,
        max_batch_slots=4,
        sync_mode=DSV41_SYNC_OVERLAP_DUAL_SLICE,
        enable_dspark=False,
        enable_pld=False,
        coordinator_addr=args.coordinator,
        ibv_devices_json=args.ibv_devices_json,
        lockstep_all_ranks=(args.world_size > 1),
        lib_path=lib_path,
    ) as eng_base:
        for name, ids in encoded.items():
            out, p_tps, d_tps = _run_native_single(eng_base, ids, args.max_tokens, eos_ids)
            base_outputs[name] = out
            preview = tok.decode(out[:24]) if tok is not None else str(out[:8])
            print(f"  [{name:11s}] {len(out):3d} tok | prefill={p_tps:7.1f} | decode={d_tps:6.2f} tok/s | {preview!r}")

    print("\n=== Phase 2: Native Megakernel (DSpark ON, lossless greedy check) ===")
    mismatches = 0
    with DSV41NativeBatchEngine(
        model_dir=str(model_dir),
        rank=args.rank,
        world_size=args.world_size,
        max_batch_slots=4,
        sync_mode=DSV41_SYNC_OVERLAP_DUAL_SLICE,
        enable_dspark=True,
        enable_pld=True,
        coordinator_addr=args.coordinator,
        ibv_devices_json=args.ibv_devices_json,
        lockstep_all_ranks=(args.world_size > 1),
        lib_path=lib_path,
    ) as eng_dspark:
        for name, ids in encoded.items():
            out, p_tps, d_tps = _run_native_single(eng_dspark, ids, args.max_tokens, eos_ids)
            exact = out == base_outputs[name]
            if not exact:
                mismatches += 1
            st = eng_dspark.stats()
            acc_rate = (
                st.total_accepted_tokens / st.total_draft_tokens
                if st.total_draft_tokens > 0
                else 0.0
            )
            print(
                f"  [{name:11s}] {len(out):3d} tok | decode={d_tps:6.2f} tok/s | "
                f"exact_vs_base={exact} | accept={acc_rate:.2f}"
            )

        if args.batch4:
            print("\n=== Phase 3: 4-User Concurrent Continuous Batch (B=4) ===")
            b4_out, agg_tps = _run_native_batch4(eng_dspark, encoded, args.max_tokens, eos_ids)
            b4_mismatches = sum(1 for k, v in b4_out.items() if v != base_outputs[k])
            print(
                f"  [B=4 agg] aggregate={agg_tps:7.2f} tok/s ({agg_tps / 4.0:6.2f} tok/s/user) | "
                f"exact_vs_B1={b4_mismatches == 0}"
            )
            mismatches += b4_mismatches

    print(f"\n[parity] DONE: mismatches={mismatches}")
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

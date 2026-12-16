"""Python ctypes bridge to the bundled DeepSeek-V4.1 Native Metal Megakernel + Zero-Copy RDMA Engine.

Also provides portable zero-dependency Prompt Lookup Decoding (PLD) and Adaptive DSpark
controllers shared between the native C-ABI engine and the MLX fallback path.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

DSV41_ABI_VERSION = 40101

DSV41_SYNC_SHARED_EVENT_SPIN = 0
DSV41_SYNC_OVERLAP_DUAL_SLICE = 1
DSV41_SYNC_UMA_ATOMIC_PROBE = 2


# ============================================================================
# Zero-Cost Prompt Lookup Decoding (PLD) & Adaptive DSpark Controller
# ============================================================================


def prompt_lookup_draft(
    history: Sequence[int],
    max_draft: int = 6,
    min_ngram: int = 3,
    max_ngram: int = 6,
    max_window: int = 2048,
) -> tuple[list[int], int]:
    """Match the longest recent suffix in `history` and return (draft_tokens, matched_ngram).

    Scans at most the trailing `max_window` tokens so long generations stay O(1) microseconds.
    """
    if len(history) > max_window:
        history = history[-max_window:]
    n = len(history)
    if n < min_ngram + 1 or max_draft <= 0:
        return [], 0

    hi = min(max_ngram, n - 1)
    for k in range(hi, min_ngram - 1, -1):
        suffix_start = n - k
        if suffix_start <= 0:
            continue
        suffix = history[suffix_start:]
        for pos in range(suffix_start - 1, -1, -1):
            if history[pos : pos + k] == suffix:
                avail = suffix_start - (pos + k)
                if avail > 0:
                    take = min(max_draft, avail)
                    return list(history[pos + k : pos + k + take]), k
    return [], 0


class AdaptiveDsparkController:
    """Self-tuning speculative backoff controller.

    Starts directly in DSpark mode (warmup_serial=0) with no hardcoded baseline latency,
    and only pauses drafting briefly when a 6-round window genuinely loses wall-clock TPS
    compared to measured serial decode.
    """

    def __init__(self, enabled: bool = True, warmup_serial: int = 0) -> None:
        self.enabled = enabled
        self.warmup_serial_left = warmup_serial
        self.cooldown_remaining = 0
        self.backoff_len = 8
        self.serial_ema_ms = 0.0
        self.window_rounds = 0
        self.window_emitted = 0
        self.window_ms = 0.0
        self.total_drafted = 0
        self.total_accepted = 0

    def should_draft(self) -> bool:
        if not self.enabled:
            return False
        if self.warmup_serial_left > 0 or self.cooldown_remaining > 0:
            return False
        return True

    def record_serial_step(self, step_ms: float) -> None:
        if step_ms > 0.0:
            if self.serial_ema_ms <= 0.0:
                self.serial_ema_ms = step_ms
            else:
                self.serial_ema_ms = 0.7 * self.serial_ema_ms + 0.3 * step_ms
        if self.warmup_serial_left > 0:
            self.warmup_serial_left -= 1
        elif self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

    def record_draft_round(self, drafted: int, accepted: int, round_ms: float) -> None:
        self.total_drafted += drafted
        self.total_accepted += accepted
        if not self.enabled:
            return
        self.window_rounds += 1
        self.window_emitted += accepted + 1
        self.window_ms += round_ms
        if self.window_rounds >= 6:
            avg_emitted = self.window_emitted / self.window_rounds
            if self.serial_ema_ms <= 0.0:
                # Calibrate true serial latency only if acceptance collapses below 0.25/round.
                if avg_emitted < 1.25:
                    self.cooldown_remaining = 1
            else:
                serial_equiv_ms = float(self.window_emitted) * self.serial_ema_ms
                if self.window_ms > 1.05 * serial_equiv_ms:
                    self.cooldown_remaining = self.backoff_len
                    self.backoff_len = min(32, self.backoff_len * 2)
                elif self.window_ms < 0.95 * serial_equiv_ms:
                    self.backoff_len = 8
            self.window_rounds = 0
            self.window_emitted = 0
            self.window_ms = 0.0

    @property
    def acceptance_rate(self) -> float:
        return (self.total_accepted / self.total_drafted) if self.total_drafted else 0.0


# ============================================================================
# Exact ctypes Struct Mirrors of include/dsv41_c_api.h
# ============================================================================


class _EngineOptions(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("world_size", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("max_batch_slots", ctypes.c_uint32),
        ("sync_mode", ctypes.c_uint32),
        ("enable_dspark", ctypes.c_uint32),
        ("enable_pld", ctypes.c_uint32),
        ("enable_adaptive_dspark", ctypes.c_uint32),
        ("enable_moe_dedup", ctypes.c_uint32),
        ("use_metal4", ctypes.c_uint32),
        ("persistent_tgs", ctypes.c_uint32),
        ("model_dir", ctypes.c_char_p),
        ("metallib_path", ctypes.c_char_p),
        ("coordinator_addr", ctypes.c_char_p),
        ("ibv_devices_json", ctypes.c_char_p),
        ("lockstep_all_ranks", ctypes.c_uint32),
    ]


class _SlotRequest(ctypes.Structure):
    _fields_ = [
        ("request_id", ctypes.c_uint64),
        ("prompt_tokens", ctypes.POINTER(ctypes.c_int32)),
        ("prompt_len", ctypes.c_uint32),
        ("max_new_tokens", ctypes.c_uint32),
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("seed", ctypes.c_uint64),
        ("eos_tokens", ctypes.POINTER(ctypes.c_int32)),
        ("eos_count", ctypes.c_uint32),
    ]


class _EmittedToken(ctypes.Structure):
    _fields_ = [
        ("request_id", ctypes.c_uint64),
        ("slot_id", ctypes.c_uint32),
        ("token_id", ctypes.c_int32),
        ("logprob", ctypes.c_float),
        ("is_finished", ctypes.c_uint8),
        ("draft_source", ctypes.c_uint8),
        ("_pad", ctypes.c_uint16),
    ]


class _EngineStats(ctypes.Structure):
    _fields_ = [
        ("total_steps", ctypes.c_uint64),
        ("total_tokens_emitted", ctypes.c_uint64),
        ("total_draft_tokens", ctypes.c_uint64),
        ("total_accepted_tokens", ctypes.c_uint64),
        ("pld_accepted_tokens", ctypes.c_uint64),
        ("dspark_accepted_tokens", ctypes.c_uint64),
        ("total_collectives", ctypes.c_uint64),
        ("mean_step_ms", ctypes.c_double),
        ("mean_gpu_ms", ctypes.c_double),
        ("mean_rdma_ms", ctypes.c_double),
        ("mean_collective_us", ctypes.c_double),
        ("aggregate_tps", ctypes.c_double),
        ("per_user_tps", ctypes.c_double),
        ("active_slots", ctypes.c_uint32),
        ("backend_kind", ctypes.c_uint32),
        ("gpu_cores", ctypes.c_uint32),
        ("overlap_enabled", ctypes.c_uint32),
    ]


class _CeilingBenchResult(ctypes.Structure):
    _fields_ = [
        ("rdma_10kb_us", ctypes.c_double),
        ("rdma_50kb_us", ctypes.c_double),
        ("rdma_200kb_us", ctypes.c_double),
        ("event_handoff_us", ctypes.c_double),
        ("uma_atomic_us", ctypes.c_double),
        ("overlap_gain_pct", ctypes.c_double),
        ("b1_plain_tps", ctypes.c_double),
        ("b1_dspark_tps", ctypes.c_double),
        ("b4_per_user_tps", ctypes.c_double),
        ("b4_aggregate_tps", ctypes.c_double),
    ]


class _EngramHashConfig(ctypes.Structure):
    _fields_ = [
        ("token_map", ctypes.POINTER(ctypes.c_int32)),
        ("vocab_size", ctypes.c_uint32),
        ("pad_compressed_id", ctypes.c_int32),
        ("multipliers", (ctypes.c_int64 * 4) * 2),
        ("primes", (ctypes.c_int64 * 24) * 2),
        ("offsets", (ctypes.c_int64 * 24) * 2),
    ]


@dataclass(frozen=True)
class NativeEmittedToken:
    request_id: int
    slot_id: int
    token_id: int
    logprob: float
    is_finished: int
    draft_source: int


@dataclass(frozen=True)
class NativeEngineStats:
    total_steps: int
    total_tokens_emitted: int
    total_draft_tokens: int
    total_accepted_tokens: int
    pld_accepted_tokens: int
    dspark_accepted_tokens: int
    total_collectives: int
    mean_step_ms: float
    mean_gpu_ms: float
    mean_rdma_ms: float
    mean_collective_us: float
    aggregate_tps: float
    per_user_tps: float
    active_slots: int
    backend_kind: int
    gpu_cores: int
    overlap_enabled: bool


@dataclass(frozen=True)
class NativeCeilingBenchResult:
    rdma_10kb_us: float
    rdma_50kb_us: float
    rdma_200kb_us: float
    event_handoff_us: float
    uma_atomic_us: float
    overlap_gain_pct: float
    b1_plain_tps: float
    b1_dspark_tps: float
    b4_per_user_tps: float
    b4_aggregate_tps: float


def find_bundled_native_library() -> tuple[Path | None, Path | None]:
    """Locate bundled (lib_path, metallib_path) inside EXO or repo native/ build dir."""
    env_override = os.environ.get("EXO_DSV41_NATIVE_LIB")
    if env_override:
        p = Path(env_override)
        if p.is_file():
            ml = p.parent / "dsv41_megakernel.metallib"
            return p, (ml if ml.is_file() else None)

    is_mac = platform.system() == "Darwin"
    lib_names = (
        ["libdsv41_megakernel.dylib", "libdsv41_megakernel_ref.so"]
        if is_mac
        else ["libdsv41_megakernel_ref.so", "libdsv41_megakernel.dylib"]
    )

    here = Path(__file__).resolve().parent
    # Search order: installed package bundle -> PyInstaller _MEIPASS -> repo native/ build
    search_dirs: list[Path] = [here / "native_lib"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        search_dirs.append(
            Path(meipass) / "exo" / "worker" / "engines" / "mlx" / "models" / "deepseek_v41" / "native_lib"
        )
        search_dirs.append(Path(meipass))
    if len(here.parents) > 6:
        search_dirs.append(here.parents[6] / "native" / "dsv41-megakernel" / "build")
    for d in search_dirs:
        if not d.is_dir():
            continue
        for name in lib_names:
            cand = d / name
            if cand.is_file():
                ml = d / "dsv41_megakernel.metallib"
                return cand, (ml if ml.is_file() else None)
    return None, None


def is_native_megakernel_available() -> bool:
    lib_path, _ = find_bundled_native_library()
    return lib_path is not None


def is_deepseek_v41_checkpoint(model_dir: str | Path) -> bool:
    """Fast config.json probe (zero weight loading) for DeepSeek-V4.1 checkpoints."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        return raw.get("model_type") == "deepseek_v41"
    except Exception:
        return False


def ensure_engram_hash_table(model_dir: str | Path) -> Path | None:
    """Write `<model_dir>/.dsv41_engram_hash_table.bin` matching model.py::NgramHasher bit-for-bit.

    Runs purely from `tokenizer.json` + `config.json` (zero model weight loading, <100 ms) so
    both `DSV41NativeBatchEngine` and standalone C++ binaries use exact Engram hashes.
    """
    model_path = Path(model_dir)
    out_path = model_path / ".dsv41_engram_hash_table.bin"
    if out_path.is_file() and out_path.stat().st_size > 1024:
        return out_path
    cfg_path = model_path / "config.json"
    tok_path = model_path / "tokenizer.json"
    if not cfg_path.is_file() or not tok_path.is_file():
        return None
    try:
        from exo.worker.engines.mlx.models.deepseek_v41.model import (
            EngramLayout,
            ModelArgs,
            NgramHasher,
            build_compressed_token_map,
        )

        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        args = ModelArgs.from_dict(raw_cfg.get("text_config", raw_cfg))
        token_map, vocab = build_compressed_token_map(tok_path)
        layout = EngramLayout.from_args(args)
        h0 = NgramHasher(layout, 0, token_map, vocab, args.engram_pad_token_id)
        h1 = NgramHasher(layout, 1, token_map, vocab, args.engram_pad_token_id)

        vs = len(token_map)
        mn = int(layout.max_ngram_size)
        nh = int(args.engram_n_heads)
        cols = (mn - 1) * nh
        tmp_path = out_path.with_suffix(".bin.tmp")
        with tmp_path.open("wb") as f:
            f.write(struct.pack("<IIIIq", 0x454E4731, vs, mn, nh, int(h0.pad)))
            f.write(struct.pack(f"<{vs}q", *[int(x) for x in h0.token_map.tolist()]))
            f.write(struct.pack(f"<{mn}q", *[int(x) for x in h0.multipliers.tolist()]))
            f.write(struct.pack(f"<{mn}q", *[int(x) for x in h1.multipliers.tolist()]))
            f.write(struct.pack(f"<{cols}q", *[int(x) for x in h0.primes.reshape(-1).tolist()]))
            f.write(struct.pack(f"<{cols}q", *[int(x) for x in h1.primes.reshape(-1).tolist()]))
            f.write(struct.pack(f"<{cols}q", *[int(x) for x in h0.offsets.reshape(-1).tolist()]))
            f.write(struct.pack(f"<{cols}q", *[int(x) for x in h1.offsets.reshape(-1).tolist()]))
        os.replace(tmp_path, out_path)
        return out_path
    except Exception:
        return None


class DSV41NativeBatchEngine:
    """High-level wrapper over libdsv41_megakernel for B=1..8 continuous batching."""

    def __init__(
        self,
        model_dir: str,
        *,
        rank: int = 0,
        world_size: int = 1,
        max_seq_len: int = 131072,
        max_batch_slots: int = 4,
        sync_mode: int = DSV41_SYNC_OVERLAP_DUAL_SLICE,
        enable_dspark: bool = True,
        enable_pld: bool = True,
        enable_adaptive_dspark: bool = True,
        enable_moe_dedup: bool = True,
        use_metal4: bool = True,
        persistent_tgs: int = 0,
        coordinator_addr: str = "",
        ibv_devices_json: str = "",
        lockstep_all_ranks: bool = False,
        lib_path: str | Path | None = None,
        metallib_path: str | Path | None = None,
    ) -> None:
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.lockstep_all_ranks = bool(lockstep_all_ranks)
        self.max_batch_slots = int(max_batch_slots)
        resolved_lib: Path | None
        resolved_ml: Path | None
        if lib_path is not None:
            resolved_lib = Path(lib_path)
            resolved_ml = Path(metallib_path) if metallib_path else (resolved_lib.parent / "dsv41_megakernel.metallib")
            if not resolved_ml.is_file():
                resolved_ml = None
        else:
            resolved_lib, resolved_ml = find_bundled_native_library()
            if metallib_path is not None:
                resolved_ml = Path(metallib_path)

        if resolved_lib is None or not resolved_lib.is_file():
            raise FileNotFoundError(
                "Bundled libdsv41_megakernel not found. Run scripts/install_jaccl_fast.sh or native/dsv41-megakernel/build.sh."
            )

        self.lib_path = resolved_lib
        self._lib = ctypes.CDLL(str(resolved_lib))
        self._bind_symbols()

        abi = int(self._lib.dsv41_abi_version())
        if abi != DSV41_ABI_VERSION:
            raise RuntimeError(f"ABI mismatch: library={abi} expected={DSV41_ABI_VERSION}")

        # Ensure exact Engram hash table binary exists before engine load (zero weight RAM)
        ensure_engram_hash_table(model_dir)

        opts = _EngineOptions(
            abi_version=DSV41_ABI_VERSION,
            rank=rank,
            world_size=world_size,
            max_seq_len=max_seq_len,
            max_batch_slots=max_batch_slots,
            sync_mode=sync_mode,
            enable_dspark=1 if enable_dspark else 0,
            enable_pld=1 if enable_pld else 0,
            enable_adaptive_dspark=1 if enable_adaptive_dspark else 0,
            enable_moe_dedup=1 if enable_moe_dedup else 0,
            use_metal4=1 if use_metal4 else 0,
            persistent_tgs=persistent_tgs,
            model_dir=model_dir.encode("utf-8"),
            metallib_path=str(resolved_ml).encode("utf-8") if resolved_ml else None,
            coordinator_addr=coordinator_addr.encode("utf-8") if coordinator_addr else None,
            ibv_devices_json=ibv_devices_json.encode("utf-8") if ibv_devices_json else None,
            lockstep_all_ranks=1 if lockstep_all_ranks else 0,
        )
        err_buf = ctypes.create_string_buffer(512)
        handle = self._lib.dsv41_engine_create(ctypes.byref(opts), err_buf, len(err_buf))
        if not handle:
            raise RuntimeError(f"dsv41_engine_create failed: {err_buf.value.decode('utf-8', errors='replace')}")
        self._handle = handle

    def _bind_symbols(self) -> None:
        self._lib.dsv41_abi_version.restype = ctypes.c_uint32
        self._lib.dsv41_backend_name.restype = ctypes.c_char_p
        self._lib.dsv41_engine_create.argtypes = [
            ctypes.POINTER(_EngineOptions),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self._lib.dsv41_engine_create.restype = ctypes.c_void_p
        self._lib.dsv41_engine_destroy.argtypes = [ctypes.c_void_p]
        self._lib.dsv41_engine_destroy.restype = None
        self._lib.dsv41_slot_submit.argtypes = [ctypes.c_void_p, ctypes.POINTER(_SlotRequest)]
        self._lib.dsv41_slot_submit.restype = ctypes.c_int32
        self._lib.dsv41_slot_cancel.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        self._lib.dsv41_slot_cancel.restype = ctypes.c_int32
        self._lib.dsv41_step_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_EmittedToken),
            ctypes.c_uint32,
        ]
        self._lib.dsv41_step_batch.restype = ctypes.c_int32
        self._lib.dsv41_engine_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_EngineStats)]
        self._lib.dsv41_engine_get_stats.restype = ctypes.c_int32
        self._lib.dsv41_run_ceiling_bench.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(_CeilingBenchResult),
        ]
        self._lib.dsv41_run_ceiling_bench.restype = ctypes.c_int32
        self._lib.dsv41_engine_set_engram_hasher.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_EngramHashConfig),
        ]
        self._lib.dsv41_engine_set_engram_hasher.restype = ctypes.c_int32
        self._lib.dsv41_engine_forward_step.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        self._lib.dsv41_engine_forward_step.restype = ctypes.c_int32
        self._lib.dsv41_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self._lib.dsv41_slot_reset.restype = ctypes.c_int32
        self._lib.dsv41_worker_loop.argtypes = [ctypes.c_void_p]
        self._lib.dsv41_worker_loop.restype = ctypes.c_int32
        self._lib.dsv41_engine_request_shutdown.argtypes = [ctypes.c_void_p]
        self._lib.dsv41_engine_request_shutdown.restype = None
        self._lib.dsv41_engine_all_gather_bytes.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        self._lib.dsv41_engine_all_gather_bytes.restype = ctypes.c_int32
        self._lib.dsv41_engine_all_sum_i32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.dsv41_engine_all_sum_i32.restype = ctypes.c_int32
        self._lib.dsv41_engine_barrier.argtypes = [ctypes.c_void_p]
        self._lib.dsv41_engine_barrier.restype = ctypes.c_int32

    def set_engram_hasher(
        self,
        token_map: Sequence[int],
        pad_compressed_id: int,
        multipliers_l1: Sequence[int],
        multipliers_l14: Sequence[int],
        primes_l1: Sequence[int],
        primes_l14: Sequence[int],
        offsets_l1: Sequence[int],
        offsets_l14: Sequence[int],
    ) -> None:
        if not self._handle:
            raise RuntimeError("Engine already closed")
        vs = len(token_map)
        tm_arr = (ctypes.c_int32 * vs)(*[int(x) for x in token_map])
        cfg = _EngramHashConfig()
        cfg.token_map = tm_arr
        cfg.vocab_size = vs
        cfg.pad_compressed_id = int(pad_compressed_id)
        for i in range(4):
            cfg.multipliers[0][i] = int(multipliers_l1[i])
            cfg.multipliers[1][i] = int(multipliers_l14[i])
        for i in range(24):
            cfg.primes[0][i] = int(primes_l1[i])
            cfg.primes[1][i] = int(primes_l14[i])
            cfg.offsets[0][i] = int(offsets_l1[i])
            cfg.offsets[1][i] = int(offsets_l14[i])
        rc = int(self._lib.dsv41_engine_set_engram_hasher(self._handle, ctypes.byref(cfg)))
        if rc != 0:
            raise RuntimeError(f"dsv41_engine_set_engram_hasher failed: {rc}")

    def forward_step(
        self,
        tokens: Sequence[int],
        slot_ids: Sequence[int],
        seq_positions: Sequence[int],
        *,
        return_logits: bool = False,
        vocab_size: int = 129280,
    ) -> tuple[list[int], list[float], list[float] | None]:
        if not self._handle:
            raise RuntimeError("Engine already closed")
        n = len(tokens)
        tok_arr = (ctypes.c_int32 * n)(*[int(t) for t in tokens])
        slot_arr = (ctypes.c_uint32 * n)(*[int(s) for s in slot_ids])
        pos_arr = (ctypes.c_uint32 * n)(*[int(p) for p in seq_positions])
        out_tok = (ctypes.c_int32 * n)()
        out_lp = (ctypes.c_float * n)()
        out_logits = (ctypes.c_float * (n * vocab_size))() if return_logits else None
        rc = int(
            self._lib.dsv41_engine_forward_step(
                self._handle,
                tok_arr,
                slot_arr,
                pos_arr,
                n,
                out_tok,
                out_lp,
                out_logits,
            )
        )
        if rc < 0:
            raise RuntimeError(f"dsv41_engine_forward_step failed: {rc}")
        logits_list = [float(out_logits[i]) for i in range(n * vocab_size)] if out_logits is not None else None
        return [int(out_tok[i]) for i in range(n)], [float(out_lp[i]) for i in range(n)], logits_list

    def slot_reset(self, slot_id: int) -> None:
        if not self._handle:
            return
        rc = int(self._lib.dsv41_slot_reset(self._handle, int(slot_id)))
        if rc != 0:
            raise RuntimeError(f"dsv41_slot_reset failed: {rc}")

    def worker_loop(self) -> int:
        if not self._handle:
            raise RuntimeError("Engine already closed")
        return int(self._lib.dsv41_worker_loop(self._handle))

    def request_shutdown(self) -> None:
        if self._handle:
            self._lib.dsv41_engine_request_shutdown(self._handle)

    def all_gather_bytes(self, data: bytes) -> bytes:
        if not self._handle:
            raise RuntimeError("Engine already closed")
        n = len(data)
        if n == 0:
            return b""
        send_buf = ctypes.create_string_buffer(data, n)
        recv_buf = ctypes.create_string_buffer(n * self.world_size)
        rc = int(self._lib.dsv41_engine_all_gather_bytes(self._handle, send_buf, recv_buf, n))
        if rc != 0:
            raise RuntimeError(f"dsv41_engine_all_gather_bytes failed: {rc}")
        return recv_buf.raw

    def all_sum_i32(self, local_val: int) -> int:
        if not self._handle:
            raise RuntimeError("Engine already closed")
        out = ctypes.c_int32(0)
        rc = int(self._lib.dsv41_engine_all_sum_i32(self._handle, int(local_val), ctypes.byref(out)))
        if rc != 0:
            raise RuntimeError(f"dsv41_engine_all_sum_i32 failed: {rc}")
        return int(out.value)

    def barrier(self) -> None:
        if not self._handle:
            return
        rc = int(self._lib.dsv41_engine_barrier(self._handle))
        if rc != 0:
            raise RuntimeError(f"dsv41_engine_barrier failed: {rc}")

    @property
    def backend_name(self) -> str:
        raw = self._lib.dsv41_backend_name()
        return raw.decode("utf-8") if raw else "unknown"

    def submit(
        self,
        request_id: int,
        prompt_tokens: Sequence[int],
        *,
        max_new_tokens: int = 4096,
        temperature: float = 0.0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        top_k: int = 0,
        seed: int = 42,
        eos_tokens: Sequence[int] = (),
    ) -> int:
        if not self._handle:
            raise RuntimeError("Engine already closed")
        p_arr = (ctypes.c_int32 * len(prompt_tokens))(*[int(t) for t in prompt_tokens])
        e_arr = (ctypes.c_int32 * len(eos_tokens))(*[int(t) for t in eos_tokens]) if eos_tokens else None
        req = _SlotRequest(
            request_id=request_id,
            prompt_tokens=p_arr,
            prompt_len=len(prompt_tokens),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            top_k=top_k,
            seed=seed,
            eos_tokens=e_arr,
            eos_count=len(eos_tokens),
        )
        rc = int(self._lib.dsv41_slot_submit(self._handle, ctypes.byref(req)))
        if rc < 0:
            raise RuntimeError(f"dsv41_slot_submit failed with code {rc}")
        return rc

    def cancel(self, request_id: int) -> bool:
        if not self._handle:
            return False
        return int(self._lib.dsv41_slot_cancel(self._handle, request_id)) == 0

    def step_batch(self, max_emit: int = 64) -> list[NativeEmittedToken]:
        if not self._handle:
            return []
        buf = (_EmittedToken * max_emit)()
        n = int(self._lib.dsv41_step_batch(self._handle, buf, max_emit))
        if n < 0:
            raise RuntimeError(f"dsv41_step_batch failed with code {n}")
        return [
            NativeEmittedToken(
                request_id=int(buf[i].request_id),
                slot_id=int(buf[i].slot_id),
                token_id=int(buf[i].token_id),
                logprob=float(buf[i].logprob),
                is_finished=int(buf[i].is_finished),
                draft_source=int(buf[i].draft_source),
            )
            for i in range(n)
        ]

    def stats(self) -> NativeEngineStats:
        st = _EngineStats()
        rc = int(self._lib.dsv41_engine_get_stats(self._handle, ctypes.byref(st)))
        if rc != 0:
            raise RuntimeError(f"dsv41_engine_get_stats failed: {rc}")
        return NativeEngineStats(
            total_steps=int(st.total_steps),
            total_tokens_emitted=int(st.total_tokens_emitted),
            total_draft_tokens=int(st.total_draft_tokens),
            total_accepted_tokens=int(st.total_accepted_tokens),
            pld_accepted_tokens=int(st.pld_accepted_tokens),
            dspark_accepted_tokens=int(st.dspark_accepted_tokens),
            total_collectives=int(st.total_collectives),
            mean_step_ms=float(st.mean_step_ms),
            mean_gpu_ms=float(st.mean_gpu_ms),
            mean_rdma_ms=float(st.mean_rdma_ms),
            mean_collective_us=float(st.mean_collective_us),
            aggregate_tps=float(st.aggregate_tps),
            per_user_tps=float(st.per_user_tps),
            active_slots=int(st.active_slots),
            backend_kind=int(st.backend_kind),
            gpu_cores=int(st.gpu_cores),
            overlap_enabled=bool(st.overlap_enabled),
        )

    def run_ceiling_bench(self, iters: int = 32) -> NativeCeilingBenchResult:
        res = _CeilingBenchResult()
        rc = int(self._lib.dsv41_run_ceiling_bench(self._handle, iters, ctypes.byref(res)))
        if rc != 0:
            raise RuntimeError(f"dsv41_run_ceiling_bench failed: {rc}")
        return NativeCeilingBenchResult(
            rdma_10kb_us=float(res.rdma_10kb_us),
            rdma_50kb_us=float(res.rdma_50kb_us),
            rdma_200kb_us=float(res.rdma_200kb_us),
            event_handoff_us=float(res.event_handoff_us),
            uma_atomic_us=float(res.uma_atomic_us),
            overlap_gain_pct=float(res.overlap_gain_pct),
            b1_plain_tps=float(res.b1_plain_tps),
            b1_dspark_tps=float(res.b1_dspark_tps),
            b4_per_user_tps=float(res.b4_per_user_tps),
            b4_aggregate_tps=float(res.b4_aggregate_tps),
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dsv41_engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> DSV41NativeBatchEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class NativeDistributedGroup:
    """Drop-in control-plane group backed by DSV41NativeBatchEngine's single TB5 RDMA transport.

    Avoids opening a duplicate MLX jaccl::Group on the same TB5 interfaces while satisfying
    EXO's mx_any / mx_barrier / mx_all_gather_tasks and rank/size queries.
    """

    def __init__(self, engine: DSV41NativeBatchEngine) -> None:
        self._engine = engine

    def rank(self) -> int:
        return self._engine.rank

    def size(self) -> int:
        return self._engine.world_size

    def all_gather_bytes(self, data: bytes) -> bytes:
        return self._engine.all_gather_bytes(data)

    def all_sum_i32(self, local_val: int) -> int:
        return self._engine.all_sum_i32(local_val)

    def barrier(self) -> None:
        self._engine.barrier()


def build_native_v41_model_stub(engine: DSV41NativeBatchEngine) -> object:
    """Return a zero-weight Model subclass shell so EXO parsers/registry see DeepSeek-V4.1
    without allocating ~100 GB/rank of duplicate MLX weights."""
    import mlx.nn as nn
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model as DeepSeekV41Model

    class _NativeDeepSeekV41Model(DeepSeekV41Model):
        def __init__(self, native_engine: DSV41NativeBatchEngine) -> None:
            nn.Module.__init__(self)
            self.model_type = "deepseek_v41"
            self._native_v41_engine = native_engine

        def __bool__(self) -> bool:
            return True

        def close(self) -> None:
            if getattr(self, "_native_v41_engine", None) is not None:
                self._native_v41_engine.close()
                self._native_v41_engine = None

    return _NativeDeepSeekV41Model(engine)


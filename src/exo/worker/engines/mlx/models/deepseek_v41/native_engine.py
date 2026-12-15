"""Python ctypes bridge to the bundled DeepSeek-V4.1 Native Metal Megakernel + Zero-Copy RDMA Engine.

Also provides portable zero-dependency Prompt Lookup Decoding (PLD) and Adaptive DSpark
controllers shared between the native C-ABI engine and the MLX fallback path.
"""

from __future__ import annotations

import ctypes
import os
import platform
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
    # Search order: installed package bundle -> repo native/dsv41-megakernel/build
    search_dirs = [
        here / "native_lib",
        here.parents[6] / "native" / "dsv41-megakernel" / "build"
        if len(here.parents) > 6
        else here,
    ]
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
        lib_path: str | Path | None = None,
        metallib_path: str | Path | None = None,
    ) -> None:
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

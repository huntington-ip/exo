"""Optional Apple Neural Engine (ANE) concurrent SharedMLP offload for prefill.

On Apple Silicon (e.g. M3 Ultra), each 6-way tensor-parallel SharedMLP shard
(5120 -> 384 gate/up -> 5120 down) fits inside the ANE on-chip SRAM (~11.8 MB
FP16) and executes in ~1.3 ms for S=512 prefill chunks. Running SharedMLP on
the ANE concurrently while the GPU executes the 384-expert MXFP4 SwitchGLU MoE
hides SharedMLP latency behind the GPU (~0.8 ms/layer, ~31 ms/chunk across 40
layers).
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import warnings
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

try:
    from loguru import logger
except ImportError:
    logger = logging.getLogger(__name__)  # type: ignore[assignment]

_ANE_TARGET_SEQ = 512
_MAX_ANE_LAYERS = int(os.environ.get("EXO_ANE_MAX_LAYERS", "28"))
_ANE_ENABLED: bool | None = None
_ANE_MOD: Any = None
_LOGGED_READY = False
_SCHEDULED_LAYERS = 0
_COMPILE_QUEUE: queue.Queue[tuple[ANESharedMLP, np.ndarray, np.ndarray, np.ndarray, float]] = queue.Queue()
_WORKER_STARTED = False
_WORKER_LOCK = threading.Lock()


def _init_ane() -> Any | None:
    """Probe aneforge availability once per process."""
    global _ANE_ENABLED, _ANE_MOD
    if _ANE_ENABLED is not None:
        return _ANE_MOD if _ANE_ENABLED else None
    if os.environ.get("EXO_ANE_PREFILL", "1") == "0":
        _ANE_ENABLED = False
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import aneforge as af  # type: ignore[import-not-found]

            x = af.input((1, 64, 1, 16))
            w = np.ones((64, 64, 1, 1), dtype=np.float16) * np.float16(0.01)
            net = af.compile(af.conv(x, w), opt=None)
            net.execute()
        _ANE_MOD = af
        _ANE_ENABLED = True
        logger.info(
            f"ANE concurrent SharedMLP prefill offload enabled "
            f"(aneforge {getattr(af, '__version__', '?')}, S={_ANE_TARGET_SEQ}, max_layers={_MAX_ANE_LAYERS})"
        )
        return af
    except Exception as exc:
        _ANE_ENABLED = False
        logger.info(f"ANE prefill offload unavailable, using GPU SharedMLP: {exc}")
        return None


def _compile_worker() -> None:
    """Single background worker compiling ANE MIL graphs with zero MLX/Metal calls."""
    global _LOGGED_READY
    while True:
        runner, w_gate, w_up, w_down, limit = _COMPILE_QUEUE.get()
        try:
            af = _ANE_MOD
            if af is None:
                runner._state = "disabled"
                continue
            in_dim = int(w_gate.shape[1])
            mid_dim = int(w_gate.shape[0])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                x = af.input((1, in_dim, 1, runner.seq_len))
                gate = af.conv(x, w_gate[:, :, None, None])
                up = af.conv(x, w_up[:, :, None, None])
                if limit > 0.0:
                    gate = af.minimum(gate, limit)
                    up = af.maximum(af.minimum(up, limit), -limit)
                act = gate.silu() * up
                out = af.conv(act, w_down[:, :, None, None])
                net = af.compile(out, opt=None, compress=None)
                runner._net = net
                runner._in_view = net.input_view()
                runner._out_view = net.output_view()
                runner._state = "ready"
                if not _LOGGED_READY:
                    _LOGGED_READY = True
                    logger.info(
                        f"ANE concurrent SharedMLP compiled & ready "
                        f"(in={in_dim}, mid={mid_dim}, S={runner.seq_len})"
                    )
        except Exception as exc:
            logger.debug(f"ANE SharedMLP compile skipped: {exc}")
            runner._state = "disabled"
        finally:
            _COMPILE_QUEUE.task_done()


def _ensure_worker() -> None:
    global _WORKER_STARTED
    if _WORKER_STARTED:
        return
    with _WORKER_LOCK:
        if not _WORKER_STARTED:
            t = threading.Thread(target=_compile_worker, daemon=True, name="exo-ane-compiler")
            t.start()
            _WORKER_STARTED = True


def _extract_fp16_weight(proj: nn.Module | None) -> np.ndarray | None:
    """Dequantize a Linear / QuantizedLinear weight to float16 [out, in] on the main thread."""
    if proj is None:
        return None
    w = getattr(proj, "weight", None)
    if w is None:
        return None
    scales = getattr(proj, "scales", None)
    if scales is not None:
        bits = getattr(proj, "bits", 8)
        group_size = getattr(proj, "group_size", 32)
        mode = getattr(proj, "mode", "mxfp8")
        biases = getattr(proj, "biases", None)
        if mode == "mxfp8" or bits in (4, 8):
            try:
                dq = mx.dequantize(
                    w,
                    scales,
                    biases=biases,
                    group_size=group_size,
                    bits=bits,
                    mode=mode,
                ).astype(mx.float16)
                mx.eval(dq)
                return np.array(dq, copy=True)
            except Exception:
                return None
    w16 = w.astype(mx.float16)
    mx.eval(w16)
    return np.array(w16, copy=True)


class ANESharedMLP:
    """Lazy-compiled S=512 ANE runner for one SharedMLP shard."""

    def __init__(self, shared_mlp: nn.Module, seq_len: int = _ANE_TARGET_SEQ) -> None:
        self._shared = shared_mlp
        self.seq_len = seq_len
        self._net: Any = None
        self._in_view: np.ndarray | None = None
        self._out_view: np.ndarray | None = None
        self._state: str = "idle"

    def maybe_prepare(self) -> bool:
        if self._state == "ready":
            return True
        if self._state in ("compiling", "disabled"):
            return False
        global _SCHEDULED_LAYERS
        if _init_ane() is None:
            self._state = "disabled"
            return False
        if _SCHEDULED_LAYERS >= _MAX_ANE_LAYERS:
            self._state = "disabled"
            return False
        sh = self._shared
        gate_up = getattr(sh, "gate_up_proj", None)
        if gate_up is not None:
            w_gu = _extract_fp16_weight(gate_up)
            if w_gu is None:
                self._state = "disabled"
                return False
            mid = int(getattr(sh, "_fused_mid", w_gu.shape[0] // 2))
            w_gate = np.ascontiguousarray(w_gu[:mid])
            w_up = np.ascontiguousarray(w_gu[mid:])
        else:
            w_gate = _extract_fp16_weight(getattr(sh, "gate_proj", None))
            w_up = _extract_fp16_weight(getattr(sh, "up_proj", None))
            if w_gate is None or w_up is None:
                self._state = "disabled"
                return False
        w_down = _extract_fp16_weight(getattr(sh, "down_proj", None))
        if w_down is None:
            self._state = "disabled"
            return False
        limit = float(getattr(getattr(sh, "activation", None), "limit", 0.0))
        _SCHEDULED_LAYERS += 1
        self._state = "compiling"
        _ensure_worker()
        _COMPILE_QUEUE.put((self, w_gate, w_up, w_down, limit))
        return False

    def execute_from_f16_t(self, x_f16_t: mx.array, out_dtype: mx.Dtype) -> mx.array | None:
        if self._state != "ready" or self._net is None or self._in_view is None or self._out_view is None:
            return None
        try:
            np.copyto(self._in_view[0, :, 0, :], np.asarray(x_f16_t))
            self._net.execute()
            return mx.array(self._out_view[0, :, 0, :]).T.astype(out_dtype)
        except Exception as exc:
            logger.warning(f"ANE SharedMLP execute failed, falling back to GPU: {exc}")
            self._state = "disabled"
            return None

"""End-to-end Python ctypes bridge & shell script tests for the DeepSeek-V4.1 Native Megakernel."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ENGINE_PATH = (
    REPO_ROOT
    / "src"
    / "exo"
    / "worker"
    / "engines"
    / "mlx"
    / "models"
    / "deepseek_v41"
    / "native_engine.py"
)

# Import native_engine.py directly so it runs cleanly without requiring macOS-only `mlx`
_spec = importlib.util.spec_from_file_location("dsv41_native_engine", NATIVE_ENGINE_PATH)
assert _spec and _spec.loader
native_engine = importlib.util.module_from_spec(_spec)
sys.modules["dsv41_native_engine"] = native_engine
_spec.loader.exec_module(native_engine)


def test_prompt_lookup_draft_longest_recent_match() -> None:
    hist = [1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
    drafts, k = native_engine.prompt_lookup_draft(hist, max_draft=4)
    assert k == 4
    assert drafts == [6, 7, 8, 9]


def test_adaptive_dspark_backoff_and_recovery() -> None:
    ctrl = native_engine.AdaptiveDsparkController(enabled=True, warmup_serial=2)
    assert not ctrl.should_draft()
    ctrl.record_serial_step(5.0)
    ctrl.record_serial_step(5.0)
    assert ctrl.should_draft()
    # Three losing rounds trigger cooldown
    for _ in range(3):
        ctrl.record_draft_round(4, 0, 10.0)
    assert not ctrl.should_draft()
    for _ in range(16):
        ctrl.record_serial_step(5.0)
    assert ctrl.should_draft()


def test_compiled_c_abi_b4_continuous_batching() -> None:
    lib_path, _ = native_engine.find_bundled_native_library()
    assert lib_path is not None and lib_path.is_file(), (
        "Expected libdsv41_megakernel_ref.so (or .dylib) built before running bridge tests"
    )

    with native_engine.DSV41NativeBatchEngine(
        "synthetic://pytest-b4",
        max_batch_slots=4,
        sync_mode=native_engine.DSV41_SYNC_OVERLAP_DUAL_SLICE,
        enable_dspark=True,
        enable_pld=True,
    ) as eng:
        assert "dsv41_" in eng.backend_name

        # Submit 4 concurrent user requests (B = 4)
        for rid in range(1, 5):
            slot = eng.submit(
                request_id=rid,
                prompt_tokens=[10 + rid, 20, 30, 40, 50, 20, 30, 40],
                max_new_tokens=10,
                eos_tokens=[1],
            )
            assert 0 <= slot < 4

        finished_counts: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0}
        done_ids: set[int] = set()
        for _ in range(200):
            emitted = eng.step_batch(max_emit=64)
            if not emitted and len(done_ids) == 4:
                break
            for tok in emitted:
                finished_counts[tok.request_id] += 1
                if tok.is_finished != 0:
                    done_ids.add(tok.request_id)

        assert done_ids == {1, 2, 3, 4}
        for rid, cnt in finished_counts.items():
            assert 1 <= cnt <= 10, f"Request {rid} emitted unexpected count {cnt}"

        st = eng.stats()
        assert st.total_tokens_emitted == sum(finished_counts.values())
        assert st.aggregate_tps > 0.0
        assert st.overlap_enabled is True

        bench = eng.run_ceiling_bench(iters=6)
        assert bench.b1_plain_tps > 0.0
        assert bench.b4_aggregate_tps > bench.b1_plain_tps * 0.5


@pytest.mark.parametrize(
    "script_rel",
    [
        "native/dsv41-megakernel/build.sh",
        "native/jaccl-fast/build.sh",
        "scripts/install_jaccl_fast.sh",
        "scripts/exo_v41_cluster.sh",
    ],
)
def test_shell_scripts_syntax_clean(script_rel: str) -> None:
    p = REPO_ROOT / script_rel
    assert p.is_file()
    res = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"bash -n failed for {script_rel}: {res.stderr}"

"""Each kernel runs in its own process, so a bad one cannot take down the run.

These start real child processes that crash, hang, or hit a setup error, and
check that this process survives each one.
"""
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import isolation_workers as W  # noqa: E402
import kbench  # noqa: E402
from errors import RuntimeError_  # noqa: E402

# Generous: a spawned child has to import kbench, which is slow on a cold disk.
STARTUP_S = 120


def _run(worker, timeout_s=STARTUP_S, **kw):
    return kbench.evaluate_kernel(
        task_uid="L1_P1", arm="base", reference_source="",
        model_source="class ModelNew: pass",
        timeout_s=timeout_s, _worker=worker, **kw)


def test_result_comes_back_from_a_different_process():
    r = _run(W.succeed, sample_idx=2, repair_round=1, device=1)
    assert r.correct and r.compiled
    assert (r.sample_idx, r.repair_round) == (2, 1)
    assert r.metadata["device"] == 1
    assert r.metadata["pid"] != os.getpid()


def test_each_kernel_gets_a_fresh_process():
    assert _run(W.succeed).metadata["pid"] != _run(W.succeed).metadata["pid"]


def test_crash_is_a_model_error_not_a_dead_run():
    r = _run(W.crash)
    assert r.compiled and not r.correct
    assert r.runtime_error is RuntimeError_.UNKNOWN
    assert r.attribution == "model_error"
    assert r.metadata["isolation"] == "crashed"
    assert "139" in r.raw_error


def test_hang_is_killed_and_recorded_as_a_timeout():
    started = time.time()
    r = _run(W.hang, timeout_s=3)
    assert time.time() - started < 30
    assert r.runtime_error is RuntimeError_.TIMEOUT
    assert r.attribution == "model_error"
    assert r.metadata["isolation"] == "timeout"
    assert not mp.active_children(), "the hung child must not be left running"


def test_setup_error_stops_the_run_instead_of_being_scored():
    with pytest.raises(RuntimeError, match="KernelBench is not importable"):
        _run(W.fatal)


def test_run_continues_after_a_crash_and_a_hang():
    _run(W.crash)
    _run(W.hang, timeout_s=3)
    assert _run(W.succeed).correct


def test_isolate_false_stays_in_this_process(monkeypatch):
    monkeypatch.setattr(kbench, "_evaluate_kernel_inprocess", W.succeed)
    r = _run(None, isolate=False)
    assert r.metadata["pid"] == os.getpid()


def test_unpicklable_metadata_does_not_stop_the_run():
    r = _run(W.unpicklable_metadata)
    assert r.compiled and not r.correct
    assert r.metadata["runtime_error"] == "KernelSaysNo: bad shape"
    assert r.metadata["nested"] == {"errors": ["ValueError: x"], "n": 3}

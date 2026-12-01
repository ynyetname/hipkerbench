"""Guards against the failure the first Kaggle run hit.

Kaggle moved to CUDA 13. The pinned HIP headers (rocm-7.0.2) target CUDA 12, so
every kernel failed to compile *inside the headers*. The run finished cleanly and
reported 0% for both arms -- a broken setup that looked like a model result.

The error lines below are copied from that run's log.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import generate as G  # noqa: E402
from errors import CompileError, classify_compile, is_toolchain_error  # noqa: E402
from kbench import KernelResult  # noqa: E402
from prompts import ARMS  # noqa: E402
from tasks import Task  # noqa: E402

# Verbatim from the Kaggle log (CUDA 13 + rocm-7.0.2 headers).
KAGGLE_HEADER_ERROR = """\
/root/hip-nvidia/include/hip/nvidia_detail/nvidia_hip_runtime_api.h(672): warning #174-D: expression has no effect
/root/hip-nvidia/include/hip/nvidia_detail/nvidia_hip_runtime_api.h(1990): error: no suitable constructor exists to convert from "int" to "cudaMemLocation"
          hipMemoryAdviseTocudaMemoryAdvise(advice), device));
/root/hip-nvidia/include/hip/nvidia_detail/nvidia_hip_runtime_api.h(2508): error: class "cudaDeviceProp" has no member "clockRate"
"""

# Also verbatim: a genuine model error, in the model's own file.
KAGGLE_MODEL_ERROR = """\
/kaggle/working/hipkb-data/build/L1_P12/base/s0r0/matmul_diag/cuda.cu(22): error: identifier "dtype" is undefined
/kaggle/working/hipkb-data/build/L1_P12/base/s0r0/matmul_diag/cuda.cu(29): error: expected an expression
"""


def test_header_errors_are_toolchain_not_model():
    assert is_toolchain_error(KAGGLE_HEADER_ERROR)
    assert classify_compile(KAGGLE_HEADER_ERROR) is CompileError.TOOLCHAIN


def test_model_errors_are_still_model_errors():
    assert not is_toolchain_error(KAGGLE_MODEL_ERROR)
    assert classify_compile(KAGGLE_MODEL_ERROR) is not CompileError.TOOLCHAIN


def test_warnings_inside_headers_do_not_count():
    """Header warnings appear on every successful build too."""
    only_warning = KAGGLE_HEADER_ERROR.splitlines()[0]
    assert not is_toolchain_error(only_warning)


def test_model_including_a_bogus_hip_header_is_the_model_fault():
    """The diagnostic points at the model's file, not at our headers."""
    err = "/tmp/build/cuda.cu:3:10: fatal error: hip/hip_magic.h: No such file or directory"
    assert not is_toolchain_error(err)


def test_windows_paths_detected():
    err = r"C:\Users\x\hip-nvidia\include\hip\nvidia_detail\nvidia_hip_runtime_api.h(2508): error: class has no member"
    assert is_toolchain_error(err)


def test_toolchain_failure_is_attributed_separately():
    r = KernelResult(task_uid="L1_P4", arm="base", compiled=False, correct=False,
                     raw_error=KAGGLE_HEADER_ERROR,
                     compile_error=classify_compile(KAGGLE_HEADER_ERROR))
    assert r.attribution == "toolchain_failure"


# --------------------------------------------------------------------------
# The run stops itself instead of producing a fake 0%
# --------------------------------------------------------------------------

class StubLM:
    name = "stub"
    def chat(self, messages, **kw):
        return "```python\nclass ModelNew:\n    pass\n```"


def _tasks(tmp, n):
    out = []
    for i in range(1, n + 1):
        d = tmp / "level1"; d.mkdir(parents=True, exist_ok=True)
        p = d / f"{i}_T{i}.py"; p.write_text("class Model: pass\n")
        out.append(Task(1, i, f"T{i}", p))
    return out


def _fake_eval(errors):
    calls = {"n": 0}
    def fake(**kw):
        err = errors[min(calls["n"], len(errors) - 1)]; calls["n"] += 1
        return KernelResult(task_uid=kw["task_uid"], arm=kw["arm"], compiled=False,
                            correct=False, raw_error=err, compile_error=classify_compile(err))
    return fake


def test_run_stops_after_consecutive_toolchain_failures(monkeypatch, tmp_path):
    monkeypatch.setattr(G, "evaluate_kernel", _fake_eval([KAGGLE_HEADER_ERROR]))
    with pytest.raises(SystemExit, match="setup problem"):
        G.run_arm(_tasks(tmp_path, 10), "base", StubLM(), k_samples=1,
                  out_dir=tmp_path, max_repair_rounds=0, verbose=False)


def test_the_triggering_record_is_not_written(monkeypatch, tmp_path):
    """Otherwise resuming would skip it as already done."""
    monkeypatch.setattr(G, "evaluate_kernel", _fake_eval([KAGGLE_HEADER_ERROR]))
    with pytest.raises(SystemExit):
        G.run_arm(_tasks(tmp_path, 10), "base", StubLM(), k_samples=1,
                  out_dir=tmp_path, max_repair_rounds=0, verbose=False)
    lines = (tmp_path / "base.jsonl").read_text().splitlines()
    assert len(lines) == G.TOOLCHAIN_STREAK_LIMIT - 1


def test_model_errors_never_stop_the_run(monkeypatch, tmp_path):
    """A model that fails every task is a legitimate result, not a setup bug."""
    monkeypatch.setattr(G, "evaluate_kernel", _fake_eval([KAGGLE_MODEL_ERROR]))
    p = G.run_arm(_tasks(tmp_path, 6), "base", StubLM(), k_samples=1,
                  out_dir=tmp_path, max_repair_rounds=0, verbose=False)
    assert len(p.read_text().splitlines()) == 6


def test_error_labels_are_plain_strings(monkeypatch, tmp_path):
    """str() of a str-Enum is "CompileError.SYNTAX" on Python 3.11+; report.py
    matches on "syntax". The labels must be the plain value."""
    monkeypatch.setattr(G, "evaluate_kernel", _fake_eval([KAGGLE_MODEL_ERROR]))
    rec = G.generate_one(_tasks(tmp_path, 1)[0], ARMS["base"], StubLM(), max_repair_rounds=0)
    label = rec.attempts[0].error_label
    assert label and "." not in label and label == label.lower()


# --------------------------------------------------------------------------
# Header version follows the CUDA version
# --------------------------------------------------------------------------

def test_tag_follows_cuda_major(monkeypatch):
    import setup_hip
    monkeypatch.delenv("HIPKB_ROCM_TAG", raising=False)
    monkeypatch.setattr(setup_hip, "cuda_major", lambda: 13)
    assert setup_hip.choose_tag() == "rocm-7.2.4"
    monkeypatch.setattr(setup_hip, "cuda_major", lambda: 12)
    assert setup_hip.choose_tag() == "rocm-7.0.2"


def test_tag_env_override(monkeypatch):
    import setup_hip
    monkeypatch.setenv("HIPKB_ROCM_TAG", "rocm-7.1.1")
    assert setup_hip.choose_tag() == "rocm-7.1.1"


def test_unknown_cuda_versions_fall_back_sensibly(monkeypatch):
    import setup_hip
    monkeypatch.delenv("HIPKB_ROCM_TAG", raising=False)
    monkeypatch.setattr(setup_hip, "cuda_major", lambda: 14)
    assert setup_hip.choose_tag() == "rocm-7.2.4"
    monkeypatch.setattr(setup_hip, "cuda_major", lambda: 11)
    assert setup_hip.choose_tag() == "rocm-7.0.2"
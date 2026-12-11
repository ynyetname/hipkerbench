"""Failure labels and attribution, using messages taken from a real Kaggle T4 run."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PROFILES
from errors import CompileError, RuntimeError_, classify_failure
from generate import Attempt, GenerationRecord
from kbench import KernelResult, _absorb
from report import build_errors_from_log, relabel
from tests.test_kbench import StubKB

ILLEGAL = "CUDA error: an illegal memory access was encountered"
LOST = ("/kaggle/working/hipkb-data/build/L1_P12/base/s0r0/matmul_diag/matmul_diag.so: "
        "cannot open shared object file: No such file or directory")


def test_runtime_crash_counts_as_compiled():
    assert classify_failure(ILLEGAL) == (True, RuntimeError_.ILLEGAL_MEMORY)


def test_python_glue_errors_are_labelled():
    for msg in ("'module' object is not callable",
                "name 'conv2d_hip' is not defined",
                "'ModelNew' object has no attribute 'weight'",
                "expected scalar type Int but found Long"):
        assert classify_failure(msg) == (True, RuntimeError_.PYTHON_WRAPPER), msg


def test_other_runtime_messages():
    assert classify_failure("CUDA error: invalid argument") == (True, RuntimeError_.LAUNCH_FAILURE)
    assert classify_failure("Output mismatch") == (True, RuntimeError_.NUMERIC_MISMATCH)
    assert classify_failure(
        "Output shape mismatch: Expected torch.Size([128]), got torch.Size([64])"
    ) == (True, RuntimeError_.SHAPE_MISMATCH)


def test_build_failures_stay_compile_failures():
    assert classify_failure(LOST) == (False, CompileError.OUTPUT_LOST)
    assert classify_failure("Syntax error in custom generated code or ModelNew not found") \
        == (False, CompileError.SYNTAX)
    nvcc = ("Error building extension 'conv2d': [1/3] nvcc ...\n"
            'cuda.cu(14): error: class "uint3" has no member "w"')
    assert classify_failure(nvcc) == (False, CompileError.BAD_THREAD_INDEX)


def test_absorb_treats_a_crash_while_loading_as_compiled():
    kb = StubKB(compiled=False, correctness=False, metadata={"compilation_error": ILLEGAL})
    r = _absorb(KernelResult("L1_P6", "base"), kb, False, PROFILES["kaggle_t4"])
    assert r.compiled and r.compile_error is None
    assert r.runtime_error is RuntimeError_.ILLEGAL_MEMORY
    assert r.attribution == "model_error"


def _rec(attempt, arm="base"):
    return GenerationRecord(task_uid="L1_P12", arm=arm, sample_idx=0, level=1,
                            attempts=[attempt])


def test_relabel_fixes_old_records():
    a = Attempt(round=0, response="", compiled=False, error=ILLEGAL,
                error_label="unknown", attribution="compile_failure")
    assert relabel(_rec(a), a) == ("illegal_memory_access", "model_error")


def test_relabel_recovers_lost_compiler_output_from_log(tmp_path):
    log = tmp_path / "run.log"
    log.write_text(
        "8699.7s 3603 /kaggle/working/hipkb-data/build/L1_P12/base/s0r0/matmul_diag/"
        'cuda.cu(22): error: identifier "device" is undefined\n'
        "8699.7s 3604 auto c = torch::empty(...);\n",
        encoding="utf-8")
    errors = build_errors_from_log(log)
    a = Attempt(round=0, response="", compiled=False, error=LOST,
                error_label="unknown", attribution="compile_failure")
    assert relabel(_rec(a), a, errors) == ("undefined_identifier", "compile_failure")
    # Another arm's build dir does not match.
    assert relabel(_rec(a, arm="rag"), a, errors) == ("build_output_lost", "compile_failure")


def test_gcc_missing_include_without_quotes():
    msg = "cuda.cu:7:10: fatal error: ATen/native/cudnn/ConvUtils.h: No such file or directory"
    assert classify_failure("Error building extension 'x'\n" + msg) == (False, CompileError.MISSING_INCLUDE)

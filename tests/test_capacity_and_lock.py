"""KernelBench's "lock" heuristic, the nvcc error taxonomy, and the capacity check.

No GPU and no KernelBench checkout needed: KernelBench is replaced by a fake
module, and the capacity check by a fake evaluator.
"""
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import capacity  # noqa: E402
import kbench  # noqa: E402
from config import PROFILES  # noqa: E402
from errors import CompileError, RuntimeError_, classify_compile, is_repairable  # noqa: E402
from kbench import KernelResult  # noqa: E402
from tasks import Task  # noqa: E402

# --------------------------------------------------------------------------
# nvcc messages, in the formats nvcc / ptxas print them
# --------------------------------------------------------------------------

BUILD = "/kaggle/working/hipkb-data/build/L1_P12/base/s0r0/m/cuda.cu"

NVCC = {
    CompileError.UNDEFINED_IDENTIFIER:
        f'{BUILD}(41): error: identifier "device" is undefined',
    CompileError.RESOURCE_LIMIT:
        "ptxas error   : Entry function '_Z13matmul_kernelPKfS0_Pfi' uses too much "
        "shared data (0x40000 bytes, 0xc000 max)",
    CompileError.TYPE_MISMATCH:
        f'{BUILD}(57): error: expression must have class type but it has type "float *"',
    CompileError.SYNTAX:
        f"{BUILD}(63): error: type name is not allowed",
}


@pytest.mark.parametrize("label,message", list(NVCC.items()), ids=lambda x: str(x)[:30])
def test_real_nvcc_messages_are_not_unknown(label, message):
    assert classify_compile(message) is label


def test_class_has_no_member_is_a_type_error():
    err = f'{BUILD}(22): error: class "at::Tensor" has no member "devices"'
    assert classify_compile(err) is CompileError.TYPE_MISMATCH


def test_invented_hip_function_keeps_its_own_label():
    """The headline RAG measurement: must not be swallowed by the broader
    undefined-identifier bucket, which comes after it."""
    err = f'{BUILD}(12): error: identifier "hipLaunchKernelEx2" is undefined'
    assert classify_compile(err) is CompileError.UNKNOWN_HIP_API


def test_new_labels_are_offered_for_repair():
    assert is_repairable(CompileError.UNDEFINED_IDENTIFIER)
    assert is_repairable(CompileError.RESOURCE_LIMIT)


def test_new_labels_serialise_as_plain_strings():
    assert CompileError.UNDEFINED_IDENTIFIER.value == "undefined_identifier"
    assert CompileError.RESOURCE_LIMIT.value == "resource_limit"


# --------------------------------------------------------------------------
# KernelBench returns None when the error text contains "lock" -- and "block"
# contains "lock".
# --------------------------------------------------------------------------

BLOCK_ERROR = (f"Error building extension 'm': {BUILD}(30): error: "
               'identifier "blockSize" is undefined')


def _fake_kernelbench(monkeypatch, *, load_raises: Exception | None):
    calls = {"load": 0}

    def eval_kernel_against_ref(**kwargs):
        return None                  # what KernelBench does on a "lock" match

    def load_custom_model(src, context, build_dir):
        calls["load"] += 1
        calls["build_dir"] = build_dir
        if load_raises is not None:
            raise load_raises
        return object

    pkg = types.ModuleType("kernelbench")
    mod = types.ModuleType("kernelbench.eval")
    mod.eval_kernel_against_ref = eval_kernel_against_ref
    mod.load_custom_model = load_custom_model
    pkg.eval = mod
    monkeypatch.setitem(sys.modules, "kernelbench", pkg)
    monkeypatch.setitem(sys.modules, "kernelbench.eval", mod)
    return calls


def _evaluate():
    return kbench._evaluate_kernel_inprocess(
        task_uid="L1_P12", arm="base", reference_source="",
        model_source="class ModelNew: pass",
        profile=PROFILES["laptop"], measure_time=False)


def test_lock_heuristic_does_not_discard_a_real_compile_error(monkeypatch):
    calls = _fake_kernelbench(monkeypatch, load_raises=RuntimeError(BLOCK_ERROR))
    r = _evaluate()
    assert calls["load"] == 1
    assert not r.compiled
    assert "blockSize" in r.raw_error
    assert r.compile_error is CompileError.UNDEFINED_IDENTIFIER
    assert r.metadata["recovered_from_lock_heuristic"] is True
    assert "retryable" not in r.metadata
    assert r.attribution == "compile_failure"


def test_real_lock_contention_is_still_retryable(monkeypatch):
    _fake_kernelbench(monkeypatch, load_raises=None)     # compiles on the retry
    r = _evaluate()
    assert r.metadata["retryable"] is True
    assert r.compile_error is None


def test_recompile_uses_the_same_build_dir(monkeypatch):
    calls = _fake_kernelbench(monkeypatch, load_raises=RuntimeError(BLOCK_ERROR))
    _evaluate()
    assert calls["build_dir"].replace("\\", "/").endswith("L1_P12/base/s0r0")


def test_error_without_message_still_gets_a_name(monkeypatch):
    _fake_kernelbench(monkeypatch, load_raises=OSError())
    assert _evaluate().raw_error == "OSError"


# --------------------------------------------------------------------------
# Capacity check
# --------------------------------------------------------------------------

REFERENCE = "import torch\nclass Model(torch.nn.Module):\n    pass\n"


def _task(tmp_path, pid, source=REFERENCE):
    p = tmp_path / f"{pid}_Task{pid}.py"
    p.write_text(source)
    return Task(level=1, problem_id=pid, name=f"Task{pid}", path=p)


class FakeEval:
    """Scripted verdicts per task uid; records every call."""

    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = []

    def __call__(self, **kw):
        self.calls.append(kw)
        out = self.outcomes[kw["task_uid"]]
        if isinstance(out, Exception):
            raise out
        r = KernelResult(task_uid=kw["task_uid"], arm=kw["arm"], compiled=True)
        if out == "ok":
            r.correct = True
        else:
            r.runtime_error = out
            r.raw_error = "CUDA out of memory. Tried to allocate 4.00 GiB"
        return r


def _filter(tasks, fake, cache, gpu="Tesla T4"):
    return capacity.filter_tasks(tasks, gpu_name=gpu, cache_path=cache,
                                 evaluate=fake, verbose=False)


def test_task_whose_reference_runs_out_of_memory_is_excluded(tmp_path):
    tasks = [_task(tmp_path, 4), _task(tmp_path, 7)]
    fake = FakeEval({"L1_P4": "ok", "L1_P7": RuntimeError_.OOM})
    kept, excluded = _filter(tasks, fake, tmp_path / "c.json")
    assert [t.uid for t in kept] == ["L1_P4"]
    assert [e["task_uid"] for e in excluded] == ["L1_P7"]
    assert excluded[0]["gpu"] == "Tesla T4" and "out of memory" in excluded[0]["reason"]


def test_only_out_of_memory_excludes(tmp_path):
    """A reference that fails for any other reason is not proof the task is
    too big, so it stays in."""
    tasks = [_task(tmp_path, 1), _task(tmp_path, 2)]
    fake = FakeEval({"L1_P1": RuntimeError_.NUMERIC_MISMATCH,
                     "L1_P2": RuntimeError_.UNKNOWN})     # e.g. the child crashed
    kept, excluded = _filter(tasks, fake, tmp_path / "c.json")
    assert len(kept) == 2 and excluded == []


def test_failed_check_is_not_cached(tmp_path):
    cache = tmp_path / "c.json"
    task = _task(tmp_path, 1)
    _filter([task], FakeEval({"L1_P1": RuntimeError_.UNKNOWN}), cache)
    again = FakeEval({"L1_P1": "ok"})
    _filter([task], again, cache)
    assert len(again.calls) == 1, "an inconclusive check must be retried"


def test_setup_fault_stops_the_run_instead_of_being_a_verdict(tmp_path):
    cache = tmp_path / "c.json"
    fake = FakeEval({"L1_P1": RuntimeError("KernelBench is not importable")})
    with pytest.raises(RuntimeError, match="not importable"):
        _filter([_task(tmp_path, 1)], fake, cache)
    assert not cache.exists()


def test_reference_is_submitted_as_the_kernel(tmp_path):
    fake = FakeEval({"L1_P4": "ok"})
    _filter([_task(tmp_path, 4)], fake, tmp_path / "c.json")
    call = fake.calls[0]
    assert call["reference_source"] == REFERENCE
    assert call["model_source"].rstrip().endswith("ModelNew = Model")
    assert call["measure_time"] is False


def test_verdicts_are_cached(tmp_path):
    cache = tmp_path / "c.json"
    tasks = [_task(tmp_path, 4), _task(tmp_path, 7)]
    _filter(tasks, FakeEval({"L1_P4": "ok", "L1_P7": RuntimeError_.OOM}), cache)
    again = FakeEval({})
    kept, excluded = _filter(tasks, again, cache)
    assert again.calls == []
    assert [t.uid for t in kept] == ["L1_P4"] and len(excluded) == 1


def test_cache_is_per_gpu(tmp_path):
    cache = tmp_path / "c.json"
    tasks = [_task(tmp_path, 7)]
    _filter(tasks, FakeEval({"L1_P7": RuntimeError_.OOM}), cache, gpu="Tesla T4")
    kept, excluded = _filter(tasks, FakeEval({"L1_P7": "ok"}), cache, gpu="NVIDIA A100")
    assert [t.uid for t in kept] == ["L1_P7"] and excluded == []


def test_changed_task_source_is_rechecked(tmp_path):
    cache = tmp_path / "c.json"
    task = _task(tmp_path, 7)
    _filter([task], FakeEval({"L1_P7": RuntimeError_.OOM}), cache)
    task.path.write_text(REFERENCE + "# smaller inputs\n")
    fake = FakeEval({"L1_P7": "ok"})
    kept, _ = _filter([task], fake, cache)
    assert len(fake.calls) == 1 and len(kept) == 1


def test_corrupt_cache_is_ignored(tmp_path):
    cache = tmp_path / "c.json"
    cache.write_text("{not json")
    kept, _ = _filter([_task(tmp_path, 4)], FakeEval({"L1_P4": "ok"}), cache)
    assert len(kept) == 1


def test_recompile_makes_torch_forget_the_failed_build(monkeypatch):
    # torch skips a rebuild of sources it already tried in this process, which
    # turned every "lock" compile error into "cannot open shared object file".
    versioner = types.SimpleNamespace(entries={"matmul": ("v0", 123)})
    ext = types.ModuleType("torch.utils.cpp_extension")
    ext.JIT_EXTENSION_VERSIONER = versioner
    monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", ext)
    seen = {}

    def eval_kernel_against_ref(**kwargs):
        return None

    def load_custom_model(src, context, build_dir):
        seen["entries_at_rebuild"] = dict(versioner.entries)
        raise RuntimeError(BLOCK_ERROR)

    calls = _fake_kernelbench(monkeypatch, load_raises=None)
    sys.modules["kernelbench.eval"].eval_kernel_against_ref = eval_kernel_against_ref
    sys.modules["kernelbench.eval"].load_custom_model = load_custom_model
    r = _evaluate()
    assert seen["entries_at_rebuild"] == {}
    assert r.compile_error is CompileError.UNDEFINED_IDENTIFIER

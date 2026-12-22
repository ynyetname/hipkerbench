from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Any
from config import BUILD_DIR, EVAL, HIP_CFLAGS, KERNELBENCH_ROOT, Profile, detect_profile
from errors import (CompileError, RuntimeError_, classify_compile, classify_failure,
                    classify_runtime, truncate_for_prompt,)
from lint import LintReport, lint_kernel

def build_preamble(cflags: list[str] | None = None) -> str:
    flags = cflags if cflags is not None else HIP_CFLAGS
    return (
        "# --- injected by hipkb.kbench: do not edit ---\n"
        f"HIP_CFLAGS = {flags!r}\n"
        "# --- end injected ---\n"
    )

PREAMBLE_MARKER = "# --- injected by hipkb.kbench"

def prepare_source(model_source: str, cflags: list[str] | None = None) -> str:
    """Prepend the flag definition to generated code (idempotent, for repair rounds)."""
    if PREAMBLE_MARKER in model_source:
        return model_source
    return build_preamble(cflags) + "\n" + model_source


def strip_preamble(prepared_source: str) -> str:
    """Remove the preamble before code is shown to the model (repair prompts, SFT targets)."""
    lines = prepared_source.splitlines(keepends=True)
    out, inside = [], False
    for ln in lines:
        if ln.startswith(PREAMBLE_MARKER):
            inside = True
            continue
        if inside and ln.startswith("# --- end injected ---"):
            inside = False
            continue
        if not inside:
            out.append(ln)
    return "".join(out).lstrip("\n")

@dataclass
class KernelResult:
    """Outcome of evaluating one generated kernel."""
    task_uid: str
    arm: str
    sample_idx: int = 0
    repair_round: int = 0

    compiled: bool = False
    correct: bool = False

    runtime_ms: float | None = None
    baseline_ms: float | None = None
    timing_trusted: bool = False

    compile_error: CompileError | None = None
    runtime_error: RuntimeError_ | None = None
    raw_error: str = ""

    lint: LintReport | None = None
    compliance_issues: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def speedup(self) -> float | None:
        """Baseline over ours (>1 is faster); None when timing is untrusted."""
        if not (self.timing_trusted and self.runtime_ms and self.baseline_ms):
            return None
        if self.runtime_ms <= 0:
            return None
        return self.baseline_ms / self.runtime_ms

    @property
    def attribution(self) -> str:
        """Why it failed. Wave-64 assumptions (from AMD docs) count as platform_artifact."""
        if self.correct:
            return "correct"
        if not self.compiled:
            if self.compile_error is CompileError.TOOLCHAIN:
                return "toolchain_failure"
            return "compile_failure"
        if self.lint is not None and self.lint.breaks:
            return "platform_artifact"
        return "model_error"

    @property
    def repairable(self) -> bool:
        from errors import is_repairable
        label = self.compile_error or self.runtime_error
        return label is not None and is_repairable(label)

    def error_for_prompt(self) -> str:
        return truncate_for_prompt(self.raw_error)

def verify_upstream_assumptions(kernelbench_root=None) -> list[str]:
    """Return a list of broken assumptions. Empty means we are safe to proceed."""
    root = kernelbench_root or KERNELBENCH_ROOT
    eval_py = root / "src" / "kernelbench" / "eval.py"
    problems: list[str] = []

    if not eval_py.is_file():
        return [f"Cannot find {eval_py}. Is KERNELBENCH_ROOT correct?"]

    src = eval_py.read_text()
    # The HIP vendor guard must still key off the backend label, not the code.
    if not re.search(r'backend_lower\s*==\s*["\']hip["\'].*vendor\s*!=\s*["\']amd["\']', src, re.S):
        problems.append(
            "The HIP/AMD vendor guard in eval.py has changed shape. Re-read it "
            "before trusting backend='cuda' as the HIP-on-NVIDIA route."
        )
    # cuda must use the plain exec path; generated code calls load_inline itself.
    m = re.search(r"uses_tempfile\s*=\s*backend\.lower\(\)\s*in\s*(\[[^\]]*\])", src)
    if not m:
        problems.append("Could not find the uses_tempfile assignment in eval.py.")
    elif "cuda" in m.group(1):
        problems.append(
            "eval.py now routes the cuda backend through the tempfile loader. "
            "Generated kernels will not load the way this adapter expects."
        )
    # Generated code must run in a context dict, or the preamble is not in scope.
    if "exec(model_custom_src, context)" not in src:
        problems.append(
            "load_custom_model no longer execs generated code into a context "
            "dict. The HIP_CFLAGS preamble may not be in scope."
        )
    return problems

def kernelbench_importable() -> bool:
    try:
        import kernelbench  
        return True
    except ImportError:
        return False

def _recover_compile_error(prepared_source: str, build_dir: str) -> str | None:
    """Compile the kernel again and return the error text, or None if it builds."""
    from kernelbench.eval import load_custom_model
    # torch remembers the sources it already tried to build in this process and
    # skips the rebuild, so the import fails with "cannot open shared object
    # file" and the compiler message is lost. Make it forget them first.
    try:
        from torch.utils.cpp_extension import JIT_EXTENSION_VERSIONER
        JIT_EXTENSION_VERSIONER.entries.clear()
    except ImportError:
        pass
    try:
        load_custom_model(prepared_source, {}, build_dir)
        return None
    except Exception as e:  # noqa: BLE001
        return str(e) or type(e).__name__


def _evaluate_kernel_inprocess(
    task_uid: str,
    arm: str,
    reference_source: str,
    model_source: str,
    *,
    sample_idx: int = 0,
    repair_round: int = 0,
    profile: Profile | None = None,
    device: int = 0,
    measure_time: bool | None = None,
) -> KernelResult:
    """Compile, verify, and time (only where timing is trusted) one generated kernel."""
    from prompts import prompt_compliance

    profile = profile or detect_profile()
    if measure_time is None:
        measure_time = profile.trust_timing

    result = KernelResult(
        task_uid=task_uid, arm=arm,
        sample_idx=sample_idx, repair_round=repair_round,
    )

    clean_source = strip_preamble(model_source)
    result.lint = lint_kernel(clean_source)
    result.compliance_issues = prompt_compliance(clean_source)

    prepared = prepare_source(model_source)

    try:
        from kernelbench.eval import eval_kernel_against_ref
    except ImportError as e:
        # Stop the run: scoring every kernel as broken would blame the model.
        raise RuntimeError(
            f"KernelBench is not importable ({e}). Put KernelBench/src on "
            "PYTHONPATH and install its deps (litellm, python-dotenv, openai)."
        ) from e

    build_dir = str(BUILD_DIR / task_uid / arm / f"s{sample_idx}r{repair_round}")
    try:
        kb = eval_kernel_against_ref(
            original_model_src=reference_source,
            custom_model_src=prepared,
            backend="cuda",  # on NVIDIA, HIP compiles as CUDA
            measure_performance=measure_time,
            num_correct_trials=EVAL.n_correctness_trials,
            num_perf_trials=EVAL.n_timing_trials if measure_time else 0,
            build_dir=build_dir,
            device=device,
        )
    except Exception as e:  # noqa: BLE001 -- a bad kernel can raise anything
        result.raw_error = str(e)
        _set_failure(result, str(e))
        return result

    if kb is None:
        # KernelBench returns None for errors containing "lock", which also
        # matches "block"/"blockIdx". Recompile to recover the real message.
        err = _recover_compile_error(prepared, build_dir)
        if err is None:
            result.raw_error = "KernelBench returned None (build lock contention); retry"
            result.metadata["retryable"] = True
            return result
        result.raw_error = err
        result.compile_error = classify_compile(err)
        result.metadata["recovered_from_lock_heuristic"] = True
        return result

    return _absorb(result, kb, measure_time, profile)


def _set_failure(result: KernelResult, err: str) -> None:
    """Label a failure that KernelBench (or an exception) did not mark as compiled.

    A recognised run-time error means the kernel built and then failed, so it
    counts as compiled: otherwise an illegal memory access is scored as a
    compile failure.
    """
    compiled, label = classify_failure(err)
    result.compiled = compiled
    if compiled:
        result.compile_error, result.runtime_error = None, label
    else:
        result.compile_error = label


def _absorb(
    result: KernelResult, kb: Any, measure_time: bool, profile: Profile
) -> KernelResult:
    """Fold a KernelBench result object into ours."""
    result.compiled = bool(getattr(kb, "compiled", False))
    result.correct = bool(getattr(kb, "correctness", False))
    meta = dict(getattr(kb, "metadata", {}) or {})
    result.metadata.update(meta)

    if not result.compiled:
        err = str(meta.get("compilation_error", "")) or str(meta.get("compilation_error_name", ""))
        result.raw_error = err
        _set_failure(result, err)
    elif not result.correct:
        err = str(meta.get("runtime_error", "")) or str(meta.get("correctness_issue", ""))
        result.raw_error = err
        # No error text means it ran but produced wrong numbers.
        result.runtime_error = classify_runtime(err, values_differed=not err)

    if measure_time:
        runtime = getattr(kb, "runtime", None)
        if runtime is not None and runtime > 0:
            result.runtime_ms = float(runtime)
            result.timing_trusted = profile.trust_timing

    return result


# Each kernel runs in its own process: an illegal memory access poisons the
# whole CUDA context, and a hung kernel can be killed after a timeout.

def _plain(value: Any) -> Any:
    """JSON-style copy: anything else (e.g. exception objects) becomes a string."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, BaseException):
        return f"{type(value).__name__}: {value}"
    return str(value)


def _isolated_child(conn, kwargs: dict, worker=None) -> None:
    try:
        try:
            result = (worker or _evaluate_kernel_inprocess)(**kwargs)
        except Exception as e:  # noqa: BLE001
            # Infrastructure faults are re-raised in the parent, not scored.
            conn.send(("fatal", f"{type(e).__name__}: {e}"))
            return
        # KernelBench puts exception objects in metadata; one whose class was
        # defined by the generated code cannot be pickled back to the parent.
        result.metadata = _plain(result.metadata)
        conn.send(("ok", result))
    finally:
        conn.close()


def _failed_result(kwargs: dict, *, runtime_error: RuntimeError_, message: str,
                   note: str) -> KernelResult:
    """Result for a kernel whose process hung or crashed (a runtime failure)."""
    from prompts import prompt_compliance
    clean = strip_preamble(kwargs["model_source"])
    r = KernelResult(task_uid=kwargs["task_uid"], arm=kwargs["arm"],
                     sample_idx=kwargs.get("sample_idx", 0),
                     repair_round=kwargs.get("repair_round", 0),
                     compiled=True, correct=False,
                     runtime_error=runtime_error, raw_error=message)
    r.lint = lint_kernel(clean)
    r.compliance_issues = prompt_compliance(clean)
    r.metadata["isolation"] = note
    return r


def evaluate_kernel(
    task_uid: str,
    arm: str,
    reference_source: str,
    model_source: str,
    *,
    sample_idx: int = 0,
    repair_round: int = 0,
    profile: Profile | None = None,
    device: int = 0,
    measure_time: bool | None = None,
    isolate: bool = True,
    timeout_s: float | None = None,
    _worker=None,
) -> KernelResult:
    """Evaluate one kernel in its own process (isolate=False is for debugging only)."""
    kwargs = dict(task_uid=task_uid, arm=arm, reference_source=reference_source,
                  model_source=model_source, sample_idx=sample_idx,
                  repair_round=repair_round, profile=profile, device=device,
                  measure_time=measure_time)
    if not isolate:
        return _evaluate_kernel_inprocess(**kwargs)

    import multiprocessing as mp

    if timeout_s is None:
        timeout_s = EVAL.compile_timeout_s + EVAL.run_timeout_s

    # spawn, not fork: CUDA state cannot be inherited.
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_isolated_child, args=(child_conn, kwargs, _worker),
                       daemon=True)
    proc.start()
    child_conn.close()

    try:
        if not parent_conn.poll(timeout_s):
            proc.kill()
            proc.join(10)
            return _failed_result(
                kwargs, runtime_error=RuntimeError_.TIMEOUT,
                message=f"kernel did not finish within {timeout_s:.0f}s (killed)",
                note="timeout")
        status, payload = parent_conn.recv()
    except EOFError:
        proc.join(10)
        return _failed_result(
            kwargs, runtime_error=RuntimeError_.UNKNOWN,
            message=f"evaluation process crashed (exit code {proc.exitcode})",
            note="crashed")
    finally:
        parent_conn.close()

    proc.join(30)
    if proc.is_alive():
        proc.kill()

    if status == "fatal":
        raise RuntimeError(payload)
    return payload

"""Exclude tasks too big for this GPU, whatever kernel the model writes.

Each task's own reference code is evaluated as a perfect kernel; only a proven
out-of-memory excludes the task. Verdicts are cached per GPU and task source.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

from config import DATA_DIR
from errors import RuntimeError_
from tasks import Task

CACHE_PATH = DATA_DIR / "capacity_cache.json"

FITS = "fits"
TOO_BIG = "too_big"
UNVERIFIED = "unverified"        # the check itself failed; task is kept


def reference_as_kernel(reference_source: str) -> str:
    """The reference program, renamed so KernelBench accepts it as ModelNew."""
    return reference_source.rstrip() + "\n\n\nModelNew = Model\n"


def _cache_key(gpu: str, task: Task) -> str:
    digest = hashlib.sha256(task.source.encode("utf-8")).hexdigest()[:12]
    return f"{gpu}|{task.uid}|{digest}"


def _load_cache(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)                # never leave a half-written cache behind


def check_task(task: Task, *, device: int = 0,
               evaluate: Callable | None = None) -> tuple[str, str]:
    """(verdict, detail) for one task. Setup faults propagate; they are not verdicts."""
    if evaluate is None:
        from kbench import evaluate_kernel as evaluate
    r = evaluate(
        task_uid=task.uid, arm="capacity",
        reference_source=task.source,
        model_source=reference_as_kernel(task.source),
        measure_time=False, device=device,
    )
    if r.correct:
        return FITS, ""
    if r.runtime_error is RuntimeError_.OOM:
        return TOO_BIG, (r.raw_error or "out of memory")[:300]
    label = r.runtime_error or r.compile_error
    return UNVERIFIED, f"{label.value if label else 'failed'}: {r.raw_error}"[:300]


def filter_tasks(
    tasks: list[Task],
    *,
    device: int = 0,
    gpu_name: str | None = None,
    cache_path: Path | None = None,
    evaluate: Callable | None = None,
    verbose: bool = True,
) -> tuple[list[Task], list[dict]]:
    """Split tasks into (evaluable, excluded). `excluded` is JSON-ready."""
    if gpu_name is None:
        import torch
        gpu_name = torch.cuda.get_device_name(device)
    cache_path = cache_path or CACHE_PATH
    cache = _load_cache(cache_path)

    n_cached = sum(1 for t in tasks if _cache_key(gpu_name, t) in cache)
    if verbose:
        print(f"capacity check on {gpu_name}: {len(tasks)} task(s) to test "
              f"({n_cached} cached)")

    kept: list[Task] = []
    excluded: list[dict] = []
    for n, task in enumerate(tasks, start=1):
        key = _cache_key(gpu_name, task)
        if key in cache:
            verdict, detail = cache[key]["verdict"], cache[key]["detail"]
            note = " (cached)"
        else:
            verdict, detail = check_task(task, device=device, evaluate=evaluate)
            if verdict != UNVERIFIED:
                # Failed checks are not cached, so they are retried next run.
                cache[key] = {"verdict": verdict, "detail": detail}
                _save_cache(cache_path, cache)   # per task: survives a killed session
            note = ""
        if verbose:
            extra = f" -- {detail[:120]}" if verdict == UNVERIFIED and detail else ""
            print(f"  [{n}/{len(tasks)}] {task.uid}: {verdict}{note}{extra}")

        if verdict == TOO_BIG:
            excluded.append({"task_uid": task.uid, "level": task.level,
                             "name": task.name, "gpu": gpu_name,
                             "reason": detail})
        else:
            kept.append(task)

    if verbose:
        ids = [e["task_uid"] for e in excluded]
        print(f"{len(kept)} task(s) evaluable on {gpu_name}; "
              f"{len(excluded)} excluded as too big: {ids}")
    return kept, excluded

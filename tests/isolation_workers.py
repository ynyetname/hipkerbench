"""Stand-ins for the real evaluator, run inside child processes by test_isolation.

They live in their own importable module because "spawn" pickles the worker by
name, and the child has to be able to import it. No GPU needed.
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kbench import KernelResult  # noqa: E402


def succeed(**kwargs):
    r = KernelResult(task_uid=kwargs["task_uid"], arm=kwargs["arm"],
                     sample_idx=kwargs["sample_idx"],
                     repair_round=kwargs["repair_round"],
                     compiled=True, correct=True)
    r.metadata["pid"] = os.getpid()
    r.metadata["device"] = kwargs["device"]
    return r


def unpicklable_metadata(**kwargs):
    """Like KernelBench: an exception object from the generated code in metadata."""
    class KernelSaysNo(Exception):          # local class: cannot be pickled
        pass
    r = KernelResult(task_uid=kwargs["task_uid"], arm=kwargs["arm"],
                     compiled=True, correct=False)
    r.metadata["runtime_error"] = KernelSaysNo("bad shape")
    r.metadata["nested"] = {"errors": [ValueError("x")], "n": 3}
    return r


def crash(**kwargs):
    """Die without reporting anything, like a segfault."""
    os._exit(139)


def hang(**kwargs):
    """A kernel that never returns."""
    time.sleep(600)


def fatal(**kwargs):
    """A setup fault, not a kernel failure."""
    raise RuntimeError("KernelBench is not importable")

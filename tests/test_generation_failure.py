"""A prompt the GPU cannot handle must not stop the run.

The first full Kaggle run died after 6.8 hours: one long repair prompt ran the
model out of GPU memory, and that single failure ended everything.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import generate as G  # noqa: E402
from kbench import KernelResult  # noqa: E402
from prompts import ARMS  # noqa: E402
from tasks import Task  # noqa: E402


class FlakyLM:
    """Fails with the given label on the listed calls, works otherwise."""
    name = "stub"

    def __init__(self, fail_on=(), label="generation_oom"):
        self.calls, self.fail_on, self.label = 0, set(fail_on), label

    def chat(self, messages, **kw):
        self.calls += 1
        if self.calls in self.fail_on:
            raise G.GenerationFailed(self.label, "simulated")
        return "```python\nclass ModelNew:\n    pass\n```"


def _tasks(tmp, n):
    d = tmp / "level1"; d.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(1, n + 1):
        p = d / f"{i}_T{i}.py"; p.write_text("class Model: pass\n")
        out.append(Task(1, i, f"T{i}", p))
    return out


@pytest.fixture
def passing(monkeypatch):
    monkeypatch.setattr(G, "evaluate_kernel", lambda **kw: KernelResult(
        kw["task_uid"], kw["arm"], compiled=True, correct=True))


def test_failure_is_recorded_not_raised(tmp_path, passing):
    rec = G.generate_one(_tasks(tmp_path, 1)[0], ARMS["base"], FlakyLM(fail_on={1}),
                         max_repair_rounds=0)
    a = rec.attempts[-1]
    assert a.error_label == "generation_oom"
    assert a.attribution == "generation_failure"
    assert not rec.succeeded


def test_run_continues_past_a_failed_generation(tmp_path, passing):
    lm = FlakyLM(fail_on={2})
    path = G.run_arm(_tasks(tmp_path, 4), "base", lm, k_samples=1,
                     out_dir=tmp_path, max_repair_rounds=0, verbose=False)
    records = G.load_records(path)
    assert len(records) == 4, "every task must still get a record"
    assert sum(r.succeeded for r in records) == 3


def test_failure_during_repair_keeps_the_first_attempt(tmp_path, monkeypatch):
    """The crash happened on a repair round -- the round-0 attempt must survive."""
    from errors import CompileError
    monkeypatch.setattr(G, "evaluate_kernel", lambda **kw: KernelResult(
        kw["task_uid"], kw["arm"], compiled=False, correct=False,
        raw_error="error: expected a ';'", compile_error=CompileError.SYNTAX))
    rec = G.generate_one(_tasks(tmp_path, 1)[0], ARMS["base"],
                         FlakyLM(fail_on={2}, label="prompt_too_long"),
                         max_repair_rounds=1)
    assert [a.round for a in rec.attempts] == [0, 1]
    assert rec.attempts[0].error_label == "syntax"
    assert rec.attempts[1].error_label == "prompt_too_long"

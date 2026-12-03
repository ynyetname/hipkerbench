"""A run must stop cleanly before Kaggle's 12-hour limit kills it."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import generate as G  # noqa: E402
from config import out_of_time  # noqa: E402
from kbench import KernelResult  # noqa: E402
from tasks import Task  # noqa: E402


class StubLM:
    name = "stub"
    def chat(self, messages, **kw):
        return "```python\nclass ModelNew:\n    pass\n```"


def test_no_deadline_means_unlimited(monkeypatch):
    monkeypatch.delenv("HIPKB_DEADLINE", raising=False)
    assert not out_of_time()


def test_past_deadline_is_out_of_time(monkeypatch):
    monkeypatch.setenv("HIPKB_DEADLINE", str(time.time() - 1))
    assert out_of_time()


def test_generation_stops_cleanly_and_resumes(monkeypatch, tmp_path):
    d = tmp_path / "level1"; d.mkdir()
    tasks = []
    for i in (1, 2, 3):
        p = d / f"{i}_T{i}.py"; p.write_text("class Model: pass\n")
        tasks.append(Task(1, i, f"T{i}", p))
    monkeypatch.setattr(G, "evaluate_kernel", lambda **kw: KernelResult(
        kw["task_uid"], kw["arm"], compiled=True, correct=True))

    monkeypatch.setenv("HIPKB_DEADLINE", str(time.time() - 1))      # already out of time
    path = G.run_arm(tasks, "base", StubLM(), k_samples=1, out_dir=tmp_path,
                     max_repair_rounds=0, verbose=False)
    assert not path.exists() or path.read_text() == ""

    monkeypatch.delenv("HIPKB_DEADLINE")                              # next session
    G.run_arm(tasks, "base", StubLM(), k_samples=1, out_dir=tmp_path,
              max_repair_rounds=0, verbose=False)
    assert len(path.read_text().splitlines()) == 3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evaluate as E  # noqa: E402
import generate as G  # noqa: E402


def _rec(uid, correct):
    return G.GenerationRecord(task_uid=uid, arm="base", sample_idx=0, level=1,
                              attempts=[G.Attempt(round=0, response=0, correct=correct)])


def _res(uid, correct, error=""):
    return E.TimedResult(task_uid=uid, level=1, arm="base", sample_idx=0,
                         repair_round=0, correct=correct, error=error)


def test_drop_lost_only_redoes_passing_kernels_that_never_got_to_run(tmp_path):
    p = tmp_path / "base.jsonl"
    records = [_rec(f"L1_P{i}", True) for i in range(1, 5)] + [_rec("L1_P5", False)]
    results = [_res("L1_P1", True),                                # timed fine
               _res("L1_P2", False),                               # lost, no error saved
               _res("L1_P3", False, "CUDA out of memory. Tried"),  # lost to a full GPU
               _res("L1_P4", False, "output mismatch"),            # really failed
               _res("L1_P5", False)]                               # never passed
    p.write_text("".join(r.to_json() + "\n" for r in results), encoding="utf-8")
    assert E.drop_lost(p, records) == 2
    assert [r.task_uid for r in E.load_results(p)] == ["L1_P1", "L1_P4", "L1_P5"]
    assert E.drop_lost(p, records) == 0

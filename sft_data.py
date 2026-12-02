"""Build the supervised fine-tuning dataset from train-split generations."""
from __future__ import annotations
import argparse
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

from config import GENERATIONS_DIR, SFT_DIR, ensure_dirs
from generate import GenerationRecord, load_records
from kbench import strip_preamble
from prompts import ARMS, build_prompt, build_repair_prompt
from tasks import Task, load_tasks, split_tasks

class ExampleKind(str, Enum):
    DIRECT = "direct"   
    REPAIR = "repair"    

@dataclass
class SFTExample:
    """One training example, already in chat form."""
    messages: list[dict[str, str]]
    completion: str
    kind: ExampleKind
    task_uid: str
    level: int
    source_arm: str
    repair_round: int = 0
    metadata: dict = field(default_factory=dict)

    def to_json(self) -> str:
        d = asdict(self)
        d["kind"] = self.kind.value
        return json.dumps(d, ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "SFTExample":
        d = json.loads(line)
        d["kind"] = ExampleKind(d["kind"])
        return cls(**d)

    def to_chat(self) -> list[dict[str, str]]:
        """Full conversation including the target, for the trainer."""
        return self.messages + [{"role": "assistant", "content": self.completion}]

def _fence(code: str) -> str:
    """Wrap a kernel the way the model is asked to emit it.

    Training on bare code would teach it to drop the fence, and then
    extract_model_new would fail on every generation at inference.
    """
    return f"```python\n{strip_preamble(code).strip()}\n```"

def examples_from_record(
    record: GenerationRecord,
    task: Task,
    *,
    include_direct: bool = True,
    include_repair: bool = True,
) -> list[SFTExample]:
    """Turn one generation record into zero or more training examples."""
    out: list[SFTExample] = []
    attempts = record.attempts
    if not attempts:
        return out
    # The prompt the model actually saw. Retrieved context is deliberately NOT
    # reconstructed: the SFT arm is evaluated without retrieval, and training on
    # prompts that carry documentation the model will not have at inference is a
    # train/serve mismatch.
    spec = ARMS["base"]
    base_messages = build_prompt(task.source, spec)

    for i, attempt in enumerate(attempts):
        if not (attempt.correct and attempt.code):
            continue

        if attempt.round == 0:
            if include_direct:
                out.append(SFTExample(
                    messages=base_messages,
                    completion=_fence(attempt.code),
                    kind=ExampleKind.DIRECT,
                    task_uid=task.uid, level=record.level,
                    source_arm=record.arm,
                ))
        elif include_repair:
            # Chain the whole history up to this point, so the model sees the
            # same context it would see at inference during a repair round.
            prev = attempts[i - 1]
            if not (prev.code and prev.error):
                continue
            messages = build_repair_prompt(
                base_messages, strip_preamble(prev.code), prev.error
            )
            out.append(SFTExample(
                messages=messages,
                completion=_fence(attempt.code),
                kind=ExampleKind.REPAIR,
                task_uid=task.uid, level=record.level,
                source_arm=record.arm, repair_round=attempt.round,
                metadata={"error_label": prev.error_label},
            ))

    return out

def build_dataset(
    gen_dir: Path | None = None,
    levels: tuple[int, ...] = (1, 2, 3),
    *,
    include_direct: bool = True,
    include_repair: bool = True,
    max_per_task: int | None = 2,
    seed: int = 0,
) -> list[SFTExample]:
    """Collect training examples from every arm's generations.

    `max_per_task` caps how many examples one task contributes. Without it, an
    easy task solved by six arms at k=3 supplies eighteen near-identical
    examples and dominates the gradient.
    """
    # Training data comes from the train-split run, which generate.py writes to
    # its own folder so it can never mix with the test-split records.
    gen_dir = gen_dir or (GENERATIONS_DIR / "train")

    all_tasks = load_tasks(levels=levels)
    train, test = split_tasks(all_tasks)
    train_by_uid = {t.uid: t for t in train}
    test_uids = {t.uid for t in test}

    examples: list[SFTExample] = []
    leaked: set[str] = set()

    for path in sorted(gen_dir.glob("*.jsonl")):
        for record in load_records(path):
            if record.task_uid in test_uids:
                leaked.add(record.task_uid)
                continue
            task = train_by_uid.get(record.task_uid)
            if task is None:
                continue      # a level we are not building for
            examples.extend(examples_from_record(
                record, task,
                include_direct=include_direct,
                include_repair=include_repair,
            ))

    if leaked:
        # Not an error: generate.py is also run on the train split deliberately,
        # and the test records simply do not belong here. But it must be visible.
        print(f"  skipped {len(leaked)} test-split tasks found in generations")

    if max_per_task:
        rng = random.Random(seed)
        by_task: dict[str, list[SFTExample]] = {}
        for e in examples:
            by_task.setdefault(e.task_uid, []).append(e)
        capped: list[SFTExample] = []
        for group in by_task.values():
            # Prefer repair examples when trimming -- they are rarer and carry
            # more signal than another copy of a working kernel.
            group.sort(key=lambda e: (e.kind is not ExampleKind.REPAIR, rng.random()))
            capped.extend(group[:max_per_task])
        examples = capped

    assert_no_test_leakage(examples, test_uids)
    return examples

def assert_no_test_leakage(examples: list[SFTExample], test_uids: set[str]) -> None:
    """The invariant the whole reproduction rests on.

    Called on every build. A leak inflates every SFT number with no symptom.
    """
    leaked = {e.task_uid for e in examples} & test_uids
    if leaked:
        raise AssertionError(
            f"Test-split tasks in the training set: {sorted(leaked)[:5]}"
            f" ({len(leaked)} total). This is the exact failure the split exists"
            " to prevent."
        )

def save(examples: list[SFTExample], path: Path | None = None) -> Path:
    path = path or (SFT_DIR / "train.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for e in examples:
            f.write(e.to_json() + "\n")
    return path

def load(path: Path | None = None) -> list[SFTExample]:
    path = path or (SFT_DIR / "train.jsonl")
    if not path.is_file():
        raise FileNotFoundError(f"No SFT data at {path}. Run: python sft_data.py")
    with path.open(encoding="utf-8") as f:
        return [SFTExample.from_json(line) for line in f if line.strip()]

def summarize(examples: list[SFTExample]) -> str:
    if not examples:
        return "(no examples)"

    kinds = Counter(e.kind.value for e in examples)
    levels = Counter(e.level for e in examples)
    arms = Counter(e.source_arm for e in examples)
    tasks = len({e.task_uid for e in examples})

    lines = [f"{len(examples)} examples from {tasks} tasks", ""]
    lines.append(f"{'kind':<10}{'count':>7}")
    for k, n in sorted(kinds.items()):
        lines.append(f"{k:<10}{n:>7}")
    lines.append("")
    lines.append(f"{'level':<10}{'count':>7}")
    for lv, n in sorted(levels.items()):
        lines.append(f"{lv:<10}{n:>7}")
    lines.append("")
    lines.append(f"{'from arm':<10}{'count':>7}")
    for a, n in sorted(arms.items()):
        lines.append(f"{a:<10}{n:>7}")

    top_level, top_n = levels.most_common(1)[0]
    share = top_n / len(examples)
    if share > 0.6:
        lines.append("")
        lines.append(f"WARNING: level {top_level} is {share:.0%} of the training set. "
                     "The paper hit the same imbalance and reported it as a limitation.")

    return "\n".join(lines)

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--levels", default="1,2,3")
    ap.add_argument("--no-direct", action="store_true",
                    help="repair trajectories only (extension #4 in isolation)")
    ap.add_argument("--no-repair", action="store_true",
                    help="finished kernels only (reproduces the paper)")
    ap.add_argument("--max-per-task", type=int, default=2)
    args = ap.parse_args()

    ensure_dirs()
    levels = tuple(int(x) for x in args.levels.split(","))

    examples = build_dataset(
        levels=levels,
        include_direct=not args.no_direct,
        include_repair=not args.no_repair,
        max_per_task=args.max_per_task or None,
    )

    if not examples:
        raise SystemExit(
            "No training examples. Did you run generate.py with --split train?"
        )

    path = save(examples)
    print()
    print(summarize(examples))
    print(f"\nsaved to {path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
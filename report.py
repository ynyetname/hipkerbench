"""Print the results tables for every arm."""
from __future__ import annotations
import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from errors import CompileError, classify_compile, classify_failure, classify_runtime
from config import EVAL, GENERATIONS_DIR, RESULTS_DIR, detect_profile
from evaluate import TimedResult, fast_p, load_results
from generate import GenerationRecord, load_records

ARM_ORDER = ["base", "rand", "rag", "sft", "rag_sft", "repair", "hint"]

def _order(arms):
    known = [a for a in ARM_ORDER if a in arms]
    return known + sorted(a for a in arms if a not in ARM_ORDER)

def _pct(x: float | None) -> str:
    return "--" if x is None else f"{x:.1%}"

def table_fast_p(results_by_arm: dict[str, list[TimedResult]],
                 level: int | None = None,
                 thresholds: tuple[float, ...] | None = None,
                 metric: str = "pass_at_1") -> str:
    thresholds = thresholds or EVAL.fast_p_thresholds
    arms = _order(results_by_arm)
    if not arms:
        return "(no results)"

    head = f"{'arm':<10}" + "".join(f"{'p=' + str(p):>9}" for p in thresholds)
    lines = [head, "-" * len(head)]

    for arm in arms:
        rows = {r.threshold: r for r in fast_p(results_by_arm[arm],
                                               thresholds=thresholds, level=level)}
        cells = []
        for p in thresholds:
            r = rows.get(p)
            if r is None or not r.timing_available:
                cells.append(f"{'--':>9}")
            else:
                cells.append(f"{getattr(r, metric):>8.1%} ")
        lines.append(f"{arm:<10}" + "".join(cells))

    lines.append("")
    label = "pass@1" if metric == "pass_at_1" else "best@k"
    lines.append(f"p=0 is the correctness rate. metric: {label}")
    return "\n".join(lines)

# A compiler diagnostic in a run log, tied to its build dir: .../build/<task>/<arm>/s<i>r<j>/...
_LOG_DIAG = re.compile(
    r"/build/(?P<task>[^/\s]+)/(?P<arm>[^/\s]+)/s(?P<s>\d+)r(?P<r>\d+)/\S*?"
    r"(?:\(\d+\)|:\d+:\d+):\s*(?:fatal\s+)?error\b.*")


def build_errors_from_log(path: Path) -> dict[tuple[str, str, int, int], list[str]]:
    """Compiler error lines per (task, arm, sample, round), read from a run log."""
    out: dict[tuple[str, str, int, int], list[str]] = defaultdict(list)
    with Path(path).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _LOG_DIAG.search(line)
            if m:
                key = (m["task"], m["arm"], int(m["s"]), int(m["r"]))
                if m.group(0) not in out[key]:
                    out[key].append(m.group(0))
    return dict(out)


_KEEP_ATTRIBUTION = {"correct", "generation_failure", "platform_artifact", "toolchain_failure"}


def relabel(rec: GenerationRecord, attempt, build_errors=None) -> tuple[str, str]:
    """(error label, attribution) for an attempt, re-derived from its stored error text.

    Older runs stored any exception as a compile failure and let an "unknown"
    compile label hide a known runtime one; this fixes both without a rerun.
    build_errors (from build_errors_from_log) recovers compiler messages that
    KernelBench replaced with "cannot open shared object file".
    """
    if attempt.correct:
        return "ok", "correct"
    if attempt.attribution in _KEEP_ATTRIBUTION or attempt.error_label == "parse_failure":
        return attempt.error_label or "unknown", attempt.attribution
    text = attempt.error or ""
    if attempt.compiled:
        compiled, label = True, classify_runtime(text, values_differed=not text.strip())
    else:
        compiled, label = classify_failure(text)
    if label is CompileError.OUTPUT_LOST and build_errors:
        lines = build_errors.get((rec.task_uid, rec.arm, rec.sample_idx, attempt.round))
        if lines:
            label = classify_compile("\n".join(lines))
    name = label.value
    if name == "unknown" and attempt.error_label not in ("", "unknown"):
        name = attempt.error_label
    if compiled:
        return name, "model_error"
    return name, "toolchain_failure" if label is CompileError.TOOLCHAIN else "compile_failure"


def table_retrieval_control(results_by_arm: dict[str, list[TimedResult]],
                            level: int | None = None) -> str:
    need = {"base", "rag", "rand"}
    missing = need - set(results_by_arm)
    if missing:
        return f"(needs arms {sorted(need)}; missing {sorted(missing)})"

    def correctness(arm: str) -> float:
        rows = fast_p(results_by_arm[arm], thresholds=(0.0,), level=level)
        return rows[0].pass_at_1 if rows else 0.0

    base, rag, rand = correctness("base"), correctness("rag"), correctness("rand")
    rows = fast_p(results_by_arm["base"], thresholds=(0.0,), level=level)
    n = rows[0].n_tasks if rows else 0

    lines = [
        f"{'arm':<10}{'correctness':>13}{'vs base':>10}",
        "-" * 33,
        f"{'base':<10}{base:>12.1%}{'':>10}",
        f"{'rand':<10}{rand:>12.1%}{rand - base:>+10.1%}",
        f"{'rag':<10}{rag:>12.1%}{rag - base:>+10.1%}",
        "",
    ]

    gap = rag - rand
    lines.append(f"relevant minus random: {gap:+.1%}")
    if n:
        lines.append(f"({n} tasks, so one task is {1 / n:.1%}: a gap of one or two "
                     "tasks is within noise.)")
    if abs(gap) < 0.05 and max(rag, rand) - base < 0.05:
        lines.append(
            "Neither relevant nor random context beat the baseline: retrieval gave "
            "no measurable gain on these tasks."
        )
    elif abs(gap) < 0.05:
        lines.append(
            "READ THIS: random context performs like relevant context. The gain "
            "over baseline is explained by having more context at all, not by "
            "retrieval. The paper's central claim does not survive this control."
        )
    elif gap > 0:
        lines.append("Relevance beats random context: the retrieval claim holds here.")
    else:
        lines.append("Random beats relevant retrieval -- check the query construction.")
    return "\n".join(lines)

def error_profile(gen_dir: Path | None = None,
                  level: int | None = None, build_errors=None) -> dict[str, Counter]:
    gen_dir = gen_dir or GENERATIONS_DIR
    out: dict[str, Counter] = {}
    for path in sorted(gen_dir.glob("*.jsonl")):
        counts: Counter = Counter()
        for rec in load_records(path):
            if level is not None and rec.level != level:
                continue
            final = rec.attempts[-1] if rec.attempts else None
            if final is None:
                continue
            counts[relabel(rec, final, build_errors)[0]] += 1
        if counts:
            out[path.stem] = counts
    return out

def table_error_profile(profiles: dict[str, Counter]) -> str:
    if not profiles:
        return "(no generations found)"

    arms = _order(profiles)
    labels = sorted({lbl for c in profiles.values() for lbl in c}
                    - {"ok"}, key=lambda l: -sum(c[l] for c in profiles.values()))

    head = f"{'label':<26}" + "".join(f"{a:>10}" for a in arms)
    lines = [head, "-" * len(head)]
    for lbl in labels:
        cells = []
        for a in arms:
            total = sum(profiles[a].values()) or 1
            cells.append(f"{profiles[a][lbl] / total:>9.1%} ")
        lines.append(f"{lbl:<26}" + "".join(cells))

    lines.append("")
    if "unknown_hip_api" in labels and {"base", "rag"} <= set(arms):
        b = profiles["base"]["unknown_hip_api"] / (sum(profiles["base"].values()) or 1)
        r = profiles["rag"]["unknown_hip_api"] / (sum(profiles["rag"].values()) or 1)
        lines.append(f"unknown_hip_api: base {b:.1%} -> rag {r:.1%} ({r - b:+.1%})")
        if r < b * 0.6:
            lines.append("Retrieval collapses the invented-API bucket, which is "
                         "the mechanism documentation should fix. Causal story holds.")
        else:
            lines.append("Retrieval did NOT shrink the invented-API bucket. If "
                         "correctness still improved, it improved for some other "
                         "reason -- compare against the random-context arm.")
    return "\n".join(lines)

def attribution_profile(gen_dir: Path | None = None,
                        level: int | None = None, build_errors=None) -> dict[str, Counter]:
    gen_dir = gen_dir or GENERATIONS_DIR
    out: dict[str, Counter] = {}
    for path in sorted(gen_dir.glob("*.jsonl")):
        counts: Counter = Counter()
        for rec in load_records(path):
            if level is not None and rec.level != level:
                continue
            final = rec.attempts[-1] if rec.attempts else None
            if final:
                counts[relabel(rec, final, build_errors)[1] or "unknown"] += 1
        if counts:
            out[path.stem] = counts
    return out

def table_attribution(profiles: dict[str, Counter]) -> str:
    if not profiles:
        return "(no generations found)"

    arms = _order(profiles)
    kinds = ["correct", "compile_failure", "platform_artifact", "model_error", "generation_failure"]

    head = f"{'outcome':<20}" + "".join(f"{a:>10}" for a in arms)
    lines = [head, "-" * len(head)]
    for kind in kinds:
        cells = []
        for a in arms:
            total = sum(profiles[a].values()) or 1
            cells.append(f"{profiles[a][kind] / total:>9.1%} ")
        lines.append(f"{kind:<20}" + "".join(cells))

    lines.append("")
    lines.append("platform_artifact = wrong answers traced to wave-64 assumptions "
                 "inherited from AMD docs.")
    lines.append("These are our hardware, not the model. Counting them as model "
                 "errors would penalise the retrieval arms specifically.")

    wrong = {a: profiles[a]["platform_artifact"] + profiles[a]["model_error"]
             for a in arms}
    if any(wrong.values()):
        worst = max(arms, key=lambda a: profiles[a]["platform_artifact"] / (wrong[a] or 1))
        share = profiles[worst]["platform_artifact"] / (wrong[worst] or 1)
        if share > 0:
            lines.append(f"Highest share: {worst} at {share:.0%} of its wrong answers.")
        else:
            lines.append("No wrong answer in any arm was traced to wave-64 assumptions.")
    return "\n".join(lines)

def table_repair(gen_dir: Path | None = None) -> str:
    gen_dir = gen_dir or GENERATIONS_DIR
    rows = []
    for path in sorted(gen_dir.glob("*.jsonl")):
        recs = load_records(path)
        multi = [r for r in recs if len(r.attempts) > 1]
        if not multi:
            continue
        first = sum(1 for r in recs if r.attempts and r.attempts[0].correct)
        repaired = sum(1 for r in multi
                       if not r.attempts[0].correct and any(a.correct for a in r.attempts))
        rows.append((path.stem, len(recs), first, len(multi), repaired))

    if not rows:
        return "(no arm used repair rounds)"

    lines = [f"{'arm':<10}{'n':>6}{'round 0':>9}{'retried':>9}{'fixed':>7}{'yield':>8}",
             "-" * 49]
    for arm, n, first, tried, fixed in rows:
        lines.append(f"{arm:<10}{n:>6}{first:>9}{tried:>9}{fixed:>7}"
                     f"{(fixed / tried if tried else 0):>8.0%}")
    lines.append("")
    lines.append("yield = share of retried kernels that a single compiler error fixed.")
    return "\n".join(lines)

@dataclass
class Report:
    level: int | None
    sections: list[tuple[str, str]]

    def render(self) -> str:
        out = []
        title = f"RESULTS — level {self.level}" if self.level else "RESULTS — all levels"
        out.append("=" * 72)
        out.append(title)
        out.append("=" * 72)
        for name, body in self.sections:
            out.append("")
            out.append(f"## {name}")
            out.append("")
            out.append(body)
        return "\n".join(out)

def build_report(level: int | None = None,
                 results_dir: Path | None = None,
                 gen_dir: Path | None = None,
                 metric: str = "pass_at_1",
                 build_errors=None) -> Report:
    results_dir = results_dir or RESULTS_DIR
    gen_dir = gen_dir or GENERATIONS_DIR

    results_by_arm: dict[str, list[TimedResult]] = {}
    for path in sorted(results_dir.glob("*.jsonl")):
        try:
            rows = load_results(path)
        except FileNotFoundError:
            continue
        if rows:
            results_by_arm[path.stem] = rows

    sections = [
        ("1. fast_p by arm", table_fast_p(results_by_arm, level, metric=metric)
         if results_by_arm else "(no timed results; run evaluate.py)"),
        ("2. Retrieval vs random context", table_retrieval_control(results_by_arm, level)),
        ("3. Error profile", table_error_profile(error_profile(gen_dir, level, build_errors))),
        ("4. Failure attribution",
         table_attribution(attribution_profile(gen_dir, level, build_errors))),
        ("5. Repair effectiveness", table_repair(gen_dir)),
    ]
    return Report(level=level, sections=sections)

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--levels", default="1")
    ap.add_argument("--metric", default="pass_at_1", choices=["pass_at_1", "best_at_k"])
    ap.add_argument("--out", default=None, help="also write to this file")
    ap.add_argument("--log", default=None,
                    help="run log to recover compiler messages KernelBench dropped")
    args = ap.parse_args()
    build_errors = build_errors_from_log(Path(args.log)) if args.log else None

    profile = detect_profile()
    if not profile.trust_timing:
        print(f"NOTE: {profile.name} timings are untrusted; speedup columns "
              "will be blank. Correctness (p=0) is still valid.\n")

    chunks = []
    for lv in (int(x) for x in args.levels.split(",")):
        text = build_report(level=lv, metric=args.metric, build_errors=build_errors).render()
        print(text)
        print()
        chunks.append(text)

    if args.out:
        Path(args.out).write_text("\n\n".join(chunks), encoding="utf-8")
        print(f"written to {args.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
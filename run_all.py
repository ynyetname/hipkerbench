"""Run the whole experiment on your own GPU machine (e.g. a V100 server).

    python run_all.py --check           # pre-flight checks only, changes nothing
    python run_all.py                   # everything: setup -> report.txt
    python run_all.py --hours 23.5      # stop cleanly before a job time limit

The same 8 stages as kaggle/full_run.py, without the Kaggle parts:

  1. setup          KernelBench, HIP headers, corpus, retrieval index
  2. train_gen      kernels for the TRAIN tasks (data for fine-tuning)
  3. sft_data       turn those into training examples
  4. train          QLoRA fine-tune -> adapter
  5. test_gen       base, rag, rand, repair arms on the TEST tasks
  6. test_gen_sft   sft, rag_sft arms on the TEST tasks, with the adapter
  7. evaluate       time the passing kernels, compute fast_p
  8. report         the final tables -> <data>/report.txt

Every stage skips work that is already done, so running the same command again
resumes where it stopped -- after a crash, a reboot, or a job time limit.

All results stay on one GPU: the data folder remembers which GPU produced it,
and the run refuses to mix in results from a different one.

Install first (once, in your environment):
    pip install torch --index-url https://download.pytorch.org/whl/cu126
    pip install -r requirements.txt
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
KB_URL = "https://github.com/ScalingIntelligence/KernelBench.git"

# CUDA 13 dropped GPUs older than Turing (sm_75). A V100 is sm_70, so it needs
# CUDA 12 for both nvcc and PyTorch.
CUDA13_MIN_ARCH = (7, 5)

TRAIN_HOURS = 2.5      # do not start fine-tuning with less time than this left


# --------------------------------------------------------------------------
# Pre-flight checks (pure functions, tested in tests/test_run_all.py)
# --------------------------------------------------------------------------

def nvcc_major() -> int | None:
    """CUDA major version of the nvcc that will compile the kernels."""
    candidates = [shutil.which("nvcc")]
    for var in ("CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(var):
            candidates.append(str(Path(os.environ[var]) / "bin" / "nvcc"))
    candidates.append("/usr/local/cuda/bin/nvcc")
    for c in candidates:
        if c and Path(c).is_file():
            out = subprocess.run([c, "--version"], capture_output=True, text=True).stdout
            m = re.search(r"release (\d+)\.", out)
            if m:
                return int(m.group(1))
    return None


def cuda_problems(arch: tuple[int, int], torch_cuda: str | None,
                  nvcc: int | None) -> list[str]:
    """Everything wrong with this GPU / PyTorch / nvcc combination."""
    sm = f"sm_{arch[0]}{arch[1]}"
    old_gpu = tuple(arch) < CUDA13_MIN_ARCH
    problems = []

    if torch_cuda is None:
        problems.append(
            "PyTorch is a CPU-only build. Install a CUDA 12 build: "
            "pip install torch --index-url https://download.pytorch.org/whl/cu126")
    elif old_gpu and int(torch_cuda.split(".")[0]) >= 13:
        problems.append(
            f"PyTorch is built for CUDA {torch_cuda}, which does not support this "
            f"GPU ({sm}). Install a CUDA 12 build (cu126 or cu128).")

    if nvcc is None:
        problems.append("nvcc not found. Install CUDA Toolkit 12.x and put it on "
                        "PATH, or set CUDA_HOME.")
    elif old_gpu and nvcc >= 13:
        problems.append(f"nvcc is CUDA {nvcc}, which cannot compile for this GPU "
                        f"({sm}). Use CUDA Toolkit 12.x.")

    if torch_cuda and nvcc and int(torch_cuda.split(".")[0]) != nvcc:
        problems.append(
            f"PyTorch is built for CUDA {torch_cuda} but nvcc is CUDA {nvcc}. "
            "Kernels are compiled by nvcc and loaded into PyTorch, so the major "
            "versions must match.")
    return problems


def claim_data_dir(data: Path, gpu: str) -> str | None:
    """Tie the data folder to one GPU. Returns a problem, or None if fine."""
    info = data / "run_info.json"
    if info.is_file():
        try:
            prev = json.loads(info.read_text(encoding="utf-8")).get("gpu")
        except (json.JSONDecodeError, OSError):
            prev = None
        if prev and prev != gpu:
            return (f"{data} holds results from a {prev}, but this GPU is a {gpu}. "
                    "Results from two GPUs must not be mixed: pass a new --data "
                    "folder, or delete this one to start fresh.")
        return None
    data.mkdir(parents=True, exist_ok=True)
    info.write_text(json.dumps({"gpu": gpu, "started": time.strftime("%Y-%m-%d %H:%M")},
                               indent=2), encoding="utf-8")
    return None


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------

class Stop(Exception):
    """Stop starting new stages this session (time budget), not a failure."""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the whole experiment on this machine.")
    ap.add_argument("--levels", default="1", help="KernelBench levels, e.g. 1 or 1,2")
    ap.add_argument("--k", type=int, default=3, help="samples per task, train split")
    ap.add_argument("--k-test", type=int, default=3,
                    help="samples per task, test split (1 = about a third of the time)")
    ap.add_argument("--data", default=None,
                    help="results folder (default: $HIPKB_DATA, else ./data)")
    ap.add_argument("--kernelbench", default=None,
                    help="KernelBench checkout (default: ./KernelBench, cloned if missing)")
    ap.add_argument("--hours", type=float, default=None,
                    help="stop cleanly after this many hours (e.g. a job time limit)")
    ap.add_argument("--check", action="store_true", help="only run the pre-flight checks")
    args = ap.parse_args(argv)

    start = time.time()
    deadline = start + args.hours * 3600 if args.hours else None
    data = Path(args.data or os.environ.get("HIPKB_DATA") or REPO / "data").resolve()
    kb = Path(args.kernelbench or os.environ.get("HIPKB_KERNELBENCH")
              or REPO / "KernelBench").resolve()
    adapter = data / "sft" / "run" / "adapter"
    report = data / "report.txt"
    py = sys.executable

    env = os.environ.copy()
    env["HIPKB_DATA"] = str(data)
    env["HIPKB_KERNELBENCH"] = str(kb)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(kb / "src"), env.get("PYTHONPATH", "")) if p)
    if deadline:
        env["HIPKB_DEADLINE"] = str(deadline)
    else:
        env.pop("HIPKB_DEADLINE", None)

    def hours_left() -> float:
        return float("inf") if deadline is None else (deadline - time.time()) / 3600

    def sh(*cmd: str) -> None:
        print(f"\n$ {' '.join(cmd)}", flush=True)
        r = subprocess.run(list(cmd), cwd=REPO, env=env)
        if r.returncode:
            raise SystemExit(f"\nFAILED ({r.returncode}): {' '.join(cmd)}\n"
                             "Fix the error above, then run the same command again: "
                             "finished work is kept.")
        if deadline and time.time() > deadline:
            raise Stop()

    def stage(name: str, min_hours: float = 0.25) -> None:
        left = hours_left()
        note = "" if deadline is None else f"   ({left:.1f} h left this session)"
        print("\n" + "=" * 72 + f"\n{name}{note}\n" + "=" * 72, flush=True)
        if left < min_hours:
            raise Stop()

    # --- pre-flight -----------------------------------------------------------
    print("pre-flight checks")
    try:
        import torch
    except ImportError:
        raise SystemExit("PyTorch is not installed. See the install lines at the top "
                         "of run_all.py.")
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU visible to PyTorch.")
    arch = torch.cuda.get_device_capability(0)
    gpu = torch.cuda.get_device_name(0)
    nvcc = nvcc_major()
    print(f"  GPU     : {gpu} (sm_{arch[0]}{arch[1]}), {torch.cuda.device_count()} visible")
    print(f"  PyTorch : {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"  nvcc    : CUDA {nvcc if nvcc else 'not found'}")
    print(f"  data    : {data}")
    problems = cuda_problems(arch, torch.version.cuda, nvcc)
    if not args.check:
        clash = claim_data_dir(data, gpu)
        if clash:
            problems.append(clash)
    if problems:
        for p in problems:
            print(f"  PROBLEM: {p}")
        raise SystemExit("\nFix the problems above, then run again.")
    print("  ok")
    if args.check:
        return 0

    levels = args.levels
    train_common = ("--levels", levels, "--k", str(args.k))
    test_common = ("--levels", levels, "--k", str(args.k_test))

    try:
        stage("1. setup")
        if not (kb / "KernelBench" / "level1").is_dir():
            sh("git", "clone", "-q", "--depth", "1", KB_URL, str(kb))
        sh(py, "-c", "import kernelbench.eval; print('kernelbench importable')")
        sh(py, "scripts/setup_hip.py")
        sh(py, "config.py")
        if not (data / "corpus" / "chunks.jsonl").is_file():
            sh(py, "corpus.py")
        if not (data / "index" / "reference.npz").is_file():
            sh(py, "retrieval.py")

        stage("2. train_gen: kernels for the training tasks")
        sh(py, "generate.py", "--split", "train", "--arms", "base,repair", *train_common)

        stage("3. sft_data")
        if not (data / "sft" / "train.jsonl").is_file():
            sh(py, "sft_data.py", "--levels", levels)

        stage("4. train: QLoRA fine-tune")
        if not (adapter / "adapter_config.json").is_file():
            if hours_left() < TRAIN_HOURS:
                print(f"Less than {TRAIN_HOURS} h left -- training next session.")
                raise Stop()
            sh(py, "train_sft.py")

        stage("5. test_gen: base, rag, rand, repair")
        sh(py, "generate.py", "--arms", "base,rag,rand,repair", *test_common)

        stage("6. test_gen_sft: sft, rag_sft")
        sh(py, "generate.py", "--arms", "sft,rag_sft", "--adapter", str(adapter),
           *test_common)

        stage("7. evaluate: timing and fast_p")
        sh(py, "evaluate.py", "--levels", levels)

        stage("8. report")
        sh(py, "report.py", "--levels", levels, "--out", str(report))
    except Stop:
        print("\nNOT FINISHED YET -- time budget used. Run the same command again "
              "to continue where it stopped.")
        return 2

    hours = (time.time() - start) / 3600
    print(f"\nALL STAGES DONE in {hours:.1f} h. Final tables ({report}):\n")
    print(report.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

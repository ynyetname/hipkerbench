"""The whole experiment in one Kaggle cell (GPU T4 x2, Internet on).

Run with Save Version -> Save & Run All. If the log ends with NOT FINISHED YET,
add this notebook's output as an input and run again; it resumes where it stopped.
"""

REPO_URL = "https://github.com/ynyetname/hipkerbench.git"
LEVELS = "1"
K = 3                     # samples per task, train split
K_TEST = 3                # samples per task, test split
TIME_BUDGET_HOURS = 11.0  # Kaggle kills sessions at 12 h
HARD_STOP_HOURS = 11.75   # any command still running then is stopped, so the output is saved
KB_COMMIT = "423217d9fda91e0c2d67e4a43bf62f96f6d104f1"

import glob
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

START = time.time()
WORK = Path("/kaggle/working")
REPO = WORK / "hipkerbench"
KB = WORK / "KernelBench"
DATA = WORK / "hipkb-data"
ADAPTER = DATA / "sft" / "run" / "adapter"
REPORT = DATA / "report.txt"
RUN_LOG = WORK / "run.log"   # full output of every command; saved with the notebook output

# Lines from RUN_LOG that are also shown in the notebook log.
SHOW = re.compile(r"\[\d+/\d+\]|resuming|to generate|redoing|hung|time budget|records to process|"
                  r"pass@|^\s*\d+\s+\d+\s+[\d.]+%|split:|train_loss|adapter saved|"
                  r"training examples|failed|Traceback|SystemExit|GPU:|importable")


def follow(pos, stop):
    """Echo the important new lines of RUN_LOG until stop is set."""
    with open(RUN_LOG, "rb") as f:
        f.seek(pos)
        while True:
            raw = f.readline()
            if raw.endswith(b"\n"):
                line = raw.decode("utf-8", errors="replace").rstrip()
                if SHOW.search(line):
                    print(line[:300], flush=True)
                continue
            if stop.is_set():
                return
            f.seek(-len(raw), 1)   # half-written line: read it again later
            time.sleep(2)


def sh(cmd, cwd=None, check=True):
    print(f"\n$ {cmd}", flush=True)
    limit = max(60, HARD_STOP_HOURS * 3600 - (time.time() - START))
    # Output goes to a file, not the notebook: when Kaggle stops reading a
    # command's output, the next print blocks forever (sessions 3 and 4 hung
    # that way after about 6 hours).
    log = open(RUN_LOG, "a", encoding="utf-8")
    log.write(f"\n$ {cmd}\n")
    log.flush()
    stop = threading.Event()
    echo = threading.Thread(target=follow, args=(RUN_LOG.stat().st_size, stop), daemon=True)
    echo.start()
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, start_new_session=True,
                         stdout=log, stderr=subprocess.STDOUT)
    try:
        rc = p.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        rc = -9
        print(f"Out of session time; stopped: {cmd}")
    # Kill whatever the command left running (e.g. a kernel test after a hang),
    # so it cannot hold GPU memory.
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()
    log.close()
    stop.set()
    echo.join(10)
    if rc == -9:
        return rc
    if check and rc:
        raise SystemExit(f"failed ({rc}): {cmd}")
    return rc


def generate(cmd):
    """generate.py exits if a kernel hangs; rerun it so it records that kernel and carries on."""
    for _ in range(5):
        rc = sh(cmd, check=False)
        hung = glob.glob(str(DATA / "generations" / "**" / "*.running"), recursive=True)
        if rc == 0 or rc == -9 or not hung or hours_left() <= 0.25:
            break
        print("A kernel hung; running again, it will be recorded as a failure.")
    if rc and rc != -9 and not hung:
        raise SystemExit(f"failed ({rc}): {cmd}")


def hours_left():
    return TIME_BUDGET_HOURS - (time.time() - START) / 3600


def stage(name):
    print("\n" + "=" * 72 + f"\n{name}   ({hours_left():.1f} h left this session)\n" + "=" * 72,
          flush=True)
    return hours_left() > 0.25


# Resume from the previous session's output, wherever Kaggle mounted it.
if not DATA.exists():
    previous = sorted(glob.glob("/kaggle/input/**/hipkb-data", recursive=True))
    if previous:
        print(f"Resuming from previous session's output: {previous[-1]}")
        shutil.copytree(previous[-1], DATA)

stage("1. setup")

# Kaggle's CUDA 13 does not support GPUs older than Turing (e.g. the P100).
import torch
if not torch.cuda.is_available():
    raise SystemExit("No GPU. Settings -> Accelerator -> GPU T4 x2.")
_cap = torch.cuda.get_device_capability(0)
print(f"GPU: {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}, "
      f"sm_{_cap[0]}{_cap[1]}, torch {torch.__version__} (CUDA {torch.version.cuda})")
if _cap < (7, 5):
    raise SystemExit(f"{torch.cuda.get_device_name(0)} is not supported by Kaggle's CUDA "
                     f"{torch.version.cuda}. Settings -> Accelerator -> GPU T4 x2.")

if REPO.exists():
    sh("git pull --ff-only", cwd=REPO, check=False)
else:
    sh(f"git clone -q {REPO_URL} {REPO}")
os.chdir(REPO)
sys.path.insert(0, str(REPO))

# torch comes preinstalled on Kaggle; never reinstall it.
sh("pip install -q sentence-transformers bitsandbytes peft accelerate "
   "litellm python-dotenv openai")
if not KB.exists():
    sh(f"git clone -q --filter=blob:none https://github.com/ScalingIntelligence/KernelBench.git {KB}")
    sh(f"git -C {KB} checkout -q {KB_COMMIT}")

os.environ["PYTHONUNBUFFERED"] = "1"   # so the log shows progress as it happens
os.environ["HIPKB_KERNELBENCH"] = str(KB)
os.environ["HIPKB_DATA"] = str(DATA)
os.environ["HIPKB_HIP_INCLUDE"] = str(Path.home() / "hip-nvidia" / "include")
os.environ["PYTHONPATH"] = f"{KB / 'src'}:{os.environ.get('PYTHONPATH', '')}"
os.environ["HIPKB_DEADLINE"] = str(START + TIME_BUDGET_HOURS * 3600)

sh('python -c "import kernelbench.eval; print(\'kernelbench importable\')"')
sh("python scripts/setup_hip.py")
sh("python config.py")
if not (DATA / "corpus" / "chunks.jsonl").is_file():
    sh("python corpus.py")
if not (DATA / "index" / "reference.npz").is_file():
    sh("python retrieval.py")

common = f"--levels {LEVELS} --k {K}"
test_common = f"--levels {LEVELS} --k {K_TEST}"

if stage("2. train_gen: kernels for the training tasks"):
    generate(f"python generate.py --split train --arms base,repair {common}")

if stage("3. sft_data") and not (DATA / "sft" / "train.jsonl").is_file():
    sh(f"python sft_data.py --levels {LEVELS}")

if stage("4. train: QLoRA fine-tune") and not (ADAPTER / "adapter_config.json").is_file():
    if hours_left() < 2.5:
        print("Not enough time left this session to train safely -- next session.")
    else:
        if sh("python train_sft.py", check=False):
            print("Training failed; continuing with the other stages, it is retried next session.")

if stage("5. test_gen: base, rag, rand, repair"):
    generate(f"python generate.py --arms base,rag,rand,repair {test_common}")

if stage("6. test_gen_sft: sft, rag_sft") and (ADAPTER / "adapter_config.json").is_file():
    generate(f"python generate.py --arms sft,rag_sft --adapter {ADAPTER} {test_common}")

if stage("7. evaluate: timing and fast_p"):
    sh(f"python evaluate.py --levels {LEVELS}")

if stage("8. report"):
    sh(f"python report.py --levels {LEVELS} --out {REPORT}", check=False)

# Compiled kernels are large; dropping them keeps the saved output small.
shutil.rmtree(DATA / "build", ignore_errors=True)


def done_count(arm, split=""):
    f = DATA / "generations" / split / f"{arm}.jsonl"
    return sum(1 for line in open(f) if line.strip()) if f.is_file() else 0


print("\n" + "=" * 72 + "\nSTATUS\n" + "=" * 72)
for arm in ("base", "repair"):
    print(f"  train  {arm:8} {done_count(arm, 'train'):4} records")
for arm in ("base", "rag", "rand", "repair", "sft", "rag_sft"):
    print(f"  test   {arm:8} {done_count(arm):4} records")
print(f"  adapter trained: {(ADAPTER / 'adapter_config.json').is_file()}")
print(f"  report written:  {REPORT.is_file()}")

finished = (REPORT.is_file() and (ADAPTER / "adapter_config.json").is_file()
            and hours_left() > 0)
if finished:
    print("\nALL STAGES DONE. The final tables are in hipkb-data/report.txt:\n")
    print(REPORT.read_text())
else:
    print("\nNOT FINISHED YET -- add this notebook's output as an input and run again.")

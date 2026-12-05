"""The whole experiment, start to finish, in one Kaggle cell.

Paste into one cell. Settings: Accelerator = GPU T4 x2, Internet = On.

The full run needs ~20-25 GPU hours, more than one 12-hour session. So:

  * Every stage skips work that is already done.
  * Each session stops cleanly before the 12-hour limit (TIME_BUDGET_HOURS).
  * Results are carried between sessions through the notebook's own output.

HOW TO RUN IT
  1. Click "Save Version" -> "Save & Run All (Commit)". It runs in the background,
     up to 12 hours, and saves /kaggle/working as the version's output.
  2. When it finishes, check the log's last lines. If it says ALL STAGES DONE,
     you are finished. Otherwise:
  3. In the notebook: Add Input -> Your Work -> Notebook Output Files -> pick this
     same notebook. Then Save Version again. The run copies the previous output
     back in and continues where it stopped.

THE STAGES
  1. setup          repo, packages, KernelBench, HIP headers, corpus, index
  2. train_gen      model writes kernels for the TRAIN tasks (data for fine-tuning)
  3. sft_data       turn those into training examples
  4. train          QLoRA fine-tune -> adapter
  5. test_gen       base, rag, rand, repair arms on the TEST tasks
  6. test_gen_sft   sft, rag_sft arms on the TEST tasks, with the adapter
  7. evaluate       time the passing kernels, compute fast_p
  8. report         the final tables -> hipkb-data/report.txt
"""

REPO_URL = "https://github.com/ynyetname/hipkerbench.git"
LEVELS = "1"              # Level 1 only: a complete result within ~1 week of quota
K = 3                     # samples per task. K = 1 roughly thirds the GPU time
TIME_BUDGET_HOURS = 11.0  # stop starting new work after this; Kaggle kills at 12

# ---------------------------------------------------------------------------
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

START = time.time()
WORK = Path("/kaggle/working")
REPO = WORK / "hipkerbench"
KB = WORK / "KernelBench"
DATA = WORK / "hipkb-data"
ADAPTER = DATA / "sft" / "run" / "adapter"
REPORT = DATA / "report.txt"


def sh(cmd, cwd=None, check=True):
    print(f"\n$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd)
    if check and r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {cmd}")
    return r.returncode


def hours_left():
    return TIME_BUDGET_HOURS - (time.time() - START) / 3600


def stage(name):
    print("\n" + "=" * 72 + f"\n{name}   ({hours_left():.1f} h left this session)\n" + "=" * 72,
          flush=True)
    return hours_left() > 0.25


# --- carry results over from the previous session ---------------------------
if not DATA.exists():
    previous = sorted(glob.glob("/kaggle/input/*/hipkb-data"))
    if previous:
        print(f"Resuming from previous session's output: {previous[-1]}")
        shutil.copytree(previous[-1], DATA)

# --- 1. setup ----------------------------------------------------------------
stage("1. setup")
if REPO.exists():
    sh("git pull --ff-only", cwd=REPO, check=False)
else:
    sh(f"git clone -q {REPO_URL} {REPO}")
os.chdir(REPO)
sys.path.insert(0, str(REPO))

# torch is preinstalled on Kaggle and matches its CUDA -- never reinstall it.
# litellm / python-dotenv / openai: KernelBench imports them at import time.
sh("pip install -q sentence-transformers bitsandbytes peft accelerate "
   "litellm python-dotenv openai")
if not KB.exists():
    sh(f"git clone -q --depth 1 https://github.com/ScalingIntelligence/KernelBench.git {KB}")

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
K_TEST = 1                # test split: one sample per task (pass@1)
test_common = f"--levels {LEVELS} --k {K_TEST}"

# --- 2. train-split generation -------------------------------------------------
if stage("2. train_gen: kernels for the training tasks"):
    sh(f"python generate.py --split train --arms base,repair {common}")

# --- 3. SFT data ----------------------------------------------------------------
if stage("3. sft_data") and not (DATA / "sft" / "train.jsonl").is_file():
    sh(f"python sft_data.py --levels {LEVELS}")

# --- 4. train -------------------------------------------------------------------
if stage("4. train: QLoRA fine-tune") and not (ADAPTER / "adapter_config.json").is_file():
    if hours_left() < 2.5:
        print("Not enough time left this session to train safely -- next session.")
    else:
        sh("python train_sft.py")

# --- 5. test-split generation, base model ----------------------------------------
if stage("5. test_gen: base, rag, rand, repair"):
    sh(f"python generate.py --arms base,rag,rand,repair {test_common}")

# --- 6. test-split generation, fine-tuned model ------------------------------------
if stage("6. test_gen_sft: sft, rag_sft") and (ADAPTER / "adapter_config.json").is_file():
    sh(f"python generate.py --arms sft,rag_sft --adapter {ADAPTER} {test_common}")

# --- 7. evaluate --------------------------------------------------------------------
if stage("7. evaluate: timing and fast_p"):
    sh(f"python evaluate.py --levels {LEVELS}")

# --- 8. report -----------------------------------------------------------------------
if stage("8. report"):
    sh(f"python report.py --levels {LEVELS} --out {REPORT}", check=False)

# --- tidy up and say where we are ----------------------------------------------------
# Compiled kernels are large and only needed during a session. Dropping them keeps
# the saved output small enough to carry into the next session.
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
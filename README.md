# HipKerBench

Can a small open model write working **HIP GPU kernels**? And if it can't, do the
usual tricks help: giving it documentation, fine-tuning it, or showing it the
compiler error?

This project tests that. It asks **Qwen2.5-Coder-7B-Instruct** to write HIP
kernels for [KernelBench](https://github.com/ScalingIntelligence/KernelBench)
tasks, then compiles each kernel, checks its output against PyTorch and times it.
All of this runs on an ordinary **NVIDIA** GPU through HIP's CUDA backend, so you
don't need any AMD hardware.

> **The short answer (run 4, 24 test tasks):** not yet. Each setup got between 1
> and 3 tasks right. Documentation didn't help, and relevant docs did no better
> than random ones. Fine-tuning came out slightly ahead (3 tasks vs 1), but that is
> within noise. Showing the model its compiler error fixed **0 of 7** kernels.

## Background

The starting point is *Adapting Language Models for Low-Resource GPU Kernel
Programming* (Konidala, Pahlavan & Antony, Stanford CS224N), which asked the same
question on AMD MI350X. I kept their question and tightened the method:

- **The test tasks are truly held out.** Tasks are split 60/40 before anything is
  generated, so the model is never trained on a task it is later tested on.
- **There's a random-document control.** If random docs help as much as relevant
  ones, the gain comes from longer prompts, not from retrieval.
- **Every combination is tested.** Retrieval and fine-tuning are tried alone and
  together, so their effects can be told apart.
- **Failures are labelled automatically.** Every failure is classified from the
  compiler or runtime message, not by hand.
- **The compiler gets a say.** One arm sends the compiler error back to the model
  once. It's a cheap baseline that fine-tuning should beat.
- **AMD-only mistakes are caught.** AMD groups threads in 64s and NVIDIA in 32s. A
  lint flags kernels that assume 64, so a mistake caused by the hardware isn't
  blamed on the model.

## How it works

```mermaid
flowchart LR
    KB["KernelBench level 1<br/>100 tasks"] -->|"60 train"| TR["Generate on train tasks,<br/>then QLoRA fine-tune"]
    KB -->|"40 test"| G["Generate on test tasks<br/>6 arms"]
    TR -->|"adapter"| G
    D["HIP docs + ROCm examples<br/>3,238 chunks"] -->|"retrieval"| G
    G --> E["Compile, check, time<br/>→ report.txt"]
```

The fine-tuning data is built from the training kernels that came out correct,
plus any kernels the compiler loop managed to fix.

HIP is used **header-only**. With `__HIP_PLATFORM_NVIDIA__` defined,
`hip_runtime.h` maps everything onto CUDA, and nvcc compiles the kernel like any
other CUDA code. You don't need to install ROCm.

Here is what happens to each kernel the model writes:

```mermaid
flowchart LR
    P["Prompt<br/>+ docs for some arms"] --> M["Model writes<br/>kernel + wrapper"]
    M --> C{"Compiles?"}
    C -- yes --> R{"Matches<br/>PyTorch?"}
    R -- yes --> T["Timed against<br/>PyTorch"]
    C -- no --> CE["Compile<br/>error label"]
    R -- no --> RE["Runtime<br/>error label"]
    CE -. "repair arm:<br/>one retry" .-> M
```

### The arms

| Arm | Docs | Fine-tuned | Repair | What it tests |
|---|---|---|---|---|
| `base` | none | no | no | the baseline |
| `rag` | relevant | no | no | do docs help? |
| `rand` | **random** | no | no | is it the docs, or just a longer prompt? |
| `sft` | none | yes | no | does fine-tuning help on its own? |
| `rag_sft` | relevant | yes | no | do the two add up? |
| `repair` | relevant | no | 1 round | does the compiler error help? |

The code has a seventh arm, `hint`, which warns the model about 64-thread
groups. It wasn't part of run 4.

## Results

Run 4 ran on Kaggle's T4 GPUs and took about 9 hours. Of the 40 test tasks, 24
fit in the T4's 16 GB of memory. Each arm wrote one kernel per task.

<p align="center"><img src="results/correct_by_arm.svg" alt="Correct tasks per arm: base 1, rand 1, rag 1, sft 3, rag_sft 2, repair 1, out of 24" width="428"></p>

These were the correct kernels, and how fast they ran compared with PyTorch:

| Arm | Correct tasks | Speed-up vs PyTorch |
|---|---|---|
| `base` | P74 | 0.96× |
| `rand` | P6 | 0.05× |
| `rag` | P78 | 1.08× |
| `sft` | P6, P80, P82 | 0.05×, 1.03×, 1.04× |
| `rag_sft` | P71, P81 | **1.20×**, 1.01× |
| `repair` | P71 | 1.16× |

Most of these are convolutions, and they run at roughly PyTorch's speed. None
reached 1.5×.

**Why kernels failed.** Across all six arms the model wrote 144 kernels, and 135
of them failed. About half failed to compile, and the other half failed at run
time:

| Cause | Count |
|---|---|
| Python wrapper wrong (the kernel compiled, but the code calling it broke) | 38 |
| Undefined variable or function | 32 |
| Made-up thread index, e.g. `blockIdx.w` | 20 |
| Illegal memory access | 12 |
| Syntax error, or a reply that couldn't be parsed | 9 |
| Invalid launch argument | 8 |
| Other (wrong numbers, binding errors, shapes, memory) | 16 |

Not one kernel used a HIP function that doesn't exist, and none went wrong
because of the 64-vs-32 thread difference. The model was tripping over basic C++
and glue code, not missing HIP knowledge, which explains why the documentation
didn't help.

> **About `results/report_v4_kaggle.txt`.** This is the raw report from Kaggle. It
> was written before the failure labels were fixed, so most failures show up as
> `unknown`, and its note on retrieval is wrong. The numbers above come from the
> same data, re-labelled with the current code:
> `HIPKB_DATA=<data dir> python report.py --levels 1 --log <kaggle log> --out report.txt`

## Running it

### On Kaggle (easiest)

1. Create a notebook with **GPU T4 x2** and **Internet on**.
2. Paste [`kaggle/full_run.py`](kaggle/full_run.py) into one cell.
3. Click **Save Version → Save & Run All**.

That runs everything, from setup to the final report. It stops itself at 11 hours
so Kaggle doesn't kill it at 12. If the log ends with `NOT FINISHED YET`, add the
notebook's output as an input and save a new version, and it picks up where it
left off. When you see `ALL STAGES DONE`, the report is at `hipkb-data/report.txt`.
The notebook log shows only progress lines; the full output of every command is
in `run.log` in the notebook's output.

### On your own NVIDIA machine

```bash
git clone https://github.com/ynyetname/hipkerbench.git && cd hipkerbench
git clone https://github.com/ScalingIntelligence/KernelBench.git
pip install torch --index-url https://download.pytorch.org/whl/cu126   # match your nvcc
pip install -r requirements.txt

python run_all.py --check    # checks GPU, PyTorch and nvcc; changes nothing
python run_all.py            # runs everything -> data/report.txt
```

If it gets interrupted, run the same command again and it resumes. On a cluster
with a job time limit, set `--hours` a little below the limit. Older GPUs such as
the V100 need CUDA 12, because CUDA 13 no longer supports them.
`scripts/setup_hip.py` picks the matching HIP headers for you: `rocm-7.0.2` for
CUDA 12 and `rocm-7.2.4` for CUDA 13.

### Tests (no GPU needed)

```bash
pip install -r requirements.txt
python -m pytest tests/ -q    # about 220 tests, under a minute
```

## Settings

| | |
|---|---|
| Model | Qwen2.5-Coder-7B-Instruct, temperature 0.7, up to 1,536 new tokens |
| Retrieval | BAAI/bge-large-en-v1.5; 7 reference chunks + 3 example chunks |
| Fine-tuning | QLoRA, r 16, alpha 32, lr 2e-4, 3 epochs, gradient accumulation 4, max length 2,048 (run 4 used 1 epoch and accumulation 16) |
| Correctness | 5 random inputs, atol and rtol 1e-2 |
| Timing | 100 runs with CUDA events; fast_p at 0, 0.5, 0.8, 1, 1.5, 2× |

Every setting lives in [`config.py`](config.py).

## What's where

```
config.py      paths, hardware profiles, all settings
tasks.py       KernelBench loading and the train/test split
corpus.py      fetches and chunks the HIP docs and ROCm examples
retrieval.py   embedding search, plus the random-chunk control
prompts.py     the prompt for each arm, and parsing the model's reply
generate.py    generation with compiler repair; resumable
kbench.py      compiles and runs a HIP kernel through KernelBench
lint.py        flags AMD-only assumptions (64-thread groups)
errors.py      compile and runtime failure labels
capacity.py    skips tasks too big for the GPU's memory
evaluate.py    timing and fast_p
sft_data.py    builds the fine-tuning set
train_sft.py   QLoRA training
report.py      the final tables
run_all.py     every stage, on your own GPU machine

kaggle/        full_run.py: the whole experiment in one Kaggle cell
scripts/       HIP header setup and a smoke test
tests/         tests that run without a GPU
results/       run 4 report and chart
```

## Limitations

- **The sample is small.** With 24 test tasks and one try each, one task is 4.2%.
  A difference of one or two tasks between arms could easily be luck.
- **The fine-tuning was weak.** Only 10 training examples made it through
  filtering, which adds up to a single training step. And since repair fixed
  nothing, there were no repaired kernels to learn from.
- **This is NVIDIA, not AMD.** Speed-ups are measured on a T4, so they can't be
  compared with the original paper's MI350X numbers. Results on real AMD hardware
  could differ. The lint estimates that gap but doesn't measure it.
- **16 of the 40 test tasks were skipped,** because they need more than the T4's
  16 GB of memory.
- **The versions don't quite match.** The docs come from ROCm 7.0.2, while Kaggle
  compiles against the 7.2.4 headers. The core HIP API is the same in both.

## License

MIT. See [LICENSE](LICENSE).

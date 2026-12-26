# HipKerBench

Can a small open model write working **HIP GPU kernels**? And if it can't, do the
usual tricks help: giving it documentation, fine-tuning it, or showing it the
error and asking again?

This project tests that. It asks **Qwen2.5-Coder-7B-Instruct** to write HIP
kernels for [KernelBench](https://github.com/ScalingIntelligence/KernelBench)
tasks, then compiles each kernel, checks its output against PyTorch and times it.
All of this runs on an ordinary **NVIDIA** GPU through HIP's CUDA backend, so you
don't need any AMD hardware.

> **The short answer (run 5, 24 test tasks, 3 tries each):** only a little.
> Fine-tuning is the one thing that helped: fine-tuning plus docs solved **9 of 24**
> tasks and fine-tuning alone 7, against 6 for the plain model. Docs on their own
> didn't help, and relevant docs did no better than random ones. Showing the model
> its own error fixed **1 of 66** kernels.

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
- **The model gets one retry.** One arm sends the compile or run-time error back to
  the model once. It's a cheap baseline that fine-tuning should beat.
- **AMD-only mistakes are caught.** AMD groups threads in 64s and NVIDIA in 32s. A
  lint flags kernels that assume 64, so a mistake caused by the hardware isn't
  blamed on the model.

## How it works

<p align="center"><img src="images/overview.png" alt="How the experiment works: KernelBench tasks are split into 60 train and 40 test tasks, each arm prompts Qwen2.5-Coder-7B three times per task with retrieved HIP docs and ROCm examples for some arms, every kernel is compiled and checked, correct train kernels are used for QLoRA fine-tuning, and test kernels are timed and reported" width="760"></p>

The fine-tuning data is built from the training kernels that came out correct,
plus any kernels the repair arm managed to fix.

HIP is used **header-only**. With `__HIP_PLATFORM_NVIDIA__` defined,
`hip_runtime.h` maps everything onto CUDA, and nvcc compiles the kernel like any
other CUDA code. You don't need to install ROCm.

Here is what happens to each kernel the model writes:

<p align="center"><img src="images/kernel.png" alt="What happens to each kernel: the prompt is built for the arm, the model writes a HIP kernel, a PyTorch binding and a Python wrapper, the checker compiles it and compares it with PyTorch, failures get an error label and the repair arm gets one more try, and correct kernels are timed" width="760"></p>

### The arms

| Arm | Docs | Fine-tuned | Repair | What it tests |
|---|---|---|---|---|
| `base` | none | no | no | the baseline |
| `rag` | relevant | no | no | do docs help? |
| `rand` | **random** | no | no | is it the docs, or just a longer prompt? |
| `sft` | none | yes | no | does fine-tuning help on its own? |
| `rag_sft` | relevant | yes | no | do the two add up? |
| `repair` | relevant | no | 1 round | does seeing the error help? |

The code has a seventh arm, `hint`, which warns the model about 64-thread
groups. It wasn't run.

## Results

Run 5 ran on Kaggle's T4 GPUs over several sessions. Of the 40 test tasks, 24
fit in the T4's 16 GB of memory. Each arm wrote three kernels per task, 72 in all.

<p align="center"><img src="results/correct_by_arm.png" alt="Test tasks solved per arm, out of 24: base 6, rand 3, rag 4, sft 7, rag_sft 9, repair 4" width="560"></p>

| Arm | Tasks solved (of 24) | Correct kernels (of 72) | Fastest vs PyTorch | Which tasks |
|---|---|---|---|---|
| `base` | 6 | 7 | 1.23× | P6, P15, P55, P62, P67, P74 |
| `rand` | 3 | 5 | 1.09× | P6, P71, P85 |
| `rag` | 4 | 4 | 1.16× | P62, P67, P73, P78 |
| `sft` | 7 | 9 | **1.26×** | P6, P55, P62, P67, P71, P73, P74 |
| `rag_sft` | **9** | **13** | 1.21× | P6, P15, P55, P61, P62, P64, P67, P79, P86 |
| `repair` | 4 | 4 | 1.15× | P71, P73, P74, P82 |

Fine-tuning is the only change that moved the numbers up. Docs alone did slightly
worse than no docs, and relevant docs were about as good as random ones (4 tasks
against 3). The repair arm retried 66 kernels (39 compile errors, 27 run-time
errors) and fixed one. Run 4, with one try per task, showed the same pattern:
fine-tuning got 3 tasks and every other arm 1 or 2.

**Speed.** 26 of the 42 correct kernels ran faster than PyTorch, but only just.
The fastest ran at 1.26× (a 2D convolution, P62), and none reached 1.5×. The two
matrix multiplies (P6, P15) ran 6 to 21 times slower than cuBLAS.

**Why kernels failed.** Across all six arms the model wrote 432 kernels, and 390
of them failed:

| Cause | Count |
|---|---|
| Python wrapper wrong (the kernel compiled, but the code calling it broke) | 116 |
| Undefined variable or function | 79 |
| Made-up thread index, e.g. `blockIdx.w` | 49 |
| Wrong numbers or output shape | 32 |
| Mistake binding the kernel to PyTorch | 23 |
| Illegal memory access | 21 |
| Syntax error, or a reply that couldn't be parsed | 17 |
| Invalid launch argument | 13 |
| Other (memory, timeouts, missing headers, unrecognised errors) | 40 |

Only one kernel used a HIP function that doesn't exist, and none went wrong
because of the 64-vs-32 thread difference. The model was tripping over basic C++
and glue code, not missing HIP knowledge, which explains why the documentation
didn't help.

The raw report shows 48 of these as `build_output_lost`. KernelBench drops
compiler errors that contain the word "lock" (as in `BlockSize`), and `base`,
`rag` and `rand` ran before I worked around that. The table above uses the
messages recovered from the Kaggle log, which explain 45 of the 48. The other 3
are counted under Other.

> **About the reports.** The full write-up is
> [`results/final_report_v5.pdf`](results/final_report_v5.pdf).
> `results/report_v5_kaggle.txt` is run 5's raw report from Kaggle, and
> `results/report_v4_kaggle.txt` is run 4's. Run 4's was written before the failure
> labels were fixed, so most failures show up as `unknown`. To rebuild a report
> from a run's data and recover dropped compiler messages:
> `HIPKB_DATA=<data dir> python report.py --levels 1 --log <run.log> --out report.txt`.
> Runs from before `run.log` existed have those messages in the Kaggle notebook log.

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
python -m pytest tests/ -q    # about 230 tests, under a minute
```

## Settings

| | |
|---|---|
| Model | Qwen2.5-Coder-7B-Instruct in 4-bit (NF4), temperature 0.7, up to 1,536 new tokens |
| Samples | 3 per test task and per training task (run 4 used 1 per test task) |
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
generate.py    generation, plus the repair retry; resumable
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
images/        the flowcharts (edit the .excalidraw files at excalidraw.com)
results/       final report (PDF), results chart and the raw run reports
```

## Limitations

- **The sample is small.** With 24 test tasks, one task is 4.2%. The lead of
  fine-tuning plus docs over the plain model is 3 tasks (13 correct kernels
  against 7). Fine-tuning came out ahead in both runs, but that isn't proof.
- **The fine-tuning was weak.** Only 10 training examples made it through
  filtering, which adds up to 9 training steps. More training data is the obvious
  next step.
- **This is NVIDIA, not AMD.** Speed-ups are measured on a T4, so they can't be
  compared with the original paper's MI350X numbers. Results on real AMD hardware
  could differ. The lint estimates that gap but doesn't measure it.
- **16 of the 40 test tasks were skipped,** because they need more than the T4's
  16 GB of memory.
- **The versions don't quite match.** The docs come from ROCm 7.0.2, while Kaggle
  compiles against the 7.2.4 headers. The core HIP API is the same in both.

## License

MIT. See [LICENSE](LICENSE).

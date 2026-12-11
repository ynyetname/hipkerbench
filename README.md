# HipKerBench

Can a small open model write correct **HIP GPU kernels**, and do the usual fixes
(retrieving documentation, fine-tuning, feeding back compiler errors) actually help?

HipKerBench asks **Qwen2.5-Coder-7B-Instruct** to write HIP kernels for
[KernelBench](https://github.com/ScalingIntelligence/KernelBench) tasks. It then
compiles them, checks them against PyTorch and times them, all on an ordinary
**NVIDIA** GPU through HIP's CUDA backend. No AMD hardware is needed.

> **Result (run 4, 24 test tasks).** Very few kernels were correct, from 1 to 3
> tasks per arm. Retrieval gave **no gain** over the baseline, or over random
> documents. Fine-tuning came out slightly ahead (3 tasks vs 1), which is within
> noise at this sample size. Feeding the compiler error back fixed **0 of 7** kernels.

## Background

This project builds on *Adapting Language Models for Low-Resource GPU Kernel
Programming* (Konidala, Pahlavan & Antony, Stanford CS224N), which asked the same
question on AMD MI350X. It keeps the question and changes the method:

- **A held-out test split.** Tasks are split 60/40 before any generation, so no
  training kernel comes from a task used in evaluation.
- **A random-document control.** If random chunks help as much as relevant ones,
  the gain comes from longer context, not from retrieval.
- **A full ablation grid.** Retrieval and fine-tuning are tested alone and together.
- **Automatic failure labels.** Every failure is classified from the compiler or
  runtime message, not by hand.
- **Compiler-in-the-loop repair.** The compiler error is sent back once, as a cheap
  baseline that fine-tuning has to beat.
- **A portability lint.** AMD wavefronts are 64 threads and NVIDIA warps are 32.
  Wrong answers caused by a hard-coded 64 are labelled `platform_artifact`, not
  counted as model errors.

## How it works

```mermaid
flowchart LR
    KB["KernelBench level 1<br/>100 tasks"] --> S["Split 60 / 40<br/>before generation"]
    S -->|60 train| TG["Generate kernels<br/>base + repair, k = 3"]
    TG --> SD["Keep correct kernels<br/>and repair fixes"]
    SD --> FT["QLoRA fine-tune"]
    S -->|40 test| G["Generate kernels<br/>6 arms"]
    FT --> G
    D["HIP docs + ROCm examples<br/>3,238 chunks"] --> R["bge-large retrieval"]
    R --> G
    G --> E["Compile, check, time"]
    E --> REP["report.txt"]
```

HIP is used **header-only**. With `__HIP_PLATFORM_NVIDIA__` defined,
`hip_runtime.h` maps onto CUDA and nvcc compiles the kernel like normal CUDA code,
so ROCm doesn't need to be installed.

Each generated kernel goes through these steps:

```mermaid
flowchart TD
    P["Prompt: PyTorch task<br/>+ retrieved docs (some arms)"] --> M["Model writes a HIP kernel<br/>and its Python wrapper"]
    M --> L["Lint: flag wave-64 assumptions"]
    L --> C{"Compiles?"}
    C -- no --> CE["Compile label<br/>undefined_identifier, bad_thread_index, ..."]
    C -- yes --> R{"Matches PyTorch?<br/>5 trials, tol 1e-2"}
    R -- no --> RE["Runtime label<br/>python_wrapper, illegal_memory_access, ..."]
    R -- yes --> T["Time vs PyTorch<br/>100 trials"]
    CE -. "repair arm: send error back once" .-> M
```

### Arms

| Arm | Retrieval | Fine-tuned | Repair | Question it answers |
|---|---|---|---|---|
| `base` | none | no | no | baseline |
| `rag` | relevant docs | no | no | does retrieval help? |
| `rand` | **random** docs | no | no | is it retrieval, or just more context? |
| `sft` | none | yes | no | does fine-tuning help on its own? |
| `rag_sft` | relevant docs | yes | no | do the two combine? |
| `repair` | relevant docs | no | 1 round | does compiler feedback help? |

There is also a `hint` arm, which warns the model about the 64-thread wavefront.
It wasn't run in run 4.

## Results

Run 4 used Kaggle T4 GPUs and took about 9 hours. Of the 40 test tasks, 24 fit in
the T4's 16 GB of memory. Each arm had one sample per task.

<p align="center"><img src="results/correct_by_arm.svg" alt="Correct tasks per arm: base 1, rand 1, rag 1, sft 3, rag_sft 2, repair 1, out of 24" width="428"></p>

The correct kernels and their speed against PyTorch:

| Arm | Correct tasks | Speed-up vs PyTorch |
|---|---|---|
| `base` | P74 | 0.96× |
| `rand` | P6 | 0.05× |
| `rag` | P78 | 1.08× |
| `sft` | P6, P80, P82 | 0.05×, 1.03×, 1.04× |
| `rag_sft` | P71, P81 | **1.20×**, 1.01× |
| `repair` | P71 | 1.16× |

Most correct kernels are convolutions running at about PyTorch's speed. No
kernel was 1.5× faster than PyTorch.

**Why kernels failed.** All six arms together produced 144 kernels, and 135 of them
failed. Half the failures were at compile time and half at run time:

| Cause | Count |
|---|---|
| Python wrapper wrong (the kernel compiled, but the glue code calling it broke) | 38 |
| Undefined variable or function | 32 |
| Invented thread index, e.g. `blockIdx.w` | 20 |
| Illegal memory access | 12 |
| Syntax error or unparseable reply | 9 |
| Invalid launch argument | 8 |
| Other (wrong numbers, binding errors, shapes, memory) | 16 |

No kernel used an invented HIP API, and no wrong answer was caused by the 64-thread
wavefront. The model's problems were basic C++ and glue-code mistakes, not missing
HIP knowledge. That is why documentation didn't help.

> `results/report_v4_kaggle.txt` is the raw report from Kaggle. It was written before
> the failure labelling was fixed, so most of its failures show as `unknown` and
> its retrieval note is wrong. The numbers above come from regenerating the report
> from the same data with the current code:
> `HIPKB_DATA=<data dir> python report.py --levels 1 --log <kaggle log> --out report.txt`

## Running it

### On Kaggle (recommended)

1. Create a notebook with **GPU T4 x2** and **Internet on**.
2. Paste [`kaggle/full_run.py`](kaggle/full_run.py) into one cell.
3. Click **Save Version → Save & Run All**.

It runs every stage, from setup to the report, and stops cleanly at 11 hours. If
the log ends with `NOT FINISHED YET`, add the notebook's output as an input and
save a new version: it continues where it stopped. `ALL STAGES DONE` means the
report is at `hipkb-data/report.txt`.

### On your own NVIDIA machine

```bash
git clone https://github.com/ynyetname/hipkerbench.git && cd hipkerbench
git clone https://github.com/ScalingIntelligence/KernelBench.git
pip install torch --index-url https://download.pytorch.org/whl/cu126   # match your nvcc
pip install -r requirements.txt

python run_all.py --check    # checks GPU, PyTorch and nvcc; changes nothing
python run_all.py            # all stages -> data/report.txt
```

Running the same command again resumes the run. On a cluster with a job time
limit, pass `--hours` slightly under the limit. GPUs older than Turing (e.g. the
V100) need CUDA 12, because CUDA 13 dropped them. `scripts/setup_hip.py` picks the
matching HIP headers: `rocm-7.0.2` for CUDA 12 and `rocm-7.2.4` for CUDA 13.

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
| Fine-tuning | QLoRA, r 16, alpha 32, lr 2e-4, 1 epoch, max length 2,048 |
| Correctness | 5 random inputs, atol and rtol 1e-2 |
| Timing | 100 runs with CUDA events; fast_p at 0, 0.5, 0.8, 1, 1.5, 2× |

All constants are in [`config.py`](config.py).

## Repository layout

```
config.py      paths, hardware profiles, all settings
tasks.py       KernelBench loading and the train/test split
corpus.py      fetches and chunks the HIP docs and ROCm examples
retrieval.py   embedding search, plus the random-chunk control
prompts.py     prompt for each arm, and parsing the model's reply
generate.py    generation with compiler repair; resumable
kbench.py      compiles and runs a HIP kernel through KernelBench
lint.py        static check for AMD-only assumptions (wave-64)
errors.py      compile and runtime failure labels
capacity.py    skips tasks too big for the GPU's memory
evaluate.py    timing and fast_p
sft_data.py    builds the fine-tuning set
train_sft.py   QLoRA training
report.py      the final tables
run_all.py     every stage on your own GPU machine

kaggle/        full_run.py: the whole experiment in one Kaggle cell
cluster/       Slurm scripts for a V100 cluster
scripts/       HIP header setup and a smoke test
tests/         tests that run without a GPU
results/       run 4 report and chart
```

## Limitations

- **Small sample.** There were 24 test tasks with one sample each, so one task is
  4.2%. A gap of one or two tasks between arms is noise.
- **Weak fine-tuning.** Only 10 training examples survived filtering, which is a
  single optimizer step. Repair fixed nothing, so there were no repair fixes to
  train on.
- **NVIDIA, not AMD.** Speed-ups are relative to a T4 and can't be compared with the
  original paper's MI350X numbers. Correctness on real AMD hardware could differ.
  The lint estimates that gap but doesn't measure it.
- **16 of 40 test tasks were skipped.** They need more memory than the T4's 16 GB.
- **Version gap.** The documentation is pinned to ROCm 7.0.2, while Kaggle compiles
  against the 7.2.4 headers. The core HIP API is the same in both.

## License

MIT. See [LICENSE](LICENSE).

#!/bin/bash
# One-time setup on the PARAM Ganga LOGIN node (it has internet; GPU nodes do not).
#
#   cd /scratch/$USER/hipkerbench/repo
#   mkdir -p ../logs
#   nohup bash cluster/setup.sh > ../logs/setup.log 2>&1 &
#
# Safe to run again: every step skips work that is already done.
# Takes ~30-60 min, mostly downloading the 7B model (~15 GB).
set -uo pipefail
source "$(dirname "$0")/common.sh"

KB_URL=https://github.com/ScalingIntelligence/KernelBench.git
KB_COMMIT=423217d9fda91e0c2d67e4a43bf62f96f6d104f1     # the version used during development

# HIP releases to try with CUDA 11.8, newest first. rocm-7.0.2 is verified with
# CUDA 12; whether it (or an older one) compiles with 11.8 is tested below.
HIP_TAGS="rocm-7.0.2 rocm-6.4.3 rocm-6.3.3 rocm-6.2.4 rocm-6.1.2"

step() { echo; echo "=== $* ==="; }
die()  { echo; echo "SETUP FAILED: $*"; exit 1; }

echo "setup started $(date) on $(hostname)"
echo "workspace: $WS"
[ -f "$SIF" ]            || die "container not found at $SIF"
[ -f "$REPO/run_all.py" ] || die "project code not found at $REPO"

step "1/7 container tools"
# The PyTorch image has no git, and the cluster's own git (1.8) is too old for
# sparse clones. Install a current git into $WS/tools (on PATH after everything
# else, so it only supplies git).
if ! in_container bash -c 'command -v git' > /dev/null; then
    echo "  installing git into $WS/tools (conda-forge, ~1 min)"
    in_container conda create -y -q -p "$WS/tools" -c conda-forge --override-channels git \
        || die "could not install git"
fi
in_container bash -c 'python --version; nvcc --version | tail -1; git --version' \
    || die "python/nvcc/git missing inside the container"

step "2/7 python packages (into $VENV)"
if [ ! -x "$VENV/bin/python" ]; then
    in_container python -m venv --system-site-packages "$VENV" || die "venv"
fi
# Never let pip replace the container's CUDA 11.8 torch.
in_container python -c "import torch; print('torch==' + torch.__version__.split('+')[0])" \
    > "$WS/cache/constraints.txt" || die "torch import"
in_container python -m pip install -q --upgrade pip
in_container python -m pip install -q -c "$WS/cache/constraints.txt" \
    -r requirements.txt ninja huggingface_hub || die "pip install"
in_container python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

step "3/7 KernelBench"
if [ ! -d "$REPO/KernelBench/KernelBench/level1" ]; then
    in_container git clone -q "$KB_URL" "$REPO/KernelBench" || die "clone KernelBench"
    in_container git -C "$REPO/KernelBench" checkout -q "$KB_COMMIT" || die "checkout KernelBench"
fi
PYTHONPATH="$REPO/KernelBench/src" in_container python -c \
    "import kernelbench.eval; print('kernelbench importable')" || die "kernelbench import"

step "4/7 HIP headers that compile with CUDA 11.8"
TEST="$WS/cache/hip_test.cu"
cat > "$TEST" <<'EOF'
#include <hip/hip_runtime.h>
__global__ void twice(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= 2.f;
}
int main() {
    float* d; hipMalloc(&d, 1024 * sizeof(float));
    hipLaunchKernelGGL(twice, dim3(4), dim3(256), 0, 0, d, 1024);
    hipDeviceSynchronize(); hipFree(d); return 0;
}
EOF
compiles() {
    in_container nvcc -D__HIP_PLATFORM_NVIDIA__ -I"$HIPKB_HIP_INCLUDE" -O3 \
        --expt-relaxed-constexpr -std=c++17 -arch=sm_70 \
        -c "$TEST" -o "$WS/cache/hip_test.o" > "$WS/logs/hip_compile_$1.log" 2>&1
}
FOUND=""
if [ -f "$WS/hip_tag" ]; then
    export HIPKB_ROCM_TAG="$(cat "$WS/hip_tag")"
    in_container python scripts/setup_hip.py > /dev/null && compiles "$HIPKB_ROCM_TAG" \
        && FOUND="$HIPKB_ROCM_TAG"
fi
if [ -z "$FOUND" ]; then
    for tag in $HIP_TAGS; do
        echo "  trying $tag"
        export HIPKB_ROCM_TAG="$tag"
        if ! in_container python scripts/setup_hip.py > "$WS/logs/hip_setup_$tag.log" 2>&1; then
            echo "    could not download $tag (see logs/hip_setup_$tag.log)"; continue
        fi
        if compiles "$tag"; then FOUND="$tag"; break; fi
        echo "    does not compile with CUDA 11.8 (see logs/hip_compile_$tag.log)"
    done
fi
[ -n "$FOUND" ] || die "no HIP release compiled with CUDA 11.8 -- send me logs/hip_compile_*.log"
echo "$FOUND" > "$WS/hip_tag"
export HIPKB_ROCM_TAG="$FOUND"
echo "  using $FOUND"

step "5/7 RAG corpus (downloads ROCm docs and examples)"
if [ ! -f "$DATA/corpus/chunks.jsonl" ]; then
    in_container python corpus.py || die "corpus.py"
else
    echo "  already built"
fi

step "6/7 models (Hugging Face, into $HF_HOME)"
in_container python - <<'EOF' || die "model download"
from huggingface_hub import snapshot_download
from config import MODEL, RETRIEVAL
for name in (RETRIEVAL.embed_model, MODEL.base_model):
    print("  downloading", name, flush=True)
    snapshot_download(name)
print("  models ready")
EOF

step "7/7 imports"
in_container python -c "import transformers, peft, accelerate, bitsandbytes, sentence_transformers, datasets; \
print('transformers', transformers.__version__, '| peft', peft.__version__, '| bitsandbytes', bitsandbytes.__version__)" \
    || die "package import"

echo
echo "SETUP COMPLETE $(date)"
echo "Next:  sbatch --export=ALL,HK_MODE=check -t 00:30:00 $REPO/cluster/job.sbatch"

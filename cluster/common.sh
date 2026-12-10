# Shared settings for PARAM Ganga. Everything, caches included, stays inside $WS.

WS="${HK_WS:-/scratch/$USER/hipkerbench}"
REPO="$WS/repo"                       # this project's code
SIF="$WS/containers/pytorch.sif"      # Ubuntu 22.04 + torch 2.7.1 + CUDA 11.8 nvcc
VENV="$WS/venv"                       # extra Python packages, on top of the container's
FAKE_HOME="$WS/home"                  # the container's home folder
DATA="$WS/data"                       # results; report.txt ends up here
LOGS="$WS/logs"

mkdir -p "$FAKE_HOME" "$DATA" "$LOGS" "$WS/cache"

# Only the setuid Singularity 3.4.1 works here (4.0.0 needs user namespaces).
find_singularity() {
    local p=/opt/ohpc/pub/libs/singularity/3.4.1/bin/singularity
    if [ -x "$p" ]; then echo "$p"; return 0; fi
    module load singularity/3.4.1 >/dev/null 2>&1 && command -v singularity && return 0
    return 1
}

SING="$(find_singularity)" || {
    echo "ERROR: Singularity 3.4.1 not found on $(hostname)."
    echo "  ls /opt/ohpc/pub/libs/singularity:"; ls /opt/ohpc/pub/libs/singularity 2>&1
    echo "  user namespaces: $(cat /proc/sys/user/max_user_namespaces 2>/dev/null)"
    exit 1
}

# Passed into the container (Singularity forwards the host environment).
export PYTHONNOUSERSITE=1                       # ignore ~/.local packages
export HF_HOME="$WS/cache/hf"
export PIP_CACHE_DIR="$WS/cache/pip"
export CONDA_PKGS_DIRS="$WS/cache/conda_pkgs"
export XDG_CACHE_HOME="$WS/cache/xdg"
export TORCH_EXTENSIONS_DIR="$WS/cache/torch_extensions"
export TRITON_CACHE_DIR="$WS/cache/triton"
export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST="7.0"               # V100
export HIPKB_DATA="$DATA"
export HIPKB_KERNELBENCH="$REPO/KernelBench"
export HIPKB_HIP_INCLUDE="/home/$USER/hip-nvidia/include"   # inside the container
if [ -f "$WS/hip_tag" ]; then
    export HIPKB_ROCM_TAG="$(cat "$WS/hip_tag")"
fi

# Run a command inside the container. Usage: in_container [--nv] cmd args...
in_container() {
    local nv=""
    if [ "$1" = "--nv" ]; then nv="--nv"; shift; fi
    "$SING" exec $nv \
        --home "$FAKE_HOME:/home/$USER" \
        -B /scratch \
        --pwd "$REPO" \
        "$SIF" \
        bash -c 'export PATH="'"$VENV"'/bin:/usr/local/cuda/bin:$PATH:'"$WS"'/tools/bin"; exec "$@"' _ "$@"
}

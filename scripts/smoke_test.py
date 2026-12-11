"""Check that a HIP kernel compiles and runs on this NVIDIA GPU.

Checks nvcc (and cl.exe on Windows), the HIP headers and the GPU, then builds
a small add+ReLU kernel and compares it with PyTorch. Run it once on a new
machine, after scripts/setup_hip.py:

    python scripts/smoke_test.py
"""
from __future__ import annotations
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def check_toolchain() -> bool:
    """Verify the compilers exist before we spend a minute on a doomed build."""
    ok = True

    if not shutil.which("nvcc"):
        print("FAIL: nvcc not on PATH.")
        print("      Install the CUDA Toolkit, or `conda install -c nvidia cuda-nvcc`.")
        ok = False
    else:
        ver = subprocess.run(["nvcc", "--version"], capture_output=True, text=True)
        line = [l for l in ver.stdout.splitlines() if "release" in l]
        print(f"  nvcc: {line[0].strip() if line else 'found'}")

    # On Windows, torch's load_inline drives MSVC, not gcc. Without cl.exe on
    # PATH nothing compiles no matter how correct the HIP headers are.
    if sys.platform == "win32":
        if not shutil.which("cl"):
            print("FAIL: cl.exe not on PATH.")
            print("      Install Visual Studio Build Tools with the C++ workload,")
            print("      then run this from an 'x64 Native Tools Command Prompt'")
            print("      (activate your conda env inside that prompt).")
            ok = False
        else:
            print("  cl.exe: found")

    return ok


def main() -> int:
    print("Checking toolchain...")
    if not check_toolchain():
        return 1

    import torch
    if not torch.cuda.is_available():
        print("FAIL: torch reports no CUDA GPU.")
        return 1

    from config import HIP_CFLAGS, HIP_INCLUDE, detect_profile

    profile = detect_profile()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", profile.arch)

    header = Path(HIP_INCLUDE) / "hip" / "hip_runtime.h"
    if not header.is_file():
        print(f"FAIL: {header} missing. Run scripts/setup_hip.py.")
        return 1

    print(f"  gpu: {torch.cuda.get_device_name(0)} (sm_{profile.arch.replace('.', '')})")
    print(f"  headers: {HIP_INCLUDE}")
    print(f"  flags: {' '.join(HIP_CFLAGS)}")
    print("\nCompiling a HIP kernel (first run takes a minute)...")

    from torch.utils.cpp_extension import load_inline

    hip_source = r"""
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void add_relu(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = a[i] + b[i]; out[i] = v > 0.f ? v : 0.f; }
}

torch::Tensor add_relu_hip(torch::Tensor a, torch::Tensor b) {
    auto out = torch::empty_like(a);
    int n = a.numel();
    int threads = 256, blocks = (n + threads - 1) / threads;
    hipLaunchKernelGGL(add_relu, dim3(blocks), dim3(threads), 0, 0,
                       a.data_ptr<float>(), b.data_ptr<float>(),
                       out.data_ptr<float>(), n);
    return out;
}
"""

    try:
        mod = load_inline(
            name="hip_smoke",
            cpp_sources="torch::Tensor add_relu_hip(torch::Tensor a, torch::Tensor b);",
            cuda_sources=hip_source,
            functions=["add_relu_hip"],
            extra_cuda_cflags=HIP_CFLAGS,
            verbose=True,
        )
    except Exception as e:
        print("\nFAIL: compilation failed.\n")
        print(str(e)[-3000:])   # tail is where the real error lives
        return 1

    a = torch.randn(4096, device="cuda")
    b = torch.randn(4096, device="cuda")
    got, want = mod.add_relu_hip(a, b), torch.relu(a + b)

    if not torch.allclose(got, want, atol=1e-5):
        print(f"\nFAIL: compiled but wrong results. max diff {(got - want).abs().max()}")
        return 1

    warp = torch.cuda.get_device_properties(0).warp_size
    print("\nPASS - HIP kernel compiled and ran correctly.")
    print(f"  warp size here: {warp}  (AMD wavefronts are 64)")
    print("\nToolchain works.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
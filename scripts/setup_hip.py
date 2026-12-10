"""Set up HIP headers for the NVIDIA backend:  python scripts/setup_hip.py

HIP-on-NVIDIA is header-only, from three repos: ROCm/hip (common headers),
ROCm/hipother (nvidia_detail) and ROCm/clr (amd_detail -- included unguarded by
hip_runtime_api.h, so it must exist even on NVIDIA). hip_version.h ships in no
repo, so it is stubbed. A release tag is cloned, matched to the CUDA version.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

# Verified pairs: rocm-7.0.2 needs CUDA 12, rocm-7.2.4 needs CUDA 13.
# Override with HIPKB_ROCM_TAG.
ROCM_TAG_FOR_CUDA = {12: "rocm-7.0.2", 13: "rocm-7.2.4"}

HIP_ROOT = Path.home() / "hip-nvidia"
INCLUDE = HIP_ROOT / "include"
SRC = HIP_ROOT / "src"
TAG_MARKER = INCLUDE / "hip" / ".rocm_tag"


def find_nvcc() -> str | None:
    import os
    candidates = [shutil.which("nvcc")]
    for var in ("CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(var):
            candidates.append(str(Path(os.environ[var]) / "bin" / "nvcc"))
    candidates.append("/usr/local/cuda/bin/nvcc")
    for c in candidates:
        if c and (Path(c).is_file() or Path(c + ".exe").is_file()):
            return c
    return None


def cuda_major() -> int | None:
    """CUDA major version of the nvcc that will compile the kernels."""
    import re
    nvcc = find_nvcc()
    if nvcc:
        out = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout
        m = re.search(r"release (\d+)\.", out)
        if m:
            return int(m.group(1))
    try:
        import torch
        if torch.version.cuda:
            return int(torch.version.cuda.split(".")[0])
    except Exception:
        pass
    return None


def choose_tag() -> str:
    import os
    if os.environ.get("HIPKB_ROCM_TAG"):
        return os.environ["HIPKB_ROCM_TAG"]
    major = cuda_major()
    if major is None:
        print("  WARNING: could not detect the CUDA version; assuming CUDA 12.")
        return ROCM_TAG_FOR_CUDA[12]
    if major not in ROCM_TAG_FOR_CUDA:
        newest = max(ROCM_TAG_FOR_CUDA)
        print(f"  WARNING: CUDA {major} is untested; using the CUDA {newest} headers.")
        return ROCM_TAG_FOR_CUDA[newest if major > newest else min(ROCM_TAG_FOR_CUDA)]
    return ROCM_TAG_FOR_CUDA[major]


ROCM_TAG = choose_tag()

# (name, url, sparse path, source subpath, destination inside include/hip)
REPOS = [
    ("hip", "https://github.com/ROCm/hip.git",
     "include", "include/hip", None),                       # None = the hip/ dir itself
    ("hipother", "https://github.com/ROCm/hipother.git",
     "hipnv/include", "hipnv/include/hip/nvidia_detail", "nvidia_detail"),
    ("clr", "https://github.com/ROCm/clr.git",
     "hipamd/include", "hipamd/include/hip/amd_detail", "amd_detail"),
]

HIP_VERSION_STUB = """#pragma once
#define HIP_VERSION_MAJOR 6
#define HIP_VERSION_MINOR 4
#define HIP_VERSION_PATCH 0
#define HIP_VERSION_GITHASH "stub"
#define HIP_VERSION_BUILD_ID 0
#define HIP_VERSION_BUILD_NAME "stub"
#define HIP_VERSION (HIP_VERSION_MAJOR*10000000 + HIP_VERSION_MINOR*100000 \\
                     + HIP_VERSION_PATCH)
"""


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("  $", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def clone_sparse(name: str, url: str, sparse_path: str) -> Path:
    dest = SRC / ROCM_TAG / name          # per tag, so switching never reuses a stale clone
    if dest.exists():
        print(f"  {name}: already cloned")
        return dest
    print(f"  {name}: cloning {ROCM_TAG}")
    run(["git", "clone", "--depth", "1", "--branch", ROCM_TAG,
         "--filter=blob:none", "--sparse", url, str(dest)])
    run(["git", "sparse-checkout", "set", sparse_path], cwd=dest)
    return dest


def main() -> int:
    if not shutil.which("git"):
        print("ERROR: git not found on PATH.")
        return 1

    print(f"CUDA {cuda_major() or '?'} detected -> HIP headers {ROCM_TAG}")
    if TAG_MARKER.is_file() and TAG_MARKER.read_text().strip() == ROCM_TAG:
        print(f"Already set up for {ROCM_TAG} at {INCLUDE}")
        return 0

    SRC.mkdir(parents=True, exist_ok=True)
    INCLUDE.mkdir(parents=True, exist_ok=True)

    print("Cloning HIP headers (3 repos)...")
    paths = {name: clone_sparse(name, url, sp) for name, url, sp, _, _ in REPOS}

    print("Assembling include tree...")
    dst_hip = INCLUDE / "hip"
    if dst_hip.exists():
        shutil.rmtree(dst_hip)

    for name, _, _, src_sub, dest_sub in REPOS:
        src = paths[name] / src_sub
        if not src.is_dir():
            print(f"ERROR: expected {src} after sparse checkout of {name}.")
            return 1
        dst = dst_hip if dest_sub is None else dst_hip / dest_sub
        shutil.copytree(src, dst)
        print(f"  {name}: {len(list(dst.rglob('*.h')))} headers -> {dst.name}")

    (dst_hip / "hip_version.h").write_text(HIP_VERSION_STUB)

    required = [
        dst_hip / "hip_runtime.h",
        dst_hip / "hip_version.h",
        dst_hip / "nvidia_detail" / "nvidia_hip_runtime.h",
        dst_hip / "amd_detail" / "amd_hip_runtime_pt_api.h",
    ]
    missing = [p for p in required if not p.exists()]
    if missing:
        print(f"ERROR: assembly incomplete: {[str(p) for p in missing]}")
        return 1

    TAG_MARKER.write_text(ROCM_TAG)
    total = len(list(dst_hip.rglob("*.h")))
    print(f"\nDone. {total} headers at {INCLUDE} ({ROCM_TAG})")
    print("\nSet this so hipkb can find them:")
    if sys.platform == "win32":
        print(f'  setx HIPKB_HIP_INCLUDE "{INCLUDE}"')
        print("  (then open a NEW terminal -- setx does not affect the current one)")
    else:
        print(f'  export HIPKB_HIP_INCLUDE="{INCLUDE}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
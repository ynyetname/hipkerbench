from __future__ import annotations
import re
from enum import Enum

class CompileError(str, Enum):
    UNKNOWN_HIP_API = "unknown_hip_api"        
    BAD_THREAD_INDEX = "bad_thread_index"      # blockIdx.w / 4-D dim3: CUDA grids only have x, y, z
    UNDEFINED_IDENTIFIER = "undefined_identifier"   # a non-hip name the model never declared
    MISSING_INCLUDE = "missing_include"
    HOST_DEVICE_MISUSE = "host_device_misuse"  
    TYPE_MISMATCH = "type_mismatch"
    LAUNCH_SYNTAX = "launch_syntax"            
    TORCH_BINDING = "torch_binding"            
    SYNTAX = "syntax"
    LINK = "link"
    TIMEOUT = "timeout"
    UNKNOWN = "unknown"
    RESOURCE_LIMIT = "resource_limit"          # e.g. more shared memory than the GPU has
    TOOLCHAIN = "toolchain"                    # error inside the HIP/CUDA headers, not the model's code
    OUTPUT_LOST = "build_output_lost"          # the build failed but its compiler message was not kept

class RuntimeError_(str, Enum):
    ILLEGAL_MEMORY = "illegal_memory_access"
    SHAPE_MISMATCH = "shape_mismatch"
    NUMERIC_MISMATCH = "numeric_mismatch"      
    LAUNCH_FAILURE = "launch_failure"
    OOM = "out_of_memory"
    PYTHON_WRAPPER = "python_wrapper"          # the Python glue around the kernel is wrong
    TIMEOUT = "timeout"
    UNKNOWN = "unknown"

_COMPILE_PATTERNS: list[tuple[CompileError, re.Pattern]] = [
    (CompileError.UNKNOWN_HIP_API, re.compile(
        r"identifier\s+[\"']hip\w+[\"']\s+is undefined|"
        r"[\"']hip\w+[\"']\s+was not declared|"
        r"use of undeclared identifier\s+[\"']hip\w+[\"']", re.I)),
    (CompileError.BAD_THREAD_INDEX, re.compile(
        r"class\s+[\"'](?:uint3|dim3)[\"']\s+has no member|"
        r"no instance of constructor\s+[\"']dim3::dim3[\"']", re.I)),
    # Patterns are taken from real nvcc output, not guesses.
    (CompileError.UNDEFINED_IDENTIFIER, re.compile(
        r"identifier\s+[\"'][A-Za-z_]\w*[\"']\s+is undefined|"
        r"use of undeclared identifier|was not declared in this scope", re.I)),
    (CompileError.RESOURCE_LIMIT, re.compile(
        r"uses too much shared data|too much (?:local|shared|constant) data|"
        r"too many resources requested", re.I)),
    (CompileError.MISSING_INCLUDE, re.compile(
        r"(?:fatal error|error):\s*[\"'<]?[\w/\.\-]+[\"'>]?:?\s*No such file", re.I)),
    (CompileError.HOST_DEVICE_MISUSE, re.compile(
        r"calling a __host__ function.*from a __global__|"
        r"cannot be called from a __device__|"
        r"__host__ function.*is not allowed|"
        r"a __device__ variable.*cannot be (?:directly )?(?:read|written)", re.I)),
    (CompileError.LAUNCH_SYNTAX, re.compile(
        r"hipLaunchKernelGGL.*(?:too few|too many|no matching)|"
        r"expected an expression.*<<<|kernel launch.*argument", re.I)),
    (CompileError.TORCH_BINDING, re.compile(
        r"pybind11|PYBIND11_MODULE|torch::jit|TORCH_EXTENSION_NAME|"
        r"no member named\s+[\"']\w+[\"']\s+in\s+[\"']at::Tensor", re.I)),
    (CompileError.TYPE_MISMATCH, re.compile(
        r"no (?:suitable )?conversion|cannot convert|"
        r"incompatible (?:types|operands|argument)|"
        r"expression must have (?:class|pointer|arithmetic|integral)[\w -]* type|"
        r"has no member|is not a member of|"
        r"no matching function for call|argument of type", re.I)),
    (CompileError.LINK, re.compile(
        r"undefined reference to|ld returned|undefined symbol|"
        r"multiple definition of", re.I)),
    (CompileError.TIMEOUT, re.compile(r"\btimed? ?out\b|TimeoutExpired", re.I)),
    (CompileError.SYNTAX, re.compile(
        r"expected\s+[\"'][^\"']+[\"']|"
        r"error: expected|parse error|"
        r"(?:type|namespace) name is not allowed|expected an expression|"
        r"unterminated|too many errors emitted|"
        r"Syntax error in custom generated code|invalid syntax|SyntaxError", re.I)),
    # KernelBench's follow-up message after a failed build; the real one is gone.
    (CompileError.OUTPUT_LOST, re.compile(r"cannot open shared object file", re.I)),
]

_RUNTIME_PATTERNS: list[tuple[RuntimeError_, re.Pattern]] = [
    (RuntimeError_.OOM, re.compile(
        r"out of memory|hipErrorOutOfMemory|CUDA out of memory", re.I)),
    (RuntimeError_.ILLEGAL_MEMORY, re.compile(
        r"illegal memory access|hipErrorIllegalAddress|"
        r"misaligned address|device-side assert", re.I)),
    (RuntimeError_.LAUNCH_FAILURE, re.compile(
        r"launch fail|invalid configuration argument|"
        r"hipErrorLaunchFailure|invalid device function|"
        r"CUDA error: invalid argument|hipErrorInvalidValue", re.I)),
    (RuntimeError_.SHAPE_MISMATCH, re.compile(
        r"size mismatch|shape.*mismatch|must match the size|"
        r"expected .*but got .* at dimension|The size of tensor", re.I)),
    (RuntimeError_.NUMERIC_MISMATCH, re.compile(r"^\s*Output mismatch", re.I | re.M)),
    (RuntimeError_.PYTHON_WRAPPER, re.compile(
        r"object is not callable|name\s+'\w+'\s+is not defined|object has no attribute|"
        r"expected scalar type|attribute\s+'\w+'\s+already exists|"
        r"unexpected keyword argument|positional argument|incompatible function arguments", re.I)),
    (RuntimeError_.TIMEOUT, re.compile(r"\btimed? ?out\b|TimeoutExpired", re.I)),
]


# A compiler diagnostic line: "<path>(<line>): error" (nvcc) or "<path>:<l>:<c>: error" (gcc/clang).
_DIAG = re.compile(r"^(?P<path>.+?)(?:\(\d+\)|:\d+:\d+):\s*(?:fatal\s+)?error", re.M)


def is_toolchain_error(stderr: str) -> bool:
    """True when errors point into the HIP headers (a header/CUDA mismatch, not the model)."""
    for m in _DIAG.finditer(stderr or ""):
        path = m.group("path").replace("\\", "/")
        if "/include/hip/" in path or "/hip/nvidia_detail/" in path or "/hip/amd_detail/" in path:
            return True
    return False


def classify_compile(stderr: str) -> CompileError:
    """Bucket a compiler failure. Empty stderr means it built."""
    if not stderr or not stderr.strip():
        return CompileError.UNKNOWN
    if is_toolchain_error(stderr):
        return CompileError.TOOLCHAIN
    for label, pattern in _COMPILE_PATTERNS:
        if pattern.search(stderr):
            return label
    return CompileError.UNKNOWN

# Text that means the extension never built (as opposed to a built kernel failing at run time).
_BUILD_FAILURE = re.compile(
    r"Error building extension|ninja: build stopped|cannot open shared object file|"
    r"Syntax error in custom generated code|ModelNew not found", re.I)


def classify_failure(text: str) -> tuple[bool, CompileError | RuntimeError_]:
    """(compiled, label) for a failure message from any stage.

    KernelBench reports anything raised while loading ModelNew as a compile
    error, and our own wrapper did the same for any exception. A recognised
    run-time error (an illegal memory access, wrong Python glue, ...) means the
    kernel did build, so it is not a compile failure.
    """
    if not _BUILD_FAILURE.search(text or ""):
        label = classify_runtime(text)
        if label is not RuntimeError_.UNKNOWN:
            return True, label
    return False, classify_compile(text)


def classify_runtime(stderr: str, *, values_differed: bool = False) -> RuntimeError_:
    """Bucket a runtime failure. values_differed=True: ran but numbers out of tolerance."""
    for label, pattern in _RUNTIME_PATTERNS:
        if pattern.search(stderr or ""):
            return label
    if values_differed:
        return RuntimeError_.NUMERIC_MISMATCH
    return RuntimeError_.UNKNOWN

REPAIRABLE_COMPILE = {
    CompileError.BAD_THREAD_INDEX,
    CompileError.UNDEFINED_IDENTIFIER,
    CompileError.RESOURCE_LIMIT,
    CompileError.UNKNOWN_HIP_API,
    CompileError.MISSING_INCLUDE,
    CompileError.HOST_DEVICE_MISUSE,
    CompileError.TYPE_MISMATCH,
    CompileError.LAUNCH_SYNTAX,
    CompileError.SYNTAX,
    CompileError.TORCH_BINDING,
}

REPAIRABLE_RUNTIME = {
    RuntimeError_.ILLEGAL_MEMORY,
    RuntimeError_.SHAPE_MISMATCH,
    RuntimeError_.NUMERIC_MISMATCH,
    RuntimeError_.LAUNCH_FAILURE,
    RuntimeError_.PYTHON_WRAPPER,
}

def is_repairable(label: CompileError | RuntimeError_) -> bool:
    return label in REPAIRABLE_COMPILE or label in REPAIRABLE_RUNTIME

def truncate_for_prompt(stderr: str, max_lines: int = 25) -> str:
    """Keep only the diagnostic lines of compiler output, to fit the repair prompt."""
    lines = [ln for ln in (stderr or "").splitlines() if ln.strip()]
    signal = [ln for ln in lines if re.search(r"\berror\b|\bfatal\b", ln, re.I)]
    chosen = signal if signal else lines
    if len(chosen) <= max_lines:
        return "\n".join(chosen)
    head = chosen[: max_lines - 5]
    tail = chosen[-5:]
    return "\n".join(head + [f"... ({len(chosen) - max_lines} lines omitted) ..."] + tail)
"""Pre-flight checks of run_all.py, the driver for a GPU machine of your own."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_all import claim_data_dir, cuda_problems  # noqa: E402

V100, T4 = (7, 0), (7, 5)


def test_v100_with_cuda_12_is_fine():
    assert cuda_problems(V100, "12.6", 12) == []


def test_v100_rejects_cuda_13_pytorch():
    probs = cuda_problems(V100, "13.0", 12)
    assert any("does not support this GPU (sm_70)" in p for p in probs)


def test_v100_rejects_cuda_13_nvcc():
    probs = cuda_problems(V100, "12.6", 13)
    assert any("cannot compile for this GPU" in p for p in probs)


def test_cuda_13_is_fine_on_a_t4():
    assert cuda_problems(T4, "13.0", 13) == []


def test_cpu_only_pytorch_is_caught():
    assert any("CPU-only" in p for p in cuda_problems(V100, None, 12))


def test_missing_nvcc_is_caught():
    assert any("nvcc not found" in p for p in cuda_problems(V100, "12.6", None))


def test_mismatched_majors_are_caught():
    probs = cuda_problems(T4, "12.8", 13)
    assert any("must match" in p for p in probs)


def test_fresh_data_folder_is_claimed(tmp_path):
    data = tmp_path / "data"
    assert claim_data_dir(data, "Tesla V100-SXM2-32GB") is None
    info = json.loads((data / "run_info.json").read_text())
    assert info["gpu"] == "Tesla V100-SXM2-32GB"


def test_same_gpu_can_resume(tmp_path):
    claim_data_dir(tmp_path, "Tesla V100-SXM2-32GB")
    assert claim_data_dir(tmp_path, "Tesla V100-SXM2-32GB") is None


def test_results_from_another_gpu_are_refused(tmp_path):
    claim_data_dir(tmp_path, "Tesla T4")
    problem = claim_data_dir(tmp_path, "Tesla V100-SXM2-32GB")
    assert problem and "must not be mixed" in problem

"""Quick diagnostics and smoke tests for the project's NVIDIA GPU setup."""

from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = PROJECT_ROOT / ".venv" / (
    "Scripts/python.exe" if os.name == "nt" else "bin/python"
)


def _same_path(left: Path, right: Path) -> bool:
    """Compare paths reliably on both Windows and POSIX."""
    return os.path.normcase(left.resolve()) == os.path.normcase(right.resolve())


def is_project_venv() -> bool:
    """Return whether this script is running with this project's .venv."""
    return VENV_PYTHON.exists() and _same_path(Path(sys.executable), VENV_PYTHON)


def _gib(byte_count: int) -> float:
    return byte_count / (1024**3)


def print_nvml_report() -> None:
    """Print driver and live GPU memory data through NVIDIA NVML."""
    try:
        import pynvml
    except ModuleNotFoundError:
        print("NVML            : nvidia-ml-py is not installed")
        return

    try:
        pynvml.nvmlInit()
        driver = pynvml.nvmlSystemGetDriverVersion()
        print(f"NVIDIA driver   : {driver}")

        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            name = pynvml.nvmlDeviceGetName(handle)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            print(
                f"NVML GPU {index}      : {name} | "
                f"{_gib(memory.used):.2f}/{_gib(memory.total):.2f} GiB used"
            )
    except pynvml.NVMLError as error:
        print(f"NVML            : unable to read GPU information ({error})")
    finally:
        try:
            pynvml.nvmlShutdown()
        except pynvml.NVMLError:
            pass


def run_cuda_smoke_test() -> float:
    """Run a small matrix multiplication on CUDA and return its checksum."""
    import torch

    left = torch.randn((512, 512), device="cuda")
    right = torch.randn((512, 512), device="cuda")
    result = left @ right
    torch.cuda.synchronize()
    return result.sum().item()


def print_gpu_report() -> bool:
    """Print the environment/GPU report and return whether CUDA works."""
    print("=== GeoTrust3D GPU check ===")
    print(f"Python          : {sys.version.split()[0]}")
    print(f"Executable      : {sys.executable}")
    print(f"Project .venv   : {'OK' if is_project_venv() else 'WRONG INTERPRETER'}")

    try:
        import torch
    except ModuleNotFoundError:
        print("PyTorch         : not installed")
        print("Install with: .venv\\Scripts\\python -m pip install -r requirements.txt")
        return False

    print(f"PyTorch         : {torch.__version__}")
    print(f"PyTorch CUDA    : {torch.version.cuda}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    print_nvml_report()

    if not torch.cuda.is_available():
        print("RESULT          : FAIL - PyTorch cannot access the NVIDIA GPU")
        return False

    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        print(
            f"Torch GPU {index}     : {properties.name} | "
            f"{_gib(properties.total_memory):.2f} GiB | "
            f"compute capability {properties.major}.{properties.minor}"
        )

    checksum = run_cuda_smoke_test()
    print(f"CUDA operation  : OK (checksum={checksum:.3f})")
    print("RESULT          : PASS")
    return True


def test_running_in_project_venv() -> None:
    """Pytest check that the intended project interpreter is active."""
    assert is_project_venv(), f"Expected {VENV_PYTHON}, got {sys.executable}"


def test_pytorch_can_use_cuda() -> None:
    """Pytest check that the installed PyTorch build can see CUDA."""
    import torch

    assert torch.version.cuda is not None, "PyTorch CPU-only build is installed"
    assert torch.cuda.is_available(), "PyTorch cannot access an NVIDIA GPU"


def test_cuda_tensor_operation() -> None:
    """Pytest smoke test for a real CUDA tensor operation."""
    checksum = run_cuda_smoke_test()
    assert isinstance(checksum, float)


if __name__ == "__main__":
    raise SystemExit(0 if print_gpu_report() and is_project_venv() else 1)

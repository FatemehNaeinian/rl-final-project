import pytest
import torch

from ppo.model import resolve_device


def test_cpu_device_is_available():
    assert resolve_device("cpu") == "cpu"


@pytest.mark.skipif(torch.cuda.is_available(), reason="Current environment has CUDA; unavailable-device path is not applicable")
def test_requested_cuda_fails_without_silent_cpu_fallback():
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        resolve_device("cuda")

"""Unit tests for training instrumentation, RNG checkpoint state, and numerical instability detection."""

import unittest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.train import (
    capture_rng_state,
    restore_rng_state,
    get_cuda_memory_stats,
    train_one_epoch,
)


class TestTrainingInstrumentation(unittest.TestCase):
    def test_rng_capture_and_restore_roundtrip(self):
        device = torch.device("cpu")
        state = capture_rng_state(device)
        expected = torch.rand(4)
        self.assertTrue(restore_rng_state(state, device))
        actual = torch.rand(4)
        self.assertTrue(torch.allclose(expected, actual))

        # Regression test: torch.load(..., map_location='cuda') moves RNG ByteTensors onto CUDA
        if torch.cuda.is_available():
            cuda_dev = torch.device("cuda")
            cuda_state = capture_rng_state(cuda_dev)
            cuda_state["torch_cpu_rng_state"] = cuda_state["torch_cpu_rng_state"].to(cuda_dev)
            cuda_state["torch_cuda_rng_state_all"] = [s.to(cuda_dev) for s in cuda_state["torch_cuda_rng_state_all"]]
            self.assertTrue(restore_rng_state(cuda_state, cuda_dev))

    def test_get_cuda_memory_stats_cpu_returns_none(self):
        stats = get_cuda_memory_stats(torch.device("cpu"))
        self.assertIsNone(stats["peak_cuda_allocated_mib"])
        self.assertIsNone(stats["peak_cuda_reserved_mib"])
        self.assertIsNone(stats["device_total_memory_mib"])

    def test_train_one_epoch_raises_on_nan_loss(self):
        class NaNModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.ones(1))

            def forward(self, x):
                return x[:, :2, 0, 0] * float("nan") + self.w * 0.0

        model = NaNModel()
        ds = TensorDataset(torch.randn(4, 3, 4, 4), torch.tensor([0, 1, 0, 1]))
        loader = DataLoader(ds, batch_size=2)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        with self.assertRaisesRegex(FloatingPointError, "Non-finite training loss"):
            train_one_epoch(model, loader, nn.CrossEntropyLoss(), opt, scaler, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()

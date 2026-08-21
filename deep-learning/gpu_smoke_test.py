#!/usr/bin/env python3
"""Simple reusable GPU smoke test for PyTorch environments.

Runs three checks:
1. Environment / CUDA wheel inspection
2. Small matrix-multiply benchmark
3. Minimal training loop on GPU

Usage:
    python3 gpu_smoke_test.py
"""

from __future__ import annotations

import sys
import time


def require_torch():
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        import torch.optim as optim  # type: ignore
    except Exception as exc:  # pragma: no cover - diagnostic path
        print(f"Failed to import PyTorch: {exc}", file=sys.stderr)
        print("Activate the correct virtualenv and install torch first.", file=sys.stderr)
        raise SystemExit(1)
    return torch, nn, optim


def print_env_info(torch):
    print("== Environment ==")
    print("python:", sys.executable)
    print("torch:", torch.__version__)
    print("torch cuda build:", torch.version.cuda)
    print("cuda available:", torch.cuda.is_available())
    print("device count:", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("device name:", torch.cuda.get_device_name(0))
        print("device capability:", torch.cuda.get_device_capability(0))
        print("bf16 supported:", torch.cuda.is_bf16_supported())
    print()


def matmul_benchmark(torch):
    if not torch.cuda.is_available():
        print("Skipping matmul benchmark: CUDA not available")
        print()
        return

    device = "cuda"
    print("== Matmul benchmark ==")
    sizes = [1024, 2048, 4096]
    for n in sizes:
        a = torch.randn(n, n, device=device)
        b = torch.randn(n, n, device=device)

        for _ in range(5):
            _ = a @ b
        torch.cuda.synchronize()

        t0 = time.time()
        iters = 10
        for _ in range(iters):
            _ = a @ b
        torch.cuda.synchronize()
        t1 = time.time()

        avg = (t1 - t0) / iters
        print(f"size={n} avg_time={avg:.4f}s")
    print()


def training_smoke_test(torch, nn, optim):
    print("== Training smoke test ==")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("using device:", device)
    if device == "cuda":
        print("gpu:", torch.cuda.get_device_name(0))

    x = torch.randn(2048, 128).to(device)
    y = torch.randn(2048, 1).to(device)

    model = nn.Sequential(
        nn.Linear(128, 256),
        nn.ReLU(),
        nn.Linear(256, 1),
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(5):
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        print(f"epoch {epoch + 1}: loss={loss.item():.4f}")

    with torch.no_grad():
        sample = model(x[:5])
        print("sample output shape:", tuple(sample.shape))
        print("sample device:", sample.device)

    if torch.cuda.is_available():
        print("allocated MB:", round(torch.cuda.memory_allocated() / 1024**2, 2))
        print("reserved MB:", round(torch.cuda.memory_reserved() / 1024**2, 2))
    print()


def main():
    torch, nn, optim = require_torch()
    print_env_info(torch)
    matmul_benchmark(torch)
    training_smoke_test(torch, nn, optim)


if __name__ == "__main__":
    main()

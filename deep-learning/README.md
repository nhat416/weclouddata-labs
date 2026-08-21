# Deep Learning Lab & GPU Smoke Test

This directory provides a foundational workspace for deep learning environments. It includes utilities to verify PyTorch configurations, benchmark matrix operations, and deploy containerized GPU-accelerated tasks to a local development machine or a Kubernetes cluster (e.g., k3s).

---

## Workspace Overview

### Files in this Directory

*   **`gpu_smoke_test.py`**: A robust Python script designed to test PyTorch configurations. It verifies CUDA availability, runs a matrix multiplication benchmark on varying dimensions, and completes a mini neural network training loop to ensure backpropagation works correctly on the target device.
*   **`gpu_smoke_test_k8s.yaml`**: A declarative, self-contained Kubernetes manifest. It packages the python smoke test into a `ConfigMap` and runs it using a `Job` targeting the NVIDIA container runtime.
*   **`pyproject.toml` & `uv.lock`**: Python packaging metadata managed via the ultra-fast `uv` tool.

---

## 1. Running Locally (Direct Host Execution)

### Prerequisites

Ensure you have python `>= 3.11` and an active virtual environment. If you use `uv`, you can prepare the environment instantly:

```bash
# Sync and activate environment using uv
uv sync
source .venv/bin/activate
```

Alternatively, install the core dependencies via pip:

```bash
pip install torch numpy
```

### Execution

Run the script to inspect your local CUDA capabilities and run benchmarks:

```bash
python3 gpu_smoke_test.py
```

*If CUDA is available, it will run the benchmarks on your physical GPU; otherwise, it will default to CPU (or raise warnings if GPU acceleration is expected but missing).*

---

## 2. Deploying onto a Home Lab k3s Cluster

To execute this workload inside a Kubernetes cluster (like k3s) and leverage a physical GPU attached to a worker node (e.g., `reddragon`), follow these steps.

### Step 2.1: Label the GPU Node

The NVIDIA device plugin schedules pods onto nodes labeled specifically for GPU discovery. To label your GPU node:

```bash
kubectl label node <node-name> nvidia.com/gpu.present=true
```

*(For example, `kubectl label node reddragon nvidia.com/gpu.present=true`)*

Verify that the `nvidia-device-plugin` DaemonSet scales up and registers the GPU allocatable resources:

```bash
kubectl get nodes -o custom-columns=NAME:.metadata.name,GPUs:.status.allocatable.nvidia\.com/gpu
```
*Expected output should show `nvidia.com/gpu` is greater than 0.*

### Step 2.2: Apply the Kubernetes Job

We run the benchmark using a Kubernetes `Job` that maps to the `nvidia` RuntimeClass, allowing the container engine (containerd) to inject host GPU drivers into the container.

Deploy the Job:

```bash
kubectl apply -f gpu_smoke_test_k8s.yaml
```

This command provisions:
1.  A `ConfigMap` containing `gpu_smoke_test.py`
2.  A `Job` executing `gpu_smoke_test.py` on a standard PyTorch GPU base image (`pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime`)

### Step 2.3: Monitor & Get Results

Wait for the job to complete successfully:

```bash
kubectl wait --for=condition=complete job/gpu-smoke-test --timeout=5m
```

Retrieve the logs to view the execution output and performance metrics:

```bash
kubectl logs job/gpu-smoke-test
```

### Step 2.4: Clean Up

Once done, clean up the resources from your cluster:

```bash
kubectl delete -f gpu_smoke_test_k8s.yaml
```

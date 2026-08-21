# Deep Learning Lab & GPU Benchmarks

This directory provides a foundational workspace for deep learning environments. It includes utilities to verify PyTorch configurations, benchmark matrix operations, and deploy containerized GPU-accelerated tasks to a local development machine or a Kubernetes cluster (e.g., k3s).

---

## Workspace Overview

### Files in this Directory

*   **`deep_shakespeare_gpt.py`** 🌟: A self-contained **Generative Pretrained Transformer (GPT)** trained from scratch on embedded Shakespeare monologues. It includes a hardware matmul speed benchmark (CPU vs. GPU), outputs random gibberish *before* training, runs a high-performance transformer training loop on the GPU, and then generates Shakespearean text *after* training!
*   **`deep_shakespeare_gpt_k8s.yaml`**: Self-contained Kubernetes Job manifest to deploy and run the Generative GPT model on your k3s cluster.
*   **`gpu_smoke_test.py`**: A robust Python script designed to test PyTorch configurations. It verifies CUDA availability, runs a matrix multiplication benchmark on varying dimensions, and completes a mini neural network training loop to ensure backpropagation works correctly on the target device.
*   **`gpu_smoke_test_k8s.yaml`**: A declarative, self-contained Kubernetes manifest. It packages the python smoke test into a `ConfigMap` and runs it using a `Job` targeting the NVIDIA container runtime.
*   **`pyproject.toml` & `uv.lock`**: Python packaging metadata managed via the ultra-fast `uv` tool.
*   **`setup_env.sh`** 🛠️: An automated system-dependency and virtual environment configuration script tailored specifically for this deep learning workspace.

---

## 1. Running Locally (Direct Host Execution)

When running on a fresh Linux installation, PyTorch's underlying kernel compiler (**Triton**) requires system-level build tools and the Python development headers to compile custom GPU kernels dynamically. If missing, you will run into the classic error: `fatal error: Python.h: No such file or directory`.

### Quick Setup (Automated)

The most robust way to configure your local system (and automatically install missing headers and compilers like `python3-dev` and `gcc`) is to run the automated setup script directly inside this directory:

```bash
# Run the automated setup script
./setup_env.sh
```

The script will automatically detect whether **`uv`** or standard **`pip`** is present and synchronize your dependencies accordingly.

---

### Manual Setup (Step-by-step)

If you prefer to configure the system manually:

#### Step 1: Install system headers and compilers
```bash
# Update repositories
sudo apt-get update

# Install essential compilers and Python headers
sudo apt-get install -y build-essential python3-dev

# Note: If you are running a custom Python version, install its specific header package.
# For example, if you run Python 3.14:
# sudo apt-get install -y python3.14-dev
```

#### Step 2: Establish the Virtual Environment & Dependencies

You can choose your preferred package manager to initialize the environment:

##### Option A: Using `uv` (Recommended & Ultra-Fast)
If you have `uv` installed, setting up the virtual environment and installing PyTorch/NumPy is instantaneous:

```bash
# Create the virtual environment and install dependencies listed in pyproject.toml
uv venv
source .venv/bin/activate
uv sync
```

##### Option B: Using Standard `pip`
If you prefer traditional pip, initialize and upgrade via:

```bash
# Create and activate virtualenv
python3 -m venv .venv
source .venv/bin/activate

# Install requirements
pip install --upgrade pip
pip install torch numpy
```

---

### Execution

With your virtual environment activated, run either of the local applications:

#### Run the Generative GPT Transformer Benchmark:
```bash
python3 deep_shakespeare_gpt.py
```

#### Run the Hardware Smoke Test:
```bash
python3 gpu_smoke_test.py
```

---

## 2. Deploying onto a Home Lab k3s Cluster

To execute these workloads inside a Kubernetes cluster (like k3s) and leverage a physical GPU attached to a worker node (e.g., `reddragon`), follow these steps.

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

We run the benchmarks using a Kubernetes `Job` that maps to the `nvidia` RuntimeClass, allowing the container engine (containerd) to inject host GPU drivers into the container.

#### To Deploy the Shakespeare GPT Transformer:
```bash
kubectl apply -f deep_shakespeare_gpt_k8s.yaml
```

#### To Deploy the Basic GPU Smoke Test:
```bash
kubectl apply -f gpu_smoke_test_k8s.yaml
```

### Step 2.3: Monitor & Get Results

Wait for the job to complete successfully:

```bash
# For Shakespeare GPT
kubectl wait --for=condition=complete job/deep-shakespeare-gpt --timeout=5m

# For Basic Smoke Test
kubectl wait --for=condition=complete job/gpu-smoke-test --timeout=5m
```

Retrieve the logs to view the execution output and performance metrics:

```bash
# For Shakespeare GPT
kubectl logs job/deep-shakespeare-gpt

# For Basic Smoke Test
kubectl logs job/gpu-smoke-test
```

### Step 2.4: Clean Up

Once done, clean up the resources from your cluster:

```bash
# For Shakespeare GPT
kubectl delete -f deep_shakespeare_gpt_k8s.yaml

# For Basic Smoke Test
kubectl delete -f gpu_smoke_test_k8s.yaml
```

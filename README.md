# WeCloudData Labs

Welcome to the **WeCloudData Labs** repository! This repository serves as a centralized hub for laboratory exercises, hands-on project templates, and infrastructure deployment guides for data science, deep learning, and cluster orchestration.

Currently, this repository features environment setups and smoke tests designed for executing high-performance computing workloads.

## Repository Structure

```
.
├── README.md               # Repository overview (this file)
└── deep-learning/          # Deep learning laboratory workspace
    ├── README.md           # Specific guide and instructions for deep learning/GPU tests
    ├── gpu_smoke_test.py   # PyTorch/CUDA benchmark and neural network training script
    ├── gpu_smoke_test_k8s.yaml  # Self-contained Kubernetes Job manifest for GPU workloads
    ├── pyproject.toml      # Dependency declaration and python configuration
    └── uv.lock             # uv package manager lockfile
```

---

## Lab Environments

### [Deep Learning Lab](./deep-learning/)
A hands-on workspace for setting up deep learning models, benchmarking hardware accelerators (NVIDIA GPUs), and orchestrating containerized workloads on Kubernetes clusters (e.g., k3s with the NVIDIA Device Plugin and RuntimeClass).

Refer to the [Deep Learning Workspace README](./deep-learning/README.md) for detailed installation, benchmarking, and Kubernetes orchestration instructions.

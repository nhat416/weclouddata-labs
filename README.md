# WeCloudData Labs

Welcome to the **WeCloudData Labs** repository! This repository serves as a centralized hub for laboratory exercises, hands-on project templates, and infrastructure deployment guides for data science, deep learning, and cluster orchestration.

Currently, this repository features environment setups, benchmarks, and interactive generative AI models (like character-level GPTs) designed for executing high-performance computing workloads.

---

## 🚀 Quick Start (Fresh Environments / Ubuntu)

To ensure that your environment has all the necessary C compilers (`gcc`), Python header files (`Python.h`), and GPU dependencies (crucial for compiling PyTorch/Triton CUDA kernels) for the **Deep Learning Lab**, navigate to its directory and run the automated setup script:

```bash
# 1. Clone the repository and navigate into the deep-learning workspace
cd weclouddata-labs/deep-learning

# 2. Run the environment configuration script
./setup_env.sh
```

This script will:
1. Detect your OS and Python version.
2. Check for compile-time headers (`Python.h`) and compilers (`gcc`).
3. Offer to install any missing dependencies via `apt-get` automatically.
4. Establish a local virtual environment `.venv` and synchronize package dependencies (using `uv` if present, or standard `pip`).

---

## Repository Structure

```
.
├── README.md                 # Repository overview (this file)
└── deep-learning/            # Deep learning laboratory workspace
    ├── README.md             # Specific guide and instructions for deep learning/GPU tests
    ├── setup_env.sh          # Automated system-dependency & venv configuration script
    ├── deep_shakespeare_gpt.py # Mini-GPT Transformer trained from scratch on Shakespeare
    ├── deep_shakespeare_gpt_k8s.yaml # Kubernetes Job manifest for Shakespeare GPT
    ├── gpu_smoke_test.py     # PyTorch/CUDA benchmark and neural network training script
    ├── gpu_smoke_test_k8s.yaml # Self-contained Kubernetes Job manifest for GPU workloads
    ├── pyproject.toml        # Dependency declaration and python configuration
    └── uv.lock               # uv package manager lockfile
```

---

## Lab Environments

### [Deep Learning Lab](./deep-learning/)
A hands-on workspace for setting up deep learning models, benchmarking hardware accelerators (NVIDIA GPUs), and orchestrating containerized workloads on Kubernetes clusters (e.g., k3s with the NVIDIA Device Plugin and RuntimeClass).

Refer to the [Deep Learning Workspace README](./deep-learning/README.md) for detailed installation, benchmarking, and Kubernetes orchestration instructions.

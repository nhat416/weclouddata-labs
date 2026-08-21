#!/usr/bin/env bash
"""
weclouddata-labs Environment Setup Script

This script prepares a fresh Ubuntu/Debian environment for executing deep learning
and PyTorch workloads, ensuring all required C/C++ compilation headers (such as Python.h)
and libraries are present so that PyTorch/Triton GPU compilation works out-of-the-box.
"""

set -e

# Terminal Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BLUE='\033[0;34m'
NC='\033[0;3m' # No Color
BOLD='\033[1m'

echo -e "${BLUE}${BOLD}============================================================${NC}"
echo -e "${BLUE}${BOLD}    🛠️  WECLOUDDATA LABS: ENVIRONMENT CONFIGURATION 🛠️${NC}"
echo -e "${BLUE}${BOLD}============================================================${NC}"

# 1. OS & Distribution Checks
if [ -f /etc/os-release ]; then
    . /etc/os-release
    OS_NAME=$NAME
    OS_ID=$ID
else
    OS_NAME="Unknown"
    OS_ID="unknown"
fi

echo -e "🟢 Detected Operating System: ${BOLD}${OS_NAME}${NC}"

# Check if apt is available (Debian/Ubuntu)
IS_DEBIAN=false
if command -v apt-get &> /dev/null; then
    IS_DEBIAN=true
fi

# 2. Detect Active Python Version
if command -v python3 &> /dev/null; then
    PY_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
    PY_FULL_VER=$(python3 -c "import sys; print(sys.version)")
    echo -e "🟢 Detected Python Version:   ${BOLD}Python ${PY_VER}${NC}"
else
    echo -e "${RED}❌ Error: python3 is not installed or not in PATH.${NC}"
    echo -e "Please install python3 first (e.g., sudo apt install python3)."
    exit 1
fi

# 3. System Dependency Verification (GCC, Python.h headers, CUDA drivers)
DEPS_NEEDED=()

# Check for GCC (Triton needs a compiler)
if ! command -v gcc &> /dev/null; then
    echo -e "${YELLOW}⚠️  Compiler (gcc) is missing. Triton requires a C compiler.${NC}"
    DEPS_NEEDED+=("build-essential")
else
    echo -e "🟢 Compiler:                  ${BOLD}$(gcc --version | head -n 1)${NC}"
fi

# Check for Python.h (Python Development Headers)
# Since Triton dynamically compiles kernels, it looks for python headers in /usr/include/python3.x
PY_INCLUDE_DIR="/usr/include/python${PY_VER}"
PY_H_FILE="${PY_INCLUDE_DIR}/Python.h"

# Also support check for custom/venv include paths
if [ ! -f "$PY_H_FILE" ] && [ ! -f "$(python3 -c "import sysconfig; print(sysconfig.get_path('include') + '/Python.h')")" ]; then
    echo -e "${YELLOW}⚠️  Python headers (Python.h) are missing. Triton compilation will FAIL.${NC}"
    if [ "$PY_VER" == "3.14" ]; then
        DEPS_NEEDED+=("python3.14-dev")
    else
        DEPS_NEEDED+=("python3-dev")
    fi
else
    echo -e "🟢 Python Headers:            ${BOLD}Found Python.h${NC}"
fi

# Check for CUDA runtime driver library (libcuda.so.1)
# Triton links against libcuda.so.1 dynamically.
LIBCUDA_FOUND=false
for path in /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/local/cuda/lib64/libcuda.so.1 /usr/lib/wsl/lib/libcuda.so.1; do
    if [ -f "$path" ]; then
        LIBCUDA_FOUND=true
        break
    fi
done

if [ "$LIBCUDA_FOUND" = false ] && command -v nvidia-smi &> /dev/null; then
    echo -e "${YELLOW}⚠️  libcuda.so.1 was not found in common paths, but nvidia-smi is active.${NC}"
    DEPS_NEEDED+=("libcuda1")
fi

# 4. Install Missing Dependencies
if [ ${#DEPS_NEEDED[@]} -ne 0 ]; then
    echo -e "\n${YELLOW}${BOLD}⚙️  Missing System Packages detected: [${DEPS_NEEDED[*]}]${NC}"
    if [ "$IS_DEBIAN" = true ]; then
        echo -e "We will install them using apt-get. This requires sudo privileges."
        echo -e "Executing command: ${BOLD}sudo apt-get update && sudo apt-get install -y ${DEPS_NEEDED[*]}${NC}"
        
        # Ask user confirmation or run directly in headless scripts
        read -rp "Do you want to run this installation now? (y/n) " yn
        case $yn in
            [Yy]* ) 
                sudo apt-get update
                sudo apt-get install -y "${DEPS_NEEDED[@]}"
                echo -e "${GREEN}✅ System packages successfully installed!${NC}"
                ;;
            * ) 
                echo -e "${RED}⚠️  Installation skipped. Please manually run:${NC}"
                echo -e "  sudo apt-get update && sudo apt-get install -y ${DEPS_NEEDED[*]}"
                echo -e "Without these packages, PyTorch/Triton CUDA compilation will fail."
                ;;
        esac
    else
        echo -e "${RED}❌ Automated installs only supported on Debian/Ubuntu systems.${NC}"
        echo -e "Please manually install equivalent packages on your system: [${DEPS_NEEDED[*]}]"
    fi
else
    echo -e "🟢 ${GREEN}${BOLD}System status check passed! All necessary build dependencies are present.${NC}"
fi

# 5. Virtual Environment Creation & Sync
echo -e "\n${BLUE}${BOLD}🐍 Setting up Python Virtual Environment...${NC}"

# Detect package managers
if command -v uv &> /dev/null; then
    echo -e "🟢 Detected ${BOLD}uv${NC} package manager. Setting up workspace using uv..."
    uv venv
    source .venv/bin/activate
    uv sync
    echo -e "${GREEN}✅ Workspace successfully synchronized using uv!${NC}"
else
    echo -e "🟢 Setting up workspace using standard ${BOLD}venv${NC} & ${BOLD}pip${NC}..."
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    
    # Install dependencies listed in pyproject.toml
    if [ -f "deep-learning/pyproject.toml" ]; then
        echo "Installing deep learning packages from deep-learning/pyproject.toml..."
        pip install "numpy>=2.4.6" "torch>=2.4.0"
    else
        pip install torch numpy
    fi
    echo -e "${GREEN}✅ Workspace successfully synchronized!${NC}"
fi

echo -e "\n${GREEN}${BOLD}============================================================${NC}"
echo -e "${GREEN}${BOLD}    🎉 SETUP COMPLETE! ENVIRONMENT IS READY 🎉${NC}"
echo -e "${GREEN}${BOLD}============================================================${NC}"
echo -e "To start working, run the following commands:"
echo -e "  ${BOLD}source .venv/bin/activate${NC}"
echo -e "  ${BOLD}cd deep-learning${NC}"
echo -e "  ${BOLD}python3 deep_shakespeare_gpt.py${NC}"
echo -e "============================================================\n"

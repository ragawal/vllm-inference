# vLLM Inference Lab

## 1. Overview

There are different inference engines to serve LLM. Each engine produces different speeds and performance results for the same model. We will use a simple **SmolLM-135M** model for this lab. This model is small enough to run on CPU directly. 

We will compare performance for HuggingFace transformer, vLLM and Ollama engines for the same model. HuggingFace is the simplest way to run a model. It is good for local use and when there is only a single user. vLLM provides high throughput and is great to support multiple users as it optimizes VRAM usage through Paged Attention and continuous batching. Ollama inference server runs locally and interact with your python application using HTTP APIs. Ollama is mainly preferred for single users with focus on CPU/RAM optimization. 
 
There are different inference engines to serve LLM. Each engine produces different speeds for the same model. We will be using a simple SmolLM-135M model for this lab. This model is small enough to run on CPU directly. 

We will compare performance for HuggingFace transformer and vLLM. HuggingFace is the simplest way to run a model. It is good for local use and when there is only a single user. vLLM provides high throughput and is great to support multiple users as it optimizes VRAM usage through Paged Attention and continuous batching.
 
This document also describes the minimum and recommended hardware and software requirements for running the vLLM Inference Lab using the **SmolLM-135M** language model.

The lab supports two CPU-based deployment environments:

1. Local system running Ubuntu (WSL2).
2. AWS EC2 virtual machine running Ubuntu Linux.

Both environments use CPU-based PyTorch and the CPU build of vLLM. A dedicated GPU is not required.

---

## 2. Hardware Requirements

### 2.1 Local Laptop – WSL2

| Resource | Minimum | Recommended |
|---|---|---|
| Operating System | Windows 10/11 with WSL2 | Windows 11 with WSL2 |
| Linux Distribution | Ubuntu 22.04 | Ubuntu 24.04 |
| CPU Architecture | x86_64 | x86_64, Intel AVX-512 capable |
| CPU Cores | 2 | 4 or more |
| System RAM | 8 GB | 16 GB or more |
| RAM allocated to WSL2 | 4 GB | 8 GB or more |
| Free Disk Space | 20 GB | 40–50 GB |
| GPU | Not required | Not required |
| Network | Internet access | Broadband internet |

**CPU compatibility:**
- AVX-512 (`avx512f`) is recommended for vLLM CPU execution.
- AVX2 is supported with limited features.
- Verify CPU instruction support using `lscpu`.

**Note:** WSL2 shares the laptop's physical resources with Windows. Ensure sufficient RAM remains available to the Windows host.

### 2.2 AWS EC2 Virtual Machine

| Resource | Minimum | Recommended |
|---|---|---|
| Cloud Provider | AWS | AWS |
| Operating System | Ubuntu Server 22.04 LTS | Ubuntu Server 24.04 LTS |
| Architecture | x86_64 | x86_64 |
| Instance Type | t3.large | m7i.xlarge |
| vCPUs | 2 | 4 |
| RAM | 8 GB | 16 GB |
| EBS Storage | 30 GB gp3 | 50 GB gp3 |
| GPU | Not required | Not required |
| Network | Internet access | Internet access |

**Suggested EC2 instance configurations:**

| Instance | vCPUs | RAM | Usage |
|---|---:|---:|---|
| t3.large | 2 | 8 GB | Basic lab and environment verification |
| m7i.large | 2 | 8 GB | CPU inference experiments |
| m7i.xlarge | 4 | 16 GB | Concurrent inference and performance testing |

**Important:**
- T3 instances are burstable and may experience CPU throttling when CPU credits are exhausted.
- M7i instances are preferable for sustained CPU-intensive inference.
- Verify AVX-512 availability on the selected instance using `lscpu`.
- The minimum configuration is intended for basic experimentation, not production workloads.

---

## 3. Python Environment Requirements

### 3.1 Python Version

| Component | Requirement |
|---|---|
| Python | 3.10 – 3.13 |
| Recommended Python | 3.12+ |
| Package Manager | pip |
| Virtual Environment | Python venv |

Python 3.12 is the recommended common baseline for this lab and the vLLM 0.24.0 CPU wheel.

### 3.2 Required Python Modules

The following Python modules are required.

| Module | Purpose |
|---|---|
| torch | CPU-based tensor operations and model inference |
| transformers | Downloading and loading Hugging Face models |
| vllm | LLM inference engine and model serving |
| gradio | Web-based user interface |
| aiohttp | Asynchronous HTTP communication |
| requests | HTTP client operations |

### 3.3 Recommended Package Versions

| Package | Version |
|---|---|
| Python | 3.12 |
| vLLM | 0.24.0+cpu |
| PyTorch | Compatible CPU build resolved by vLLM |
| Transformers | Compatible version resolved by pip |
| Gradio | Latest compatible version |
| aiohttp | Latest compatible version |
| requests | Latest compatible version |

**Note:** vLLM has tightly coupled PyTorch and other dependencies. Use the official vLLM CPU wheel and let its dependency metadata resolve compatible packages. Avoid independently upgrading PyTorch after installing vLLM.

---

## 4. Model Requirements

**Model:** HuggingFaceTB/SmolLM-135M

| Property | Value |
|---|---|
| Model Provider | Hugging Face |
| Model ID | HuggingFaceTB/SmolLM-135M |
| Architecture | Causal Language Model |
| Parameters | 135 million |
| Inference Backend | PyTorch / vLLM |
| Execution | CPU |
| GPU Requirement | None |

The model is relatively small and suitable for local CPU-based inference experiments.

Internet connectivity is required for the initial model download. Subsequent executions can use the locally cached model files.

---

## 5. Installation Summary

### Step 1: Install system dependencies

```bash
sudo apt update

sudo apt install -y \
    python3 \
    python3-venv \
    python3-pip \
    python3-dev \
    build-essential \
    git \
    curl \
    jq \
    libtcmalloc-minimal4
```

### Step 2: Create a virtual environment


Dowload and unzip the folder in a directory and follow the steps:

mkdir -p ~/smollm-lab
cd ~/smollm-lab

python3 -m venv ./venv-vllm
source ./venv-vllm/bin/activate

### Step 3: Install Python dependencies

Install the CPU version of vLLM 0.24.0 using the official release wheel:

pip install --upgrade pip
pip instrall -r requirements.txt

### Step 4: Verify the environment

python3 verify_environment.py

---

## 6. Recommendation

For learning and experimenting with vLLM and SmolLM-135M:

- Use a laptop with 16 GB RAM and WSL2 for local development.
- Use AWS t3.large for basic cloud environment setup and verification.
- Use AWS m7i.xlarge for sustained inference and concurrent request experiments.

A GPU is not necessary for this lab. CPU-based execution is sufficient to understand model loading, inference, API serving, request batching, and performance monitoring.

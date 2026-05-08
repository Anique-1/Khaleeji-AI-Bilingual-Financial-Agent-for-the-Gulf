#!/bin/bash
# setup_and_train.sh

echo "=================================================="
echo "    Starting remote training sequence             "
echo "=================================================="

# 1. Install ROCm-enabled PyTorch only if needed
if ! python3 -c "import torch; print(torch.__version__)" | grep -q "rocm"; then
    echo "[*] ROCm PyTorch not found or incorrect. Reinstalling..."
    pip uninstall -y torch torchvision torchaudio bitsandbytes --break-system-packages
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.2 --break-system-packages --no-cache-dir
    pip install bitsandbytes --break-system-packages
else
    echo "[+] ROCm PyTorch already installed. Skipping reinstall."
fi

echo "[*] Ensuring additional dependencies (datasets, peft, trl, accelerate) are installed..."
# Clean install to fix broken imports (BloomPreTrainedModel, TrainingArguments)
echo "[*] Cleaning up and force-reinstalling training libraries..."
pip uninstall -y transformers peft accelerate trl --break-system-packages
pip install --no-cache-dir transformers peft accelerate trl datasets --break-system-packages --force-reinstall --ignore-installed --extra-index-url https://download.pytorch.org/whl/rocm6.2

echo "[*] Removing broken torchvision to prevent import crashes..."
pip uninstall -y torchvision --break-system-packages

echo "[*] Final check: Enforcing ROCm PyTorch..."
if ! python3 -c "import torch; print(torch.__version__)" | grep -q "rocm"; then
    echo "[!] PyTorch was overwritten with a non-ROCm version. Fixing..."
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/rocm6.2 --break-system-packages --no-cache-dir --force-reinstall
fi

echo "[*] Running fine_tune.py... (Logging to training.log)"
python3 fine_tune.py | tee /root/gulf_llm_model/training.log
# Use NVIDIA CUDA base for Hugging Face GPU Spaces
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    HF_HOME=/home/user/app/.cache

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create and set working directory
WORKDIR $HOME/app

# Create cache directory and set permissions
RUN mkdir -p $HOME/app/.cache && chmod -R 777 $HOME/app

# Install Python dependencies
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy application code
COPY khaleeji_agent_backend.py .

# Create a non-root user
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

# Expose port 7860 (standard for HF Spaces)
EXPOSE 7860

# Run the application
CMD ["uvicorn", "khaleeji_agent_backend:app", "--host", "0.0.0.0", "--port", "7860"]

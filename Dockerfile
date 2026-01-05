# Wan2.2 Video Generation Server
# Text-to-video and image-to-video generation

FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    ffmpeg \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
RUN pip install --no-cache-dir \
    torch \
    torchvision \
    torchaudio \
    diffusers \
    transformers \
    accelerate \
    safetensors \
    huggingface_hub \
    opencv-python \
    imageio \
    imageio-ffmpeg \
    einops \
    fastapi \
    uvicorn \
    python-multipart \
    aiofiles \
    pillow

# Install flash attention for better performance (optional)
RUN pip install --no-cache-dir flash-attn --no-build-isolation || true

# Copy server code
COPY server.py /app/server.py

# Create directories
RUN mkdir -p /app/models /app/output /app/input

EXPOSE 8200

CMD ["python", "-u", "server.py"]

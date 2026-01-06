# Local Video Generation Server

> Part of the [P16 GPU Server](https://github.com/profzeller/p16-server-setup) ecosystem

Dedicated video generation server using Wan2.1 on a local GPU.

Generates short videos from text prompts or images for social media content (TikTok, Reels, etc.).

## Features

- Text-to-video generation
- Image-to-video (animate an image)
- REST API for easy integration
- Aggressive memory optimization for 16GB GPUs

## Requirements

- NVIDIA GPU with 16GB VRAM (tight fit - all optimizations enabled)
- Ubuntu Server 22.04+ (or any Linux with Docker)
- Docker & Docker Compose
- NVIDIA Driver 525+
- NVIDIA Container Toolkit
- 50GB+ disk space for models

## VRAM Usage

| Model | VRAM | Fits 16GB? |
|-------|------|------------|
| Wan2.2 14B (fp16) | ~20 GB | No |
| Wan2.2 14B (fp8 + offload) | ~12-14 GB | Yes (with limits) |

**Important for 16GB:** This server uses aggressive memory optimization:
- CPU offloading for model components
- VAE slicing and tiling
- Lower resolution (512x512 max recommended)
- Fewer frames per generation

## Quick Start

### 1. Install NVIDIA Container Toolkit

```bash
# Add NVIDIA package repository
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# Install toolkit
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit

# Configure Docker runtime
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### 2. Clone and Setup

```bash
git clone https://github.com/profzeller/local-video-server.git
cd local-video-server

# Create directories
mkdir -p models output input
```

### 3. Start the Server

```bash
docker compose up -d
```

**First start notes:**
- Image build takes ~5-10 minutes
- First request downloads the model (~20GB) from HuggingFace
- Model loading takes ~2-5 minutes

## API Usage

### Health Check

```bash
curl http://localhost:8200/health
```

Response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "cuda_available": true,
  "device": "cuda",
  "vram_used_gb": 18.5,
  "vram_total_gb": 24.0,
  "model": "Wan-AI/Wan2.1-T2V-14B"
}
```

### Text-to-Video

```bash
curl -X POST http://localhost:8200/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A person meditating in a peaceful garden, sunlight streaming through trees",
    "negative_prompt": "low quality, blurry",
    "num_frames": 49,
    "width": 512,
    "height": 512,
    "num_inference_steps": 30,
    "guidance_scale": 7.5,
    "fps": 24
  }'
```

### Save Generated Video

```bash
curl -s -X POST http://localhost:8200/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Ocean waves at sunset, relaxing wellness scene"}' \
  | jq -r '.video_base64' | base64 -d > output.mp4
```

### Image-to-Video

Animate an existing image:

```bash
# First, encode your image to base64
IMAGE_B64=$(base64 -w0 my_image.jpg)

curl -X POST http://localhost:8200/generate-from-image \
  -H "Content-Type: application/json" \
  -d "{
    \"prompt\": \"The person slowly turns their head and smiles\",
    \"image_base64\": \"$IMAGE_B64\",
    \"num_frames\": 49,
    \"num_inference_steps\": 30
  }"
```

### Python Example

```python
import requests
import base64

# Text-to-video
response = requests.post("http://localhost:8200/generate", json={
    "prompt": "A yoga instructor demonstrating a peaceful stretch pose",
    "negative_prompt": "low quality, distorted, blurry",
    "num_frames": 49,  # ~2 seconds at 24fps
    "width": 512,
    "height": 512,
    "num_inference_steps": 30,
    "guidance_scale": 7.5,
    "fps": 24,
})

data = response.json()

# Save the video
with open("output.mp4", "wb") as f:
    f.write(base64.b64decode(data["video_base64"]))

print(f"Generated {data['duration_seconds']:.1f}s video with seed: {data['seed']}")
```

## API Reference

### POST /generate

Generate video from text prompt.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt` | string | required | Text description of the video |
| `negative_prompt` | string | "low quality, blurry, distorted" | What to avoid |
| `num_frames` | int | 49 | Number of frames (~2s at 24fps) |
| `width` | int | 512 | Video width |
| `height` | int | 512 | Video height |
| `num_inference_steps` | int | 30 | Inference steps (quality) |
| `guidance_scale` | float | 7.5 | Prompt adherence |
| `seed` | int | -1 | Random seed (-1 for random) |
| `fps` | int | 24 | Output framerate |

### POST /generate-from-image

Generate video from an image.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt` | string | required | Motion/action description |
| `image_base64` | string | required | Base64-encoded input image |
| `negative_prompt` | string | "low quality, blurry, distorted" | What to avoid |
| `num_frames` | int | 49 | Number of frames |
| `num_inference_steps` | int | 30 | Inference steps |
| `guidance_scale` | float | 7.5 | Prompt adherence |
| `seed` | int | -1 | Random seed |
| `fps` | int | 24 | Output framerate |

### GET /health

Check server status and VRAM usage.

## Video Parameters Guide

### Frame Count & Duration

| Frames | Duration (24fps) | 16GB Safe? |
|--------|------------------|------------|
| 25 | ~1 second | Yes |
| 49 | ~2 seconds | Yes (recommended max) |
| 73 | ~3 seconds | Risky |
| 97 | ~4 seconds | No |

**For 16GB:** Stick to 25-49 frames max.

### Resolution

| Resolution | VRAM Impact | 16GB Safe? |
|------------|-------------|------------|
| 384x384 | Low | Yes |
| 512x512 | Standard | Yes (recommended) |
| 720x480 | +30% VRAM | Risky |
| 1024x576 | +100% VRAM | No |

**For 16GB:** Use 512x512 or smaller.

### Steps & Quality

| Steps | Quality | Time |
|-------|---------|------|
| 15 | Draft | Fast |
| 25 | Good | Medium |
| 30 | High | Slower |
| 50 | Best | Slowest |

## Network Configuration

Access from other machines:
```
http://<server-ip>:8200
```

### Firewall

```bash
sudo ufw allow 8200
```

## Management

```bash
# View logs
docker compose logs -f

# Check VRAM usage
nvidia-smi

# Restart (clears VRAM)
docker compose restart

# Stop
docker compose down

# Rebuild
docker compose build --no-cache
docker compose up -d
```

## Troubleshooting

### Out of memory

- Reduce `num_frames` (try 25 instead of 49)
- Reduce resolution (512x512 → 384x384)
- Reduce `num_inference_steps` (try 20)
- Restart to clear VRAM: `docker compose restart`

### Model download fails

- Check internet connection
- Ensure sufficient disk space (~30GB)
- Try HuggingFace login: `huggingface-cli login`

### Slow generation

- First generation loads model (~2-5 min)
- Subsequent generations are faster
- 2-second video typically takes 1-3 minutes

### Video quality issues

- Increase `num_inference_steps` (30-50)
- Improve prompt with more detail
- Use negative prompts to avoid artifacts

## Generation Time Estimates (16GB GPU with offloading)

| Frames | Steps | Resolution | Time |
|--------|-------|------------|------|
| 25 | 20 | 512x512 | ~60-90s |
| 49 | 25 | 512x512 | ~2-3 min |
| 25 | 30 | 384x384 | ~45-60s |

**Note:** Times are longer than 24GB GPUs due to CPU offloading overhead.

## License

MIT License - Use freely for personal and commercial projects.

## Credits

- [Wan AI](https://github.com/Wan-AI) - Video generation model
- [Diffusers](https://github.com/huggingface/diffusers) - Model inference library

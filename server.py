"""
Wan2.2 Video Generation Server
FastAPI-based HTTP API for text-to-video and image-to-video generation
"""

import base64
import gc
import io
import os
import tempfile
import uuid
from pathlib import Path
from typing import Optional

import imageio
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

app = FastAPI(title="Wan Video Generator", description="Text-to-video and image-to-video API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instance
video_pipeline = None

# Available models (configurable via MODEL_ID env var)
AVAILABLE_MODELS = {
    "wan2.2-t2v": "Wan-AI/Wan2.2-T2V-A14B",      # Text-to-video (latest)
    "wan2.2-i2v": "Wan-AI/Wan2.2-I2V-A14B",      # Image-to-video (latest)
    "wan2.2-5b": "Wan-AI/Wan2.2-TI2V-5B",        # Smaller 5B model (less VRAM)
    "wan2.1-t2v": "Wan-AI/Wan2.1-T2V-14B",       # Legacy
}

# Default to Wan2.2 I2V (image-to-video), can be overridden via MODEL_ID env var
MODEL_ID = os.environ.get("MODEL_ID", "Wan-AI/Wan2.2-I2V-A14B")
OUTPUT_DIR = Path("/app/output")

# Memory optimization settings
ENABLE_CPU_OFFLOAD = os.environ.get("ENABLE_CPU_OFFLOAD", "1") == "1"


def load_model():
    """Load Wan video generation model."""
    global video_pipeline

    if video_pipeline is not None:
        return video_pipeline

    print(f"[Server] Loading model: {MODEL_ID}")

    try:
        from diffusers import DiffusionPipeline

        # Load with bfloat16 for better quality on modern GPUs
        video_pipeline = DiffusionPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
        )

        # Memory optimizations for 16GB VRAM + 128GB RAM
        if ENABLE_CPU_OFFLOAD:
            print("[Server] Enabling CPU offload for 16GB VRAM...")
            video_pipeline.enable_sequential_cpu_offload()
        else:
            video_pipeline.to("cuda")

        # Always enable VAE optimizations
        video_pipeline.enable_vae_slicing()
        video_pipeline.enable_vae_tiling()

        print("[Server] Model loaded successfully")
        return video_pipeline

    except Exception as e:
        print(f"[Server] Failed to load model: {e}")
        import traceback
        traceback.print_exc()
        print("[Server] Will attempt to load on first request")
        return None


class TextToVideoRequest(BaseModel):
    prompt: str
    negative_prompt: str = "low quality, blurry, distorted"
    num_frames: int = 49  # ~2 seconds at 24fps
    width: int = 512
    height: int = 512
    num_inference_steps: int = 30
    guidance_scale: float = 7.5
    seed: int = -1
    fps: int = 24


class ImageToVideoRequest(BaseModel):
    prompt: str
    image_base64: str
    negative_prompt: str = "low quality, blurry, distorted"
    num_frames: int = 49
    num_inference_steps: int = 30
    guidance_scale: float = 7.5
    seed: int = -1
    fps: int = 24


class VideoResponse(BaseModel):
    video_base64: str
    format: str = "mp4"
    num_frames: int
    duration_seconds: float
    width: int
    height: int
    seed: int
    prompt: str


def frames_to_video(frames: list, fps: int = 24) -> bytes:
    """Convert frames to MP4 video."""
    # Create a temporary file
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        temp_path = f.name

    try:
        # Convert frames to numpy arrays if needed
        np_frames = []
        for frame in frames:
            if isinstance(frame, Image.Image):
                np_frames.append(np.array(frame))
            elif isinstance(frame, torch.Tensor):
                # Convert tensor to numpy
                frame_np = frame.cpu().numpy()
                if frame_np.max() <= 1.0:
                    frame_np = (frame_np * 255).astype(np.uint8)
                if len(frame_np.shape) == 3 and frame_np.shape[0] in [1, 3, 4]:
                    frame_np = np.transpose(frame_np, (1, 2, 0))
                np_frames.append(frame_np)
            else:
                np_frames.append(np.array(frame))

        # Write video
        imageio.mimwrite(temp_path, np_frames, fps=fps, codec='libx264', quality=8)

        # Read the video bytes
        with open(temp_path, "rb") as f:
            video_bytes = f.read()

        return video_bytes

    finally:
        # Clean up temp file
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def clear_memory():
    """Clear GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    vram_used = 0
    vram_total = 0

    if torch.cuda.is_available():
        vram_used = torch.cuda.memory_allocated() / 1024**3
        vram_total = torch.cuda.get_device_properties(0).total_memory / 1024**3

    return {
        "status": "healthy",
        "model_loaded": video_pipeline is not None,
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "vram_used_gb": round(vram_used, 2),
        "vram_total_gb": round(vram_total, 2),
        "model": MODEL_ID,
        "cpu_offload": ENABLE_CPU_OFFLOAD,
    }


@app.get("/models")
async def list_models():
    """List available models."""
    return {
        "current_model": MODEL_ID,
        "available_models": AVAILABLE_MODELS,
        "note": "Set MODEL_ID env var to change model (requires container restart)",
    }


@app.post("/generate", response_model=VideoResponse)
async def generate_video(request: TextToVideoRequest):
    """Generate video from text prompt."""

    if not request.prompt:
        raise HTTPException(status_code=400, detail="No prompt provided")

    try:
        pipeline = load_model()

        if pipeline is None:
            raise HTTPException(status_code=503, detail="Model not loaded. Check server logs.")

        # Set seed
        seed = request.seed if request.seed >= 0 else int.from_bytes(os.urandom(4), "big")
        generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu")
        generator.manual_seed(seed)

        print(f"[Server] Generating video: {request.prompt[:50]}...")
        print(f"[Server] Frames: {request.num_frames}, Size: {request.width}x{request.height}")

        # Generate video
        output = pipeline(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            num_frames=request.num_frames,
            height=request.height,
            width=request.width,
            num_inference_steps=request.num_inference_steps,
            guidance_scale=request.guidance_scale,
            generator=generator,
        )

        # Extract frames
        frames = output.frames[0] if hasattr(output, 'frames') else output.images

        # Convert to video
        video_bytes = frames_to_video(frames, request.fps)

        # Clear memory
        clear_memory()

        # Save output
        output_path = OUTPUT_DIR / f"{uuid.uuid4()}.mp4"
        with open(output_path, "wb") as f:
            f.write(video_bytes)

        duration = len(frames) / request.fps

        return VideoResponse(
            video_base64=base64.b64encode(video_bytes).decode("utf-8"),
            format="mp4",
            num_frames=len(frames),
            duration_seconds=duration,
            width=request.width,
            height=request.height,
            seed=seed,
            prompt=request.prompt,
        )

    except Exception as e:
        import traceback
        clear_memory()
        raise HTTPException(status_code=500, detail=f"{str(e)}\n{traceback.format_exc()}")


@app.post("/generate-from-image", response_model=VideoResponse)
async def generate_video_from_image(request: ImageToVideoRequest):
    """Generate video from an image (image-to-video)."""

    if not request.prompt:
        raise HTTPException(status_code=400, detail="No prompt provided")

    if not request.image_base64:
        raise HTTPException(status_code=400, detail="No image provided")

    try:
        pipeline = load_model()

        if pipeline is None:
            raise HTTPException(status_code=503, detail="Model not loaded. Check server logs.")

        # Decode image
        image_data = request.image_base64
        if "," in image_data:
            image_data = image_data.split(",")[1]

        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # Set seed
        seed = request.seed if request.seed >= 0 else int.from_bytes(os.urandom(4), "big")
        generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu")
        generator.manual_seed(seed)

        print(f"[Server] Generating video from image: {request.prompt[:50]}...")

        # Generate video
        output = pipeline(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            image=image,
            num_frames=request.num_frames,
            num_inference_steps=request.num_inference_steps,
            guidance_scale=request.guidance_scale,
            generator=generator,
        )

        # Extract frames
        frames = output.frames[0] if hasattr(output, 'frames') else output.images

        # Convert to video
        video_bytes = frames_to_video(frames, request.fps)

        # Clear memory
        clear_memory()

        # Save output
        output_path = OUTPUT_DIR / f"{uuid.uuid4()}.mp4"
        with open(output_path, "wb") as f:
            f.write(video_bytes)

        duration = len(frames) / request.fps

        return VideoResponse(
            video_base64=base64.b64encode(video_bytes).decode("utf-8"),
            format="mp4",
            num_frames=len(frames),
            duration_seconds=duration,
            width=image.width,
            height=image.height,
            seed=seed,
            prompt=request.prompt,
        )

    except Exception as e:
        import traceback
        clear_memory()
        raise HTTPException(status_code=500, detail=f"{str(e)}\n{traceback.format_exc()}")


@app.on_event("startup")
async def startup_event():
    """Pre-load model on startup (optional - can be slow)."""
    print("[Server] Starting up...")
    print(f"[Server] CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[Server] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[Server] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # Optionally pre-load model (comment out if you want lazy loading)
    # load_model()

    print("[Server] Ready to serve requests")
    print("[Server] Note: First request will download and load the model (~20GB)")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8200)

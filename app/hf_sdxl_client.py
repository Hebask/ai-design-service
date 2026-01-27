import httpx
import os
import uuid
from typing import Optional, Dict, Any
from .config import settings

IMAGES_DIR = os.path.join(os.getcwd(), "images")
os.makedirs(IMAGES_DIR, exist_ok=True)

def _map_aspect_ratio_to_size(ar: str) -> tuple[int, int]:
    """
    SDXL-friendly sizes (multiples of 64). Keep within typical inference limits.
    """
    ar = (ar or "1:1").strip()
    mapping = {
        "1:1": (1024, 1024),
        "16:9": (1216, 684),
        "9:16": (684, 1216),
        "4:3": (1152, 864),
        "3:4": (864, 1152),
    }
    return mapping.get(ar, (1024, 1024))


async def generate_image_sdxl(
    prompt: str,
    negative_prompt: str = "",
    aspect_ratio: str = "1:1",
    seed: Optional[int] = None,
    steps: int = 30,
    guidance_scale: float = 6.5,
) -> Dict[str, Any]:
    """
    Uses Hugging Face Inference API for SDXL.
    Returns {"image_base64": "...", "meta": {...}}.
    """
    if not settings.hf_token:
        raise RuntimeError("HF_TOKEN is missing. Put it in your .env")

    width, height = _map_aspect_ratio_to_size(aspect_ratio)

    url = f"https://router.huggingface.co/hf-inference/models/{settings.hf_sdxl_model}"
    headers = {
    "Authorization": f"Bearer {settings.hf_token}",
    "Accept": "image/png",
    }


    payload: Dict[str, Any] = {
        "inputs": prompt,
        "parameters": {
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "num_inference_steps": steps,
            "guidance_scale": guidance_scale,
        },
        "options": {
            "wait_for_model": True
        }
    }

    if seed is not None:
        payload["parameters"]["seed"] = int(seed)

    async with httpx.AsyncClient(timeout=settings.hf_timeout_sec) as client:
        r = await client.post(url, headers=headers, json=payload)

        content_type = r.headers.get("content-type", "")
        if r.status_code != 200:
            if "application/json" in content_type:
                err = r.json()
                raise RuntimeError(f"HF error: {err}")
            raise RuntimeError(f"HF error: HTTP {r.status_code} {r.text}")

        if "image" not in content_type:
            try:
                err = r.json()
                raise RuntimeError(f"HF non-image response: {err}")
            except Exception:
                raise RuntimeError("HF returned non-image response.")

        img_bytes = r.content

    filename = f"{uuid.uuid4().hex}.png"
    filepath = os.path.join(IMAGES_DIR, filename)

    with open(filepath, "wb") as f:
        f.write(img_bytes)

    return {
    "image_path": filename,
    "meta": {
        "model": settings.hf_sdxl_model,
        "width": width,
        "height": height,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "seed": seed,
        "aspect_ratio": aspect_ratio,
    }
}
    

from fastapi import FastAPI, HTTPException
from .config import settings
from .schemas import DesignRequest, DesignResponse
from .safety import sanitize_user_text, is_suspicious
from .llm_prompt_builder import build_sdxl_prompt
from .hf_sdxl_client import generate_image_sdxl
from fastapi.staticfiles import StaticFiles
import os

app = FastAPI(title="AI Design Service (Ollama Prompt Builder + HF SDXL)")
IMAGES_DIR = os.path.join(os.getcwd(), "images")
os.makedirs(IMAGES_DIR, exist_ok=True)

app.mount("/images", StaticFiles(directory=IMAGES_DIR), name="images")

@app.get("/debug/env")
def debug_env():
    return {
        "hf_token_present": bool(settings.hf_token),
        "hf_token_prefix": settings.hf_token[:6] if settings.hf_token else "",
        "hf_model": settings.hf_sdxl_model,
        "ollama_model": settings.ollama_model
    }


@app.get("/health")
def health():
    return {"status": "ok", "ollama_model": settings.ollama_model, "hf_model": settings.hf_sdxl_model}


@app.post("/design/image", response_model=DesignResponse)
async def design_image(req: DesignRequest):
    user_text = sanitize_user_text(req.user_text, max_len=settings.max_user_chars)

    if not user_text:
        raise HTTPException(status_code=400, detail="user_text is required")

    if is_suspicious(user_text):
        raise HTTPException(status_code=400, detail="Request looks like prompt injection / system instruction. Please describe the design only.")

    llm_result = await build_sdxl_prompt(
        user_text=user_text,
        style=req.style,
        aspect_ratio=req.aspect_ratio or "1:1",
        steps=req.steps or 30,
        guidance_scale=req.guidance_scale or 6.5,
        negative_override=req.negative_prompt,
    )

    try:
        out = await generate_image_sdxl(
            prompt=llm_result.prompt,
            negative_prompt=llm_result.negative_prompt,
            aspect_ratio=llm_result.settings.get("aspect_ratio", req.aspect_ratio or "1:1"),
            seed=req.seed,
            steps=int(llm_result.settings.get("steps", req.steps or 30)),
            guidance_scale=float(llm_result.settings.get("guidance_scale", req.guidance_scale or 6.5)),
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

    image_url = f"http://127.0.0.1:8000/images/{out['image_path']}"
    
    return DesignResponse(
        final_prompt=llm_result.prompt,
        negative_prompt=llm_result.negative_prompt,
        image_url=image_url,
        meta=out["meta"],
        )


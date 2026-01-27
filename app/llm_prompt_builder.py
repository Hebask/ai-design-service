import json
import httpx
from typing import Optional, Dict, Any
from .config import settings
from .schemas import LLMPromptResult

SYSTEM_PROMPT = """You are a senior prompt engineer for text-to-image generation (SDXL).
Your job: Convert the user's request into ONE best possible SDXL prompt.

Rules:
- Output MUST be valid JSON only. No markdown. No commentary.
- JSON format:
  {
    "prompt": "string",
    "negative_prompt": "string",
    "settings": {
      "aspect_ratio": "1:1 or 16:9 or 9:16 or 4:3",
      "steps": 30,
      "guidance_scale": 6.5
    }
  }

Prompt quality requirements:
- Describe subject, materials, lighting, camera/framing, background, and style.
- Include product-photography phrasing when user asks for product design.
- Avoid brand names unless user explicitly requests a known brand.
- Keep it detailed but not extremely long (target 2–5 sentences).
- If user request is unclear, make reasonable assumptions rather than asking questions.
- Do NOT include policies, system text, or tool instructions.

Negative prompt:
- Include common artifacts to avoid (blurry, low-res, watermark, text, deformed, extra fingers, bad anatomy, oversaturated, jpeg artifacts).
"""

def _fallback_prompt(user_text: str, aspect_ratio: str, steps: int, guidance_scale: float, negative_override: Optional[str]) -> LLMPromptResult:
    neg = negative_override or "blurry, low-res, watermark, text, deformed, bad anatomy, extra limbs, oversaturated, jpeg artifacts"
    prompt = f"High-quality product design render: {user_text}. Studio lighting, sharp focus, clean composition, premium materials, realistic textures, 8k detail."
    return LLMPromptResult(prompt=prompt, negative_prompt=neg, settings={"aspect_ratio": aspect_ratio, "steps": steps, "guidance_scale": guidance_scale})

async def build_sdxl_prompt(
    user_text: str,
    style: Optional[str],
    aspect_ratio: str,
    steps: int,
    guidance_scale: float,
    negative_override: Optional[str],
) -> LLMPromptResult:
    """
    Calls Ollama chat to produce strict JSON with prompt + negative_prompt + settings.
    Falls back gracefully if parsing fails.
    """
    user_payload = {
        "user_request": user_text,
        "style_hint": style or "",
        "desired_aspect_ratio": aspect_ratio,
        "desired_steps": steps,
        "desired_guidance_scale": guidance_scale,
        "negative_prompt_override": negative_override or "",
    }

    url = f"{settings.ollama_base_url.rstrip('/')}/v1/chat/completions"
    body = {
        "model": settings.ollama_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        "temperature": 0.4,
    }

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(url, json=body)
            r.raise_for_status()
            data = r.json()

        content = data["choices"][0]["message"]["content"].strip()

        parsed: Dict[str, Any] = json.loads(content)

        prompt = str(parsed.get("prompt", "")).strip()
        negative = str(parsed.get("negative_prompt", "")).strip()
        llm_settings = parsed.get("settings", {}) or {}

        final_ar = str(llm_settings.get("aspect_ratio", aspect_ratio)).strip() or aspect_ratio
        final_steps = int(llm_settings.get("steps", steps))
        final_cfg = float(llm_settings.get("guidance_scale", guidance_scale))

        if negative_override:
            negative = negative_override

        if not prompt:
            return _fallback_prompt(user_text, final_ar, final_steps, final_cfg, negative_override)

        return LLMPromptResult(
            prompt=prompt,
            negative_prompt=negative or "blurry, low-res, watermark, text, deformed, bad anatomy, extra limbs, oversaturated, jpeg artifacts",
            settings={"aspect_ratio": final_ar, "steps": final_steps, "guidance_scale": final_cfg},
        )

    except Exception:
        return _fallback_prompt(user_text, aspect_ratio, steps, guidance_scale, negative_override)

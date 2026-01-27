from pydantic import BaseModel, Field
from typing import Optional, Dict, Any


class DesignRequest(BaseModel):
    user_text: str = Field(..., description="User description of the desired product/image design.")
    style: Optional[str] = Field(None, description="Optional style hint e.g., 'minimalist', 'cyberpunk'.")
    aspect_ratio: Optional[str] = Field("1:1", description="e.g. 1:1, 16:9, 9:16, 4:3")
    seed: Optional[int] = Field(None, description="Optional random seed")
    steps: Optional[int] = Field(30, description="Inference steps (if supported)")
    guidance_scale: Optional[float] = Field(6.5, description="CFG scale (if supported)")
    negative_prompt: Optional[str] = Field(None, description="Optional negative prompt override")


class LLMPromptResult(BaseModel):
    prompt: str
    negative_prompt: str = ""
    settings: Dict[str, Any] = {}


class DesignResponse(BaseModel):
    final_prompt: str
    negative_prompt: str
    image_url: str
    meta: Dict[str, Any]


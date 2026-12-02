"""Factory khởi tạo mô hình VLM từ tên rút gọn hoặc Hugging Face ID."""

from typing import Optional
from src.models.base_vlm import BaseVLM
from src.models.llava_next_video import LlavaNextVideoModel
from src.models.llava_onevision import LlavaOneVisionModel
from src.models.phi35_vision import Phi35VisionModel


def load_vlm(model_name: str, num_crops: int = 1, model_tag: Optional[str] = None) -> BaseVLM:
    key = model_name.strip().lower()
    if key in ("phi35", "phi-3.5", "phi-3.5-vision-instruct", "microsoft/phi-3.5-vision-instruct"):
        return Phi35VisionModel(num_crops=num_crops, model_tag=model_tag)
    if key in ("phi35-crops4", "phi-3.5-crops4"):
        return Phi35VisionModel(num_crops=4, model_tag=model_tag)
    if key in ("llava-next", "llava-next-video", "llava-hf/llava-next-video-7b-hf"):
        return LlavaNextVideoModel(model_tag=model_tag)
    if key in ("llava-onevision", "llava-ov", "llava-hf/llava-onevision-qwen2-7b-ov-hf"):
        return LlavaOneVisionModel(model_tag=model_tag)
    raise ValueError(f"Mô hình không được hỗ trợ: {model_name}")

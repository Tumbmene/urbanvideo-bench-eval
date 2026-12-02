"""Wrapper cho llava-hf/llava-onevision-qwen2-7b-ov-hf."""

from typing import List, Optional
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

from configs.benchmark_config import REPO_PROMPT_HEADER
from src.models.base_vlm import BaseVLM


class LlavaOneVisionModel(BaseVLM):
    def __init__(
        self,
        model_id: str = "llava-hf/llava-onevision-qwen2-7b-ov-hf",
        model_tag: Optional[str] = None,
    ):
        super().__init__(model_id=model_id, model_tag=model_tag or "llava-onevision-qwen2-7b-ov-hf")
        print(f"[Model] Đang nạp {model_id}...", flush=True)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True,
        ).eval()

    @torch.no_grad()
    def generate_answer(self, frames: List[Image.Image], question: str, max_new_tokens: int = 64) -> str:
        video_np = np.stack([np.array(f) for f in frames], axis=0)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": f"{REPO_PROMPT_HEADER}\n\n{question.strip()}"},
                ],
            }
        ]
        prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = self.processor(text=prompt, videos=[video_np], padding=True, return_tensors="pt").to("cuda:0")
        if "pixel_values_videos" in inputs:
            inputs["pixel_values_videos"] = inputs["pixel_values_videos"].to(dtype=torch.float16)

        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
        output_text = self.processor.batch_decode(
            gen_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        del inputs, out_ids
        return output_text

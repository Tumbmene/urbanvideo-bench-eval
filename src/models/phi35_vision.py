"""Wrapper cho microsoft/Phi-3.5-vision-instruct."""

from typing import Dict, List, Optional, Union
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

from configs.benchmark_config import REPO_PROMPT_HEADER
from src.models.base_vlm import BaseVLM
from src.patches.phi35_patch import apply_dynamic_cache_patches, patch_phi35_model


class Phi35VisionModel(BaseVLM):
    def __init__(
        self,
        model_id: str = "microsoft/Phi-3.5-vision-instruct",
        num_crops: int = 1,
        max_memory: Optional[Dict[Union[int, str], str]] = None,
        vis_chunk: Optional[int] = None,
        model_tag: Optional[str] = None,
    ):
        resolved_tag = model_tag or (
            "Phi-3.5-vision-instruct" if num_crops == 1 else f"Phi-3.5-vision-instruct-crops{num_crops}"
        )
        super().__init__(model_id=model_id, model_tag=resolved_tag)
        self.num_crops = num_crops

        if max_memory is None:
            if torch.cuda.device_count() >= 2:
                max_memory = {0: "4GiB", 1: "5.5GiB"} if num_crops >= 4 else {0: "11GiB", 1: "11GiB"}
            else:
                max_memory = {0: "14GiB"}

        resolved_chunk = vis_chunk if vis_chunk is not None else (4 if num_crops >= 4 else 8)

        apply_dynamic_cache_patches()
        print(f"[Model] Đang nạp {model_id} (num_crops={num_crops}, max_memory={max_memory})...", flush=True)
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            trust_remote_code=True,
            num_crops=num_crops,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            max_memory=max_memory,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            _attn_implementation="eager",
        ).eval()
        patch_phi35_model(self.model, vis_chunk=resolved_chunk)

    @torch.no_grad()
    def generate_answer(self, frames: List[Image.Image], question: str, max_new_tokens: int = 64) -> str:
        img_placeholders = "".join([f"<|image_{i + 1}|>\n" for i in range(len(frames))])
        full_prompt = f"{img_placeholders}{REPO_PROMPT_HEADER}\n\n{question.strip()}"
        messages = [{"role": "user", "content": full_prompt}]

        prompt_text = self.processor.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(prompt_text, frames, return_tensors="pt").to("cuda:0")
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=torch.float16)

        out_ids = self.model.generate(
            **inputs,
            eos_token_id=self.processor.tokenizer.eos_token_id,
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
"""Lớp cơ sở chuẩn hóa giao diện suy luận cho tất cả mô hình Video-LLM."""

import gc
from abc import ABC, abstractmethod
from typing import List
import torch
from PIL import Image


class BaseVLM(ABC):
    def __init__(self, model_id: str, model_tag: str):
        self.model_id = model_id
        self.model_tag = model_tag
        self.model = None
        self.processor = None

    @abstractmethod
    def generate_answer(self, frames: List[Image.Image], question: str, max_new_tokens: int = 64) -> str:
        """Nhận danh sách khung hình PIL và câu hỏi, trả về chuỗi văn bản sinh ra từ mô hình."""
        raise NotImplementedError

    def cleanup(self) -> None:
        """Giải phóng bộ nhớ GPU và RAM."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

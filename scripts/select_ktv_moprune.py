import argparse
import glob
import heapq
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


def resolve_parquet_path(default_path: str) -> str:
    """Tự động tìm MCQ.parquet trong repo, /tmp hoặc cache Hugging Face."""
    if os.path.exists(default_path):
        return default_path

    search_roots = [
        ".",
        "/tmp",
        "/root/.cache/huggingface",
        os.path.expanduser("~/.cache/huggingface"),
    ]
    for root in search_roots:
        if os.path.exists(root):
            hits = glob.glob(os.path.join(root, "**", "MCQ.parquet"), recursive=True)
            if hits:
                return hits[0]

    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id="EmbodiedCity/UrbanVideo-Bench",
        filename="MCQ.parquet",
        repo_type="dataset",
    )


def resolve_split_path(default_path: str) -> str:
    """Tự động tìm file split (vd: subset_1000.txt) trong thư mục repo."""
    if os.path.exists(default_path):
        return default_path

    hits = glob.glob(os.path.join(".", "**", os.path.basename(default_path)), recursive=True)
    if hits:
        return hits[0]
    return default_path


def extract_all_frames_rolling(video_path: str, tmp_dir: str) -> list[Path]:
    """Giai đoạn 1: Tách 100% khung hình gốc của 1 video ra thư mục tạm."""
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    frame_paths = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        out_path = Path(tmp_dir) / f"{idx:06d}.jpg"
        cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        frame_paths.append(out_path)
        idx += 1
    cap.release()
    return frame_paths


@torch.no_grad()
def encode_video_frames(
    frame_paths: list[Path],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: str,
    batch_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Trích xuất đặc trưng toàn cục (KTV) và patch tokens (MoPrune) cho 100% frame."""
    cls_list = []
    patch_list = []
    use_amp = device.startswith("cuda")

    for i in range(0, len(frame_paths), batch_size):
        batch_paths = frame_paths[i : i + batch_size]
        imgs = []
        for p in batch_paths:
            with Image.open(p) as im:
                imgs.append(im.convert("RGB"))

        pixel_values = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            vision_out = model.vision_model(pixel_values=pixel_values)
            pooled = model.visual_projection(vision_out.pooler_output)
            cls_norm = F.normalize(pooled, dim=-1)
            # Bỏ token [CLS] ở vị trí 0, giữ lại lưới patch không gian
            patch_norm = F.normalize(vision_out.last_hidden_state[:, 1:, :], dim=-1)

        cls_list.append(cls_norm.half().cpu())
        patch_list.append(patch_norm.half().cpu())

    return torch.cat(cls_list, dim=0), torch.cat(patch_list, dim=0)


def patch_motion_delta(p_curr: torch.Tensor, p_prev: torch.Tensor) -> float:
    """Đo độ biến thiên chuyển động mức patch giữa 2 khung hình."""
    sim = (p_curr.float() * p_prev.float()).sum(dim=-1).mean().item()
    return float(1.0 - sim)


def moprune_filter_candidates(
    patch_feats: torch.Tensor,
    target_candidates: int = 128,
) -> list[int]:
    """Giai đoạn 2 - Nhịp 1 (MoPrune): Cắt tỉa lặp các frame tĩnh trùng lặp."""
    n = patch_feats.shape[0]
    if n <= target_candidates:
        return list(range(n))

    left = [i - 1 for i in range(n)]
    right = [i + 1 for i in range(n)]
    alive = [True] * n
    version = [0] * n
    heap = []

    # Ghim frame đầu (0) và cuối (n-1) làm mỏ neo quỹ đạo, chỉ xét tỉa các frame ở giữa
    for i in range(1, n - 1):
        delta = patch_motion_delta(patch_feats[i], patch_feats[i - 1])
        heapq.heappush(heap, (delta, i, 0))

    alive_count = n
    while alive_count > target_candidates and heap:
        _, idx, ver = heapq.heappop(heap)
        if not alive[idx] or version[idx] != ver:
            continue

        alive[idx] = False
        alive_count -= 1

        l_idx = left[idx]
        r_idx = right[idx]
        if l_idx >= 0:
            right[l_idx] = r_idx
        if r_idx < n:
            left[r_idx] = l_idx

        # Cập nhật lại độ lệch chuyển động tại điểm nối mới sau khi cắt idx
        if 0 < r_idx < n - 1 and l_idx >= 0:
            new_delta = patch_motion_delta(patch_feats[r_idx], patch_feats[l_idx])
            version[r_idx] += 1
            heapq.heappush(heap, (new_delta, r_idx, version[r_idx]))

    return [i for i in range(n) if alive[i]]


@torch.no_grad()
def ktv_select_keyframes(
    cand_indices: list[int],
    cand_cls: torch.Tensor,
    cand_patches: torch.Tensor,
    question: str,
    model: CLIPModel,
    processor: CLIPProcessor,
    device: str,
    target_k: int = 32,
    gamma: float = 2.0,
) -> list[int]:
    """Giai đoạn 2 - Nhịp 2 (KTV): Chấm điểm câu hỏi & triệt tiêu trùng lặp mức patch."""
    if len(cand_indices) <= target_k:
        return sorted(cand_indices)

    text_inputs = processor(
        text=[question], return_tensors="pt", truncation=True, max_length=77
    ).to(device)
    text_out = model.get_text_features(**text_inputs)
    if not isinstance(text_out, torch.Tensor):
        text_out = text_out.pooler_output
import argparse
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
    text_feat = F.normalize(model.get_text_features(**text_inputs).float(), dim=-1)  # [1, D]

    cls_gpu = cand_cls.to(device).float()
    patches_gpu = cand_patches.to(device).float()  # [M, N_p, D]

    # Điểm ngữ nghĩa KTV chuẩn hóa về [0, 1]
    raw_scores = (cls_gpu @ text_feat.T).squeeze(-1).cpu().numpy()
    lo, hi = float(raw_scores.min()), float(raw_scores.max())
    if hi - lo < 1e-8:
        scores = np.ones_like(raw_scores)
    else:
        scores = (raw_scores - lo) / (hi - lo) + 1e-4

    # Chọn tham lam 32 frame và phạt giảm điểm các frame có patch giống frame vừa chọn
    m = len(cand_indices)
    selected_pos = []
    remaining = set(range(m))

    for _ in range(target_k):
        best_pos = max(remaining, key=lambda p: scores[p])
        selected_pos.append(best_pos)
        remaining.remove(best_pos)

        if not remaining:
            break

        # Tính tương đồng patch trung bình giữa ứng viên còn lại và frame vừa chọn
        ref_patch = patches_gpu[best_pos].unsqueeze(0)  # [1, N_p, D]
        patch_sim = (patches_gpu * ref_patch).sum(dim=-1).mean(dim=-1).clamp(0.0, 0.99).cpu().numpy()
        penalty = 1.0 - np.power(patch_sim, gamma)
        scores = scores * penalty

    return sorted(cand_indices[p] for p in selected_pos)


def save_json_atomic(data: dict, output_path: str):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    tmp_out = f"{output_path}.tmp"
    with open(tmp_out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_out, output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default="data/MCQ.parquet")
    parser.add_argument("--split-file", default="data/subset_1000.txt")
    parser.add_argument("--video-dir", default="/tmp/all_videos")
    parser.add_argument("--tmp-frames-dir", default="/tmp/moprune_rolling_tmp")
    parser.add_argument("--output", default="data/selections/ktv-moprune_32f.json")
    parser.add_argument("--candidates", type=int, default=128, help="Số frame giữ lại sau MoPrune")
    parser.add_argument("--target-k", type=int, default=32, help="Số frame cuối cùng đưa vào VLM")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--clip-model", default="openai/clip-vit-large-patch14")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_parquet(args.parquet)
    with open(args.split_file, encoding="utf-8") as f:
        target_qids = set(x.strip() for x in f if x.strip())

    df = df[df["Question_id"].astype(str).isin(target_qids)].copy()
    vid_col = "video_id" if "video_id" in df.columns else "video"
    q_col = "question" if "question" in df.columns else "Question"

    results = {}
    if os.path.exists(args.output):
        with open(args.output, encoding="utf-8") as f:
            results = json.load(f)

    processor = CLIPProcessor.from_pretrained(args.clip_model)
    model = CLIPModel.from_pretrained(args.clip_model).to(device).eval()

    grouped = list(df.groupby(vid_col))
    processed_vids = 0

    for vid_raw, group_df in tqdm(grouped, desc="Rolling MoPrune -> KTV"):
        # Kiểm tra xem toàn bộ câu hỏi của video này đã chạy xong chưa
        pending_rows = [
            row for _, row in group_df.iterrows() if str(row["Question_id"]) not in results
        ]
        if not pending_rows:
            continue

        vid_str = str(vid_raw)
        vid_file = vid_str if vid_str.endswith(".mp4") else f"{vid_str}.mp4"
        video_path = os.path.join(args.video_dir, vid_file)
        if not os.path.exists(video_path):
            continue

        cur_tmp_dir = os.path.join(args.tmp_frames_dir, Path(vid_str).stem)
        try:
            # Giai đoạn 1: Tách cuốn chiếu 100% khung hình gốc
            frame_paths = extract_all_frames_rolling(video_path, cur_tmp_dir)
            total_n = len(frame_paths)
            if total_n == 0:
                continue

            if total_n <= args.target_k:
                base_indices = list(range(total_n))
                for row in pending_rows:
                    results[str(row["Question_id"])] = base_indices
            else:
                # Trích xuất đặc trưng toàn cục + patch cho 100% frame
                cls_feats, patch_feats = encode_video_frames(
                    frame_paths, model, processor, device, batch_size=args.batch_size
                )

                # Giai đoạn 2 - Nhịp 1: MoPrune cắt tỉa các frame đứng yên trùng lặp
                cand_indices = moprune_filter_candidates(
                    patch_feats, target_candidates=args.candidates
                )
                cand_cls = cls_feats[cand_indices]
                cand_patches = patch_feats[cand_indices]

                # Giai đoạn 2 - Nhịp 2: KTV chấm điểm câu hỏi & chốt 32 frame
                for row in pending_rows:
                    qid = str(row["Question_id"])
                    question = str(row[q_col] or "")
                    results[qid] = ktv_select_keyframes(
                        cand_indices=cand_indices,
                        cand_cls=cand_cls,
                        cand_patches=cand_patches,
                        question=question,
                        model=model,
                        processor=processor,
                        device=device,
                        target_k=args.target_k,
                    )
        finally:
            # Xóa ngay thư mục ảnh tạm của video này để giữ ổ cứng luôn sạch
            shutil.rmtree(cur_tmp_dir, ignore_errors=True)

        processed_vids += 1
        if processed_vids % 10 == 0:
            save_json_atomic(results, args.output)

    save_json_atomic(results, args.output)
    print(f"Hoàn tất: đã lưu {len(results)} câu hỏi vào {args.output}")


if __name__ == "__main__":
    main()
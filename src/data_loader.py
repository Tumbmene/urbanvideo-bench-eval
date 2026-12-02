"""Nạp metadata MCQ.parquet, hợp nhất checkpoint, tải video từ Hugging Face và trích xuất khung hình."""

from __future__ import annotations

import glob
import json
import os
import shutil
import tarfile
import zipfile
from typing import Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

from configs.benchmark_config import HF_DATASET_REPO


def normalize_mp4_name(video_id: str) -> str:
    vid = str(video_id).strip()
    return vid if vid.endswith(".mp4") else f"{vid}.mp4"


def resolve_parquet_path(
    parquet_path: Optional[str] = None,
    search_dirs: Sequence[str] = ("data", "/kaggle/input", "/kaggle/working"),
    hf_repo: str = HF_DATASET_REPO,
) -> str:
    """Tìm MCQ.parquet trong thư mục cục bộ hoặc tự tải từ Hugging Face."""
    if parquet_path and os.path.exists(parquet_path):
        return parquet_path

    for base in search_dirs:
        if not os.path.exists(base):
            continue
        matches = glob.glob(os.path.join(base, "**", "MCQ.parquet"), recursive=True)
        if matches:
            return matches[0]

    from huggingface_hub import hf_hub_download

    os.makedirs("data", exist_ok=True)
    print(f"[DataLoader] Không thấy MCQ.parquet cục bộ, đang tải từ {hf_repo}...", flush=True)
    downloaded = hf_hub_download(
        repo_id=hf_repo,
        filename="MCQ.parquet",
        repo_type="dataset",
        local_dir="data",
    )
    return downloaded


def load_benchmark_df(
    split: str = "subset_1000",
    parquet_path: Optional[str] = None,
    subset_txt_path: str = "data/subset_1000.txt",
    search_dirs: Sequence[str] = ("data", "/kaggle/input", "/kaggle/working"),
) -> pd.DataFrame:
    """Nạp DataFrame câu hỏi theo split ('subset_1000' hoặc 'full_mcq')."""
    pq_file = resolve_parquet_path(parquet_path=parquet_path, search_dirs=search_dirs)
    raw_df = pd.read_parquet(pq_file)
    raw_df["Question_id"] = raw_df["Question_id"].astype(str)
    raw_df = raw_df.drop_duplicates(subset=["Question_id"], keep="first").reset_index(drop=True)

    if split == "full_mcq":
        return raw_df

    if split == "subset_1000":
        sub_path = subset_txt_path if os.path.exists(subset_txt_path) else None
        if sub_path is None:
            for base in search_dirs:
                if os.path.exists(base):
                    found = glob.glob(os.path.join(base, "**", "subset_1000.txt"), recursive=True)
                    if found:
                        sub_path = found[0]
                        break
        if sub_path is None:
            raise FileNotFoundError("Không tìm thấy subset_1000.txt trong data/ hoặc search_dirs.")

        with open(sub_path, "r", encoding="utf-8") as f:
            target_qids = {line.strip() for line in f if line.strip()}
        return raw_df[raw_df["Question_id"].isin(target_qids)].reset_index(drop=True)

    raise ValueError(f"Split không hợp lệ: {split}. Chọn 'subset_1000' hoặc 'full_mcq'.")


def load_frame_selections(
    tag: str,
    selections_dir: str = "data/selections",
    search_dirs: Sequence[str] = ("data/selections", "/kaggle/input", "/kaggle/working"),
) -> Dict[str, List[int]]:
    """Đọc file JSON ánh xạ Question_id -> danh sách chỉ số khung hình."""
    fname = f"{tag}.json"
    candidate = os.path.join(selections_dir, fname)
    if not os.path.exists(candidate):
        for base in search_dirs:
            if os.path.exists(base):
                found = glob.glob(os.path.join(base, "**", fname), recursive=True)
                if found:
                    candidate = found[0]
                    break

    if not os.path.exists(candidate):
        if tag == "uniform_32f":
            return {}
        raise FileNotFoundError(f"Không tìm thấy file chọn khung hình {fname}.")

    with open(candidate, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {str(k): [int(idx) for idx in v] for k, v in data.items()}


def merge_checkpoint_csvs(
    results_dir: str = "results/raw_predictions",
    extra_search_dirs: Sequence[str] = ("/kaggle/input",),
) -> List[str]:
    """Hợp nhất toàn bộ file CSV checkpoint từ các thư mục Input vào results_dir."""
    os.makedirs(results_dir, exist_ok=True)
    grouped: Dict[str, List[str]] = {}

    for base in extra_search_dirs:
        if not os.path.exists(base):
            continue
        for csv_p in glob.glob(os.path.join(base, "**", "*.csv"), recursive=True):
            bn = os.path.basename(csv_p)
            if "__" in bn and (bn.endswith("__subset_1000.csv") or bn.endswith("__full_mcq.csv")):
                grouped.setdefault(bn, []).append(csv_p)

    merged_files = []
    for bn, paths in grouped.items():
        dst = os.path.join(results_dir, bn)
        dfs = []
        if os.path.exists(dst):
            dfs.append(pd.read_csv(dst))
        for p in paths:
            df_tmp = pd.read_csv(p)
            if "Question_id" in df_tmp.columns and "Output" in df_tmp.columns:
                dfs.append(df_tmp)
        if dfs:
            merged = pd.concat(dfs, ignore_index=True)
            merged["Question_id"] = merged["Question_id"].astype(str)
            merged = merged[merged["Output"].notna() & (merged["Output"].astype(str).str.strip() != "")]
            merged = merged.drop_duplicates(subset=["Question_id"], keep="last")
            merged.to_csv(dst, index=False)
            merged_files.append(dst)

    return sorted(merged_files)


def _extract_needed_from_archive(arc_path: str, needed_videos: Set[str], video_dir: str, existing_mp4: Set[str]) -> None:
    if arc_path.endswith(".zip"):
        with zipfile.ZipFile(arc_path, "r") as zf:
            for member in zf.namelist():
                bn = os.path.basename(member)
                if bn in needed_videos and bn not in existing_mp4:
                    with zf.open(member) as src, open(os.path.join(video_dir, bn), "wb") as out:
                        shutil.copyfileobj(src, out)
                    existing_mp4.add(bn)
    elif arc_path.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(arc_path, "r:*") as tf:
            for member in tf.getmembers():
                bn = os.path.basename(member.name)
                if member.isfile() and bn in needed_videos and bn not in existing_mp4:
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        with fobj, open(os.path.join(video_dir, bn), "wb") as out:
                            shutil.copyfileobj(fobj, out)
                        existing_mp4.add(bn)


def prepare_videos(
    df: pd.DataFrame,
    video_dir: str = "/tmp/all_videos",
    local_search_dirs: Sequence[str] = ("data/videos", "/kaggle/input"),
    auto_download_hf: bool = True,
    hf_repo: str = HF_DATASET_REPO,
) -> int:
    """Gom video từ thư mục cục bộ/Input và tự tải phần còn thiếu từ Hugging Face."""
    os.makedirs(video_dir, exist_ok=True)
    needed_videos = set(df["video_id"].map(normalize_mp4_name))
    existing_mp4 = {os.path.basename(p) for p in glob.glob(os.path.join(video_dir, "*.mp4"))}

    # 1. Liên kết trực tiếp các file .mp4 có sẵn
    for base in local_search_dirs:
        if not os.path.exists(base):
            continue
        for p in glob.glob(os.path.join(base, "**", "*.mp4"), recursive=True):
            bn = os.path.basename(p)
            if bn in needed_videos and bn not in existing_mp4:
                os.symlink(os.path.abspath(p), os.path.join(video_dir, bn))
                existing_mp4.add(bn)

    # 2. Giải nén từ file .zip / .tar nếu vẫn thiếu
    if len(existing_mp4) < len(needed_videos):
        for base in local_search_dirs:
            if not os.path.exists(base):
                continue
            for ext in ("*.zip", "*.tar", "*.tar.gz", "*.tgz"):
                for ap in glob.glob(os.path.join(base, "**", ext), recursive=True):
                    _extract_needed_from_archive(ap, needed_videos, video_dir, existing_mp4)

    # 3. Tải bổ sung từ Hugging Face nếu vẫn còn thiếu
    missing_videos = needed_videos - existing_mp4
    if missing_videos and auto_download_hf:
        from huggingface_hub import HfApi, hf_hub_download

        print(f"[DataLoader] Thiếu {len(missing_videos)}/{len(needed_videos)} video. Đang tải từ {hf_repo}...", flush=True)
        hf_tmp = "/tmp/hf_dl"
        hf_cache = "/tmp/hf_cache"
        api = HfApi()
        repo_files = api.list_repo_files(hf_repo, repo_type="dataset")
        direct_mp4s = {os.path.basename(rf): rf for rf in repo_files if rf.endswith(".mp4")}

        if len(set(direct_mp4s) & missing_videos) > 0:
            for idx, bn in enumerate(sorted(missing_videos), 1):
                if bn in direct_mp4s:
                    local_p = hf_hub_download(
                        repo_id=hf_repo,
                        filename=direct_mp4s[bn],
                        repo_type="dataset",
                        local_dir=hf_tmp,
                        cache_dir=hf_cache,
                    )
                    shutil.move(local_p, os.path.join(video_dir, bn))
                    existing_mp4.add(bn)
                    if idx % 100 == 0:
                        shutil.rmtree(hf_cache, ignore_errors=True)
                        print(f"    Đã tải {len(existing_mp4)}/{len(needed_videos)} video...", flush=True)
        else:
            archives = [rf for rf in repo_files if rf.endswith((".zip", ".tar", ".tar.gz", ".tgz"))]
            for arc in archives:
                if len(needed_videos - existing_mp4) == 0:
                    break
                print(f"    Đang tải & giải nén gói {arc}...", flush=True)
                local_arc = hf_hub_download(
                    repo_id=hf_repo,
                    filename=arc,
                    repo_type="dataset",
                    local_dir=hf_tmp,
                    cache_dir=hf_cache,
                )
                _extract_needed_from_archive(local_arc, needed_videos, video_dir, existing_mp4)
                shutil.rmtree(hf_tmp, ignore_errors=True)
                shutil.rmtree(hf_cache, ignore_errors=True)

        shutil.rmtree(hf_tmp, ignore_errors=True)
        shutil.rmtree(hf_cache, ignore_errors=True)

    ready_count = len([v for v in needed_videos if os.path.exists(os.path.join(video_dir, v))])
    print(f"[DataLoader] Sẵn sàng {ready_count}/{len(needed_videos)} video tại {video_dir}.", flush=True)
    return ready_count


def read_video_frames_pil(
    video_path: str,
    frame_indices: Optional[Sequence[int]] = None,
    num_frames: int = 32,
) -> List[Image.Image]:
    """Đọc các khung hình chỉ định (hoặc lấy mẫu đều 32f) dưới dạng danh sách ảnh PIL RGB."""
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    if frame_indices is None or len(frame_indices) == 0:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            return []
        frame_indices = np.linspace(0, total_frames - 1, min(num_frames, total_frames), dtype=int).tolist()

    target_set = set(int(i) for i in frame_indices)
    max_idx = max(target_set)
    grabbed: Dict[int, Image.Image] = {}
    idx = 0

    while idx <= max_idx:
        if idx in target_set:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            grabbed[idx] = Image.fromarray(rgb)
        else:
            if not cap.grab():
                break
        idx += 1

    cap.release()
    return [grabbed[int(i)] for i in frame_indices if int(i) in grabbed]
"""CLI chạy đánh giá UrbanVideo-Bench cho một mô hình VLM và danh sách phương pháp chọn khung hình."""

import argparse
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from configs.benchmark_config import DEFAULT_TAGS
from src.data_loader import load_benchmark_df, merge_checkpoint_csvs, prepare_videos
from src.models import load_vlm
from src.runner import EvaluationRunner


def main():
    parser = argparse.ArgumentParser(description="Chạy đánh giá Video-LLM trên UrbanVideo-Bench.")
    parser.add_argument(
        "--model",
        required=True,
        help="Tên mô hình: phi35 | phi35-crops4 | llava-next | llava-onevision",
    )
    parser.add_argument(
        "--tags",
        nargs="+",
        default=DEFAULT_TAGS,
        help="Danh sách phương pháp chọn khung hình (mặc định: 4 tag 32f)",
    )
    parser.add_argument("--split", choices=["subset_1000", "full_mcq"], default="subset_1000")
    parser.add_argument("--num-crops", type=int, default=1, help="Số crop cho Phi-3.5-vision (1 hoặc 4)")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=None, help="Giới hạn số câu để chạy thử nhanh")
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--time-limit-hours", type=float, default=11.3)
    parser.add_argument("--video-dir", default="/tmp/all_videos")
    parser.add_argument("--selections-dir", default="data/selections")
    parser.add_argument("--results-dir", default="results/raw_predictions")
    args = parser.parse_args()

    df = load_benchmark_df(split=args.split)
    merge_checkpoint_csvs(results_dir=args.results_dir)
    prepare_videos(df=df, video_dir=args.video_dir, auto_download_hf=True)

    num_crops = 4 if args.model.lower() in ("phi35-crops4", "phi-3.5-crops4") else args.num_crops
    vlm = load_vlm(model_name=args.model, num_crops=num_crops)

    try:
        runner = EvaluationRunner(
            vlm=vlm,
            df=df,
            split=args.split,
            video_dir=args.video_dir,
            selections_dir=args.selections_dir,
            results_dir=args.results_dir,
            max_new_tokens=args.max_new_tokens,
            save_every=args.save_every,
            time_limit_hours=args.time_limit_hours,
        )
        runner.run_all(tags=args.tags, max_samples=args.max_samples)
    finally:
        vlm.cleanup()


if __name__ == "__main__":
    main()

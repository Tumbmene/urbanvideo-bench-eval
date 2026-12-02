"""CLI kiểm tra dữ liệu, hợp nhất checkpoint và tải video còn thiếu."""

import argparse
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.data_loader import load_benchmark_df, merge_checkpoint_csvs, prepare_videos


def main():
    parser = argparse.ArgumentParser(description="Chuẩn bị dữ liệu và video cho UrbanVideo-Bench.")
    parser.add_argument("--split", choices=["subset_1000", "full_mcq"], default="subset_1000")
    parser.add_argument("--video-dir", default="/tmp/all_videos")
    parser.add_argument("--results-dir", default="results/raw_predictions")
    parser.add_argument("--no-hf-download", action="store_true", help="Không tự tải video thiếu từ Hugging Face")
    args = parser.parse_args()

    df = load_benchmark_df(split=args.split)
    print(f"[Prepare] Đã nạp {len(df)} câu hỏi cho split='{args.split}'.", flush=True)

    merged = merge_checkpoint_csvs(results_dir=args.results_dir)
    if merged:
        print(f"[Prepare] Đã hợp nhất {len(merged)} file checkpoint CSV.", flush=True)

    prepare_videos(
        df=df,
        video_dir=args.video_dir,
        auto_download_hf=not args.no_hf_download,
    )


if __name__ == "__main__":
    main()

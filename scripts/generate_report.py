"""CLI tổng hợp 3 bảng báo cáo chuẩn và xuất Excel + Markdown."""

import argparse
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.data_loader import merge_checkpoint_csvs
from src.evaluator import generate_full_report


def main():
    parser = argparse.ArgumentParser(description="Xuất báo cáo tổng hợp UrbanVideo-Bench.")
    parser.add_argument("--split", choices=["subset_1000", "full_mcq"], default="subset_1000")
    parser.add_argument("--results-dir", default="results/raw_predictions")
    parser.add_argument("--out-xlsx", default="results/summary/urbanvideo_bench_summary.xlsx")
    parser.add_argument("--out-md", default="results/summary/urbanvideo_bench_report.md")
    args = parser.parse_args()

    merge_checkpoint_csvs(results_dir=args.results_dir)
    generate_full_report(
        results_dir=args.results_dir,
        split=args.split,
        output_xlsx=args.out_xlsx,
        output_md=args.out_md,
    )


if __name__ == "__main__":
    main()

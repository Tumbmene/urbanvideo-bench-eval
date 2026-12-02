"""Vòng lặp suy luận có lưu checkpoint định kỳ và tự ngắt an toàn trước giới hạn phiên Kaggle."""

import os
import time
from typing import Optional, Sequence

import pandas as pd
import torch
from tqdm.auto import tqdm

from src.data_loader import load_frame_selections, normalize_mp4_name, read_video_frames_pil
from src.evaluator import print_quick_eval
from src.models.base_vlm import BaseVLM


class EvaluationRunner:
    def __init__(
        self,
        vlm: BaseVLM,
        df: pd.DataFrame,
        split: str = "subset_1000",
        video_dir: str = "/tmp/all_videos",
        selections_dir: str = "data/selections",
        results_dir: str = "results/raw_predictions",
        max_new_tokens: int = 64,
        save_every: int = 20,
        time_limit_hours: Optional[float] = 11.3,
    ):
        self.vlm = vlm
        self.df = df
        self.split = split
        self.video_dir = video_dir
        self.selections_dir = selections_dir
        self.results_dir = results_dir
        self.max_new_tokens = max_new_tokens
        self.save_every = save_every
        self.time_limit_hours = time_limit_hours
        self.session_start = time.time()
        os.makedirs(self.results_dir, exist_ok=True)

    def run_tag(self, tag: str, max_samples: Optional[int] = None) -> bool:
        """
        Chạy đánh giá cho 1 phương pháp chọn khung hình (tag).
        Trả về True nếu hoàn tất 100%, False nếu dừng sớm do chạm ngưỡng time_limit_hours.
        """
        selections = load_frame_selections(tag=tag, selections_dir=self.selections_dir)
        out_csv = os.path.join(self.results_dir, f"{tag}__{self.vlm.model_tag}__{self.split}.csv")

        done_qids = set()
        rows_out = []
        if os.path.exists(out_csv):
            old_df = pd.read_csv(out_csv)
            old_df["Question_id"] = old_df["Question_id"].astype(str)
            old_df = old_df[old_df["Output"].notna() & (old_df["Output"].astype(str).str.strip() != "")]
            old_df = old_df.drop_duplicates(subset=["Question_id"], keep="last")
            done_qids = set(old_df["Question_id"])
            rows_out = old_df.to_dict("records")

        df_run = self.df.head(max_samples) if max_samples else self.df
        print(
            f"[{self.vlm.model_tag}] Tag={tag} | Split={self.split} | "
            f"Đã hoàn thành trước đó: {len(done_qids)}/{len(df_run)}",
            flush=True,
        )

        if len(done_qids) >= len(df_run):
            print(f"-> Bỏ qua {tag} (đã đủ 100%).", flush=True)
            print_quick_eval(out_csv)
            return True

        for step_i, (_, row) in enumerate(tqdm(df_run.iterrows(), total=len(df_run))):
            if self.time_limit_hours is not None:
                elapsed_h = (time.time() - self.session_start) / 3600.0
                if elapsed_h >= self.time_limit_hours:
                    pd.DataFrame(rows_out).to_csv(out_csv, index=False)
                    print(
                        f"\n>>> ĐẠT MỐC AN TOÀN {elapsed_h:.2f}h: Đã lưu {len(rows_out)}/{len(df_run)} câu vào {out_csv}.",
                        flush=True,
                    )
                    print_quick_eval(out_csv)
                    return False

            qid = str(row["Question_id"])
            if qid in done_qids:
                continue
            if selections and qid not in selections:
                continue

            vpath = os.path.join(self.video_dir, normalize_mp4_name(row["video_id"]))
            if not os.path.exists(vpath):
                continue

            frames = read_video_frames_pil(vpath, selections.get(qid), num_frames=32)
            if not frames:
                continue

            t0 = time.time()
            output_text = self.vlm.generate_answer(
                frames=frames,
                question=str(row["question"]),
                max_new_tokens=self.max_new_tokens,
            )
            infer_s = time.time() - t0

            rows_out.append({
                "Question_id": qid,
                "video_id": str(row["video_id"]),
                "question_category": str(row["question_category"]),
                "answer": str(row["answer"]),
                "Output": output_text,
                "tag": tag,
                "model": self.vlm.model_tag,
                "subset": self.split,
                "n_frames": len(frames),
                "infer_s": round(infer_s, 3),
            })
            done_qids.add(qid)

            if step_i % 4 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

            if len(rows_out) % self.save_every == 0:
                pd.DataFrame(rows_out).to_csv(out_csv, index=False)
                rem = len(df_run) - len(rows_out)
                eta_h = (rem * infer_s) / 3600.0
                print(
                    f"[{self.vlm.model_tag}] {tag}: {len(rows_out)}/{len(df_run)} "
                    f"({infer_s:.1f}s/câu | ETA: {eta_h:.1f}h)",
                    flush=True,
                )

        pd.DataFrame(rows_out).to_csv(out_csv, index=False)
        print(f"Đã lưu hoàn tất: {out_csv} ({len(rows_out)} dòng)", flush=True)
        print_quick_eval(out_csv)
        return True

    def run_all(self, tags: Sequence[str], max_samples: Optional[int] = None) -> None:
        for tag in tags:
            completed = self.run_tag(tag=tag, max_samples=max_samples)
            if not completed:
                break

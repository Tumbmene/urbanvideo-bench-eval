"""Trích xuất đáp án, tính Bootstrap 95% CI, kiểm định McNemar exact và xuất báo cáo Excel/Markdown."""

import glob
import os
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from configs.benchmark_config import (
    GROUP_OF_TASK,
    PAPER_SCORES_BY_MODEL,
    TASK_GROUPS,
    TASK_ORDER,
    VIDEO_SOURCES,
)


def extract_option_repo(text: str) -> Optional[str]:
    """Trích xuất chữ cái đáp án (A-H) theo định dạng giao thức repo UrbanVideo-Bench."""
    if not isinstance(text, str):
        return None
    m = re.search(r"Option\s*:?\s*\[?\s*\(?([A-H])\b", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    for pat in (r"^\s*\(?([A-H])[\.\)\]:]", r"\b([A-H])\b"):
        m = re.search(pat, text, flags=re.MULTILINE)
        if m:
            return m.group(1)
    return None


def bootstrap_ci(arr: np.ndarray, n_boot: int = 2000, seed: int = 0) -> str:
    if len(arr) == 0:
        return "[nan, nan]"
    rng = np.random.default_rng(seed)
    boot = arr[rng.integers(0, len(arr), (n_boot, len(arr)))].mean(axis=1) * 100
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return f"[{lo:.2f}, {hi:.2f}]"


def paired_ci(diff_arr: np.ndarray, n_boot: int = 2000, seed: int = 0) -> str:
    if len(diff_arr) == 0:
        return "[nan, nan]"
    rng = np.random.default_rng(seed)
    boot = diff_arr[rng.integers(0, len(diff_arr), (n_boot, len(diff_arr)))].mean(axis=1) * 100
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return f"[{lo:+.2f}, {hi:+.2f}]"


def load_scored_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["Question_id"] = df["Question_id"].astype(str)
    df = df.drop_duplicates(subset=["Question_id"], keep="last")
    df["pred"] = df["Output"].map(extract_option_repo)
    df["gt"] = df["answer"].map(extract_option_repo)
    df["correct"] = (df["pred"] == df["gt"]).astype(int)
    df["group"] = df["question_category"].map(GROUP_OF_TASK)
    df["source"] = df["video_id"].astype(str).str.split("_").str[0]
    return df


def _resolve_paper_scores(model_name: str) -> Dict[str, float]:
    """Tra cứu bảng điểm công bố gốc theo tên mô hình (tự bỏ qua hậu tố -crops1/-crops4)."""
    if model_name in PAPER_SCORES_BY_MODEL:
        return PAPER_SCORES_BY_MODEL[model_name]
    base_name = re.sub(r"-crops\d+$", "", model_name)
    return PAPER_SCORES_BY_MODEL.get(base_name, {})


def print_quick_eval(csv_path: str) -> None:
    """In tóm tắt điểm Overall, Macro, 4 nhóm năng lực và 3 nguồn video ngay sau khi chạy xong 1 tag."""
    df = load_scored_csv(csv_path)
    arr = df["correct"].to_numpy()
    overall = arr.mean() * 100
    macro = (df.groupby("question_category")["correct"].mean() * 100).mean()
    unparsed = int(df["pred"].isna().sum())

    g_scores = {g: df[df["group"] == g]["correct"].mean() * 100 for g in TASK_GROUPS}
    s_scores = {s: df[df["source"] == s]["correct"].mean() * 100 for s in VIDEO_SOURCES}

    print("\n" + "=" * 88, flush=True)
    print(f">>> KẾT QUẢ TỨC THÌ: {df['model'].iloc[0]} | Tag: {df['tag'].iloc[0]} (n={len(df)}, unparsed={unparsed})", flush=True)
    print(f"    Overall Accuracy : {overall:.2f}%  (95% CI: {bootstrap_ci(arr)})  |  Macro: {macro:.2f}%", flush=True)
    print(
        f"    4 Nhóm năng lực  : Recall={g_scores['Recall']:.2f}% | Perception={g_scores['Perception']:.2f}% | "
        f"Reasoning={g_scores['Reasoning']:.2f}% | Navigation={g_scores['Navigation']:.2f}%",
        flush=True,
    )
    print(
        f"    3 Nguồn video    : AerialVLN={s_scores['AerialVLN']:.2f}% | "
        f"EmbodiedCity={s_scores['EmbodiedCity']:.2f}% | RealWorld={s_scores['RealWorld']:.2f}%",
        flush=True,
    )
    print("=" * 88 + "\n", flush=True)


def generate_full_report(
    results_dir: str = "results/raw_predictions",
    split: str = "subset_1000",
    output_xlsx: Optional[str] = "results/summary/urbanvideo_bench_summary.xlsx",
    output_md: Optional[str] = "results/summary/urbanvideo_bench_report.md",
) -> None:
    """Tổng hợp 3 bảng báo cáo chuẩn cho toàn bộ mô hình & phương pháp trong results_dir."""
    pattern = os.path.join(results_dir, f"*__{split}.csv")
    all_files = sorted(glob.glob(pattern))
    if not all_files:
        raise FileNotFoundError(f"Không tìm thấy file kết quả nào khớp {pattern}")

    by_model: Dict[str, Dict[str, pd.DataFrame]] = {}
    for p in all_files:
        df = load_scored_csv(p)
        mname = str(df["model"].iloc[0])
        tag = str(df["tag"].iloc[0])
        by_model.setdefault(mname, {})[tag] = df

    all_t1, all_t2, all_t3 = [], [], []
    md_lines: List[str] = [f"# Báo cáo tổng hợp UrbanVideo-Bench (`{split}`)\n"]

    for mname in sorted(by_model.keys()):
        tag_map = by_model[mname]
        rows_t1, rows_t2, rows_t3 = [], [], []

        for tag, df in sorted(tag_map.items(), key=lambda x: (-x[1]["correct"].mean(), x[0])):
            arr = df["correct"].to_numpy()
            overall = round(arr.mean() * 100, 2)
            macro = round((df.groupby("question_category")["correct"].mean() * 100).mean(), 2)
            unparsed = int(df["pred"].isna().sum())
            frames_avg = round(df["n_frames"].mean(), 1) if "n_frames" in df.columns else 32.0
            infer_avg = round(df["infer_s"].mean(), 2) if "infer_s" in df.columns else 0.0

            r1 = {
                "model": mname,
                "tag": tag,
                "n": len(df),
                "unparsed": unparsed,
                "frames": frames_avg,
                "Overall (%)": overall,
                "95% CI": bootstrap_ci(arr),
                "Macro (%)": macro,
                "infer_s": infer_avg,
            }
            for g in ["Recall", "Perception", "Reasoning", "Navigation"]:
                r1[g] = round(df[df["group"] == g]["correct"].mean() * 100, 2)
            for s in VIDEO_SOURCES:
                r1[f"src:{s}"] = round(df[df["source"] == s]["correct"].mean() * 100, 2)
            rows_t1.append(r1)

            r2 = {"model": mname, "tag": tag}
            for t in TASK_ORDER:
                sub_t = df[df["question_category"] == t]
                r2[t] = round(sub_t["correct"].mean() * 100, 2) if len(sub_t) else float("nan")
            rows_t2.append(r2)

        if "uniform_32f" in tag_map:
            base_df = tag_map["uniform_32f"][["Question_id", "correct"]]
            for tag in sorted(tag_map.keys()):
                if tag == "uniform_32f":
                    continue
                m = pd.merge(base_df, tag_map[tag][["Question_id", "correct"]], on="Question_id", suffixes=("_u", "_m"))
                u = m["correct_u"].to_numpy()
                v = m["correct_m"].to_numpy()
                win = int(((v == 1) & (u == 0)).sum())
                lose = int(((v == 0) & (u == 1)).sum())
                pval = round(binomtest(win, win + lose, 0.5).pvalue, 4) if (win + lose) > 0 else 1.0
                rows_t3.append({
                    "model": mname,
                    "So sánh vs uniform_32f": tag,
                    "N chung": len(m),
                    "Delta (%)": round((v.mean() - u.mean()) * 100, 2),
                    "Paired 95% CI": paired_ci(v - u),
                    "Win / Lose": f"{win} / {lose}",
                    "McNemar exact p": pval,
                })

        t1_df = pd.DataFrame(rows_t1)
        t2_df = pd.DataFrame(rows_t2)
        t3_df = pd.DataFrame(rows_t3)
        all_t1.append(t1_df)
        all_t2.append(t2_df)
        all_t3.append(t3_df)

        section_header = f"\n## Model: `{mname}`\n"
        print("\n" + "=" * 100)
        print(f"BÁO CÁO CHUẨN URBANVIDEO-BENCH — MODEL: {mname}")
        print("=" * 100)
        print("\n[BẢNG 1] TỔNG HỢP THEO GIAO THỨC REPO (OVERALL, MACRO, 4 NHÓM & 3 NGUỒN VIDEO):")
        t1_md = t1_df.drop(columns=["model"]).to_markdown(index=False)
        print(t1_md)

        print("\n[BẢNG 2] CHI TIẾT 16 TASK:")
        t2_md = t2_df.drop(columns=["model"]).to_markdown(index=False)
        print(t2_md)

        md_lines.extend([
            section_header,
            "### Bảng 1: Tổng hợp theo giao thức Repo\n",
            t1_md,
            "\n### Bảng 2: Chi tiết 16 Task\n",
            t2_md,
        ])

        if len(t3_df):
            print("\n[BẢNG 3] KIỂM ĐỊNH MCNEMAR EXACT SO VỚI UNIFORM_32F:")
            t3_md = t3_df.drop(columns=["model"]).to_markdown(index=False)
            print(t3_md)
            md_lines.extend(["\n### Bảng 3: Kiểm định McNemar exact so với `uniform_32f`\n", t3_md])

        paper_ref = _resolve_paper_scores(mname)
        if paper_ref and "uniform_32f" in tag_map:
            df_u = tag_map["uniform_32f"]
            comp_rows = []
            for t in TASK_ORDER:
                sub_t = df_u[df_u["question_category"] == t]
                acc = round(sub_t["correct"].mean() * 100, 2) if len(sub_t) else float("nan")
                paper_acc = paper_ref.get(t, float("nan"))
                comp_rows.append({
                    "Task": t,
                    "n": len(sub_t),
                    "Thực đo (%)": acc,
                    "Paper gốc (%)": paper_acc,
                    "Chênh lệch": round(acc - paper_acc, 2),
                })
            comp_md = pd.DataFrame(comp_rows).to_markdown(index=False)
            print(f"\n[ĐỐI CHIẾU BÀI BÁO GỐC] {mname} (uniform_32f):")
            print(comp_md)
            md_lines.extend([f"\n### Đối chiếu với công bố gốc (`{mname}` — `uniform_32f`)\n", comp_md])

    if output_xlsx:
        os.makedirs(os.path.dirname(output_xlsx), exist_ok=True)
        with pd.ExcelWriter(output_xlsx) as writer:
            pd.concat(all_t1, ignore_index=True).to_excel(writer, sheet_name="Bang1_TongHop", index=False)
            pd.concat(all_t2, ignore_index=True).to_excel(writer, sheet_name="Bang2_16Tasks", index=False)
            if any(len(x) > 0 for x in all_t3):
                pd.concat(all_t3, ignore_index=True).to_excel(writer, sheet_name="Bang3_McNemar", index=False)
        print(f"\n>>> Đã xuất file Excel tổng hợp: {output_xlsx}", flush=True)

    if output_md:
        os.makedirs(os.path.dirname(output_md), exist_ok=True)
        with open(output_md, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")
        print(f">>> Đã xuất file báo cáo Markdown: {output_md}", flush=True)
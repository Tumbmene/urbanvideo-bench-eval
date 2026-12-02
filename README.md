# UrbanVideo-Bench Frame Selection Evaluation

Bộ mã nguồn tái lập và đối chiếu các chiến lược chọn khung hình (`uniform_32f`, `aks-clip-t0.3-e_32f`, `ktv-e_32f`, `mdp3-e_32f`) trên benchmark **UrbanVideo-Bench** cho các mô hình Video-LLM:
- `microsoft/Phi-3.5-vision-instruct` (`num_crops=1` và `num_crops=4` với bản vá tương thích `DynamicCache`, `SDPA` & chia lô CLIP cho GPU T4 x2)
- `llava-hf/LLaVA-NeXT-Video-7B-hf`
- `llava-hf/llava-onevision-qwen2-7b-ov-hf`

## 1. Cấu trúc thư mục

```text
urbanvideo-bench-eval/
├── configs/
│   ├── __init__.py
│   └── benchmark_config.py        # Prompt chuẩn repo, 16 tasks, 4 nhóm năng lực, tags & điểm bài báo gốc
├── data/
│   ├── subset_1000.txt            # Danh sách 1.000 Question_id của tập đánh giá
│   └── selections/                # 4 file JSON ánh xạ Question_id -> chỉ số khung hình 32f
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # Đọc MCQ.parquet, hợp nhất checkpoint, tải video HF & đọc 32 frames
│   ├── patches/
│   │   ├── __init__.py
│   │   └── phi35_patch.py         # Vá DynamicCache, prefill/decode, CLIP chunking & SDPA
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base_vlm.py            # Lớp cơ sở chuẩn hóa giao diện sinh đáp án cho mọi VLM
│   │   ├── phi35_vision.py        # Wrapper cho microsoft/Phi-3.5-vision-instruct
│   │   ├── llava_next_video.py    # Wrapper cho llava-hf/LLaVA-NeXT-Video-7B-hf
│   │   └── llava_onevision.py     # Wrapper cho llava-hf/llava-onevision-qwen2-7b-ov-hf
│   ├── runner.py                  # Vòng lặp suy luận, lưu checkpoint liên tục & tự ngắt trước mốc 12h
│   └── evaluator.py               # Trích xuất đáp án, Bootstrap 95% CI, McNemar exact & xuất báo cáo
├── scripts/
│   ├── prepare_data.py            # CLI kiểm tra độ đầy đủ dữ liệu & tải video bổ sung
│   ├── run_eval.py                # CLI chạy thực nghiệm trên GPU
│   └── generate_report.py         # CLI tổng hợp 3 bảng chuẩn & đối chiếu bài báo gốc
└── results/
    ├── raw_predictions/           # Lưu CSV dự đoán từng mô hình/phương pháp (được .gitignore bỏ qua)
    └── summary/                   # Lưu báo cáo tổng hợp đẩy lên GitHub (.md, .xlsx)
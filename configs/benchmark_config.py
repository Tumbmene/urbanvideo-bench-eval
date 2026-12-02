"""Cấu hình chuẩn cho thực nghiệm đánh giá trên UrbanVideo-Bench."""

HF_DATASET_REPO = "EmbodiedCity/UrbanVideo-Bench"

DEFAULT_TAGS = [
    "uniform_32f",
    "aks-clip-t0.3-e_32f",
    "ktv-e_32f",
    "mdp3-e_32f",
]

# Prompt gốc từ repository chính thức của UrbanVideo-Bench
REPO_PROMPT_HEADER = (
    "This video (captured into multiple frames of images as follows) presents the perception "
    "data of an agent moving in the environment from a first person perspective. Please answer "
    "the following questions: \n"
    "The template for the answer is: \n"
    "Option: []; Reason: []\n"
    "where the Option only outputs one option from 'A' to 'E' here, do not output redundant "
    "content. Reason explains why you choose this option."
)

# Thứ tự chuẩn 16 tác vụ của UrbanVideo-Bench
TASK_ORDER = [
    "Trajectory Captioning",
    "Sequence Recall",
    "Object Recall",
    "Scene Recall",
    "Start/End Position",
    "Proximity",
    "Duration",
    "Landmark Position",
    "Goal Detection",
    "Cognitive Map",
    "Causal",
    "Counterfactual",
    "Association Reasoning",
    "Progress Evaluation",
    "High-level Planning",
    "Action Generation",
]

# Phân chia 4 nhóm năng lực chính
TASK_GROUPS = {
    "Recall": TASK_ORDER[0:5],
    "Perception": TASK_ORDER[5:10],
    "Reasoning": TASK_ORDER[10:13],
    "Navigation": TASK_ORDER[13:16],
}

GROUP_OF_TASK = {task: group for group, tasks in TASK_GROUPS.items() for task in tasks}

VIDEO_SOURCES = ["AerialVLN", "EmbodiedCity", "RealWorld"]


def parse_paper_row(overall: float, task_scores: list[float]) -> dict[str, float]:
    """Chuyển điểm Overall và danh sách 16 điểm task (theo đúng thứ tự TASK_ORDER) thành dict tham chiếu."""
    assert len(task_scores) == len(TASK_ORDER), (
        f"Cần đủ {len(TASK_ORDER)} điểm task, hiện có {len(task_scores)}."
    )
    row = {
        "Overall": overall,
        "Macro": round(sum(task_scores) / len(task_scores), 2),
    }
    row.update(dict(zip(TASK_ORDER, task_scores)))
    return row


# Bảng điểm công bố gốc trên toàn bộ UrbanVideo-Bench (32 frames) cho từng mô hình
PAPER_SCORES_BY_MODEL: dict[str, dict[str, float]] = {
    "Phi-3.5-vision-instruct": parse_paper_row(
        overall=38.70,
        task_scores=[
            67.0, 57.1, 57.5, 64.9, 45.1,  # Recall (5 tasks)
            48.7, 45.5, 49.2, 17.0, 52.1,  # Perception (5 tasks)
            51.8, 34.8, 13.9,              # Reasoning (3 tasks)
            33.2, 59.7, 15.6,              # Navigation (3 tasks)
        ],
    ),
    # Khi có số từ bảng bài báo gốc cho 2 mô hình dưới, chỉ cần thay {} bằng parse_paper_row(overall=..., task_scores=[...]):
    "llava-onevision-qwen2-7b-ov-hf": {},
    "LLaVA-NeXT-Video-7B-hf": {},
}

# Giữ biến cũ để tương thích ngược
PAPER_PHI35_32F_SCORES = PAPER_SCORES_BY_MODEL["Phi-3.5-vision-instruct"]
import os
import json
import csv
from collections import defaultdict, Counter

import torch
import torch.nn as nn
from tqdm import tqdm

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel


# ==================================================
# 0) 配置
# ==================================================
BASE_MODEL_PATH = "Qwen2.5-7B-Instruct"

LORA_DIR = "./output/controller_curve_prior_lora_delta_cov"
ORDINAL_HEAD_PATH = os.path.join(LORA_DIR, "ordinal_head.pt")

SEGMENTS_JSONL = "/mnt/bf2752f5-f401-4e2c-87ab-2d0e553e6201/lxs/Video_Reasoning/data/FakeTT/train_segments_understanding.jsonl"
VIDEO_META_CSV = "/mnt/bf2752f5-f401-4e2c-87ab-2d0e553e6201/lxs/Video_Reasoning/data/FakeTT/train.csv"

OUTPUT_PRED_JSONL = "/mnt/bf2752f5-f401-4e2c-87ab-2d0e553e6201/lxs/Video_Reasoning/data/FakeTT/train_segment_intensity_predictions.jsonl"
OUTPUT_STAGE_DIST_JSON = "/mnt/bf2752f5-f401-4e2c-87ab-2d0e553e6201/lxs/Video_Reasoning/data/FakeTT/train_stage_intensity_distribution.json"

NUM_CLASSES = 5
NUM_THRESHOLDS = NUM_CLASSES - 1


# ==================================================
# 1) 模型加载
# ==================================================
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    device_map="auto",
    trust_remote_code=True,
    quantization_config=bnb,
)

model = PeftModel.from_pretrained(base_model, LORA_DIR)
model.eval()
device = model.device


# ==================================================
# 2) Auto-threshold Ordinal Head
# ==================================================
class AutoThresholdHead(nn.Module):
    def __init__(self, hidden_size: int, num_thresholds: int):
        super().__init__()
        self.score = nn.Linear(hidden_size, 1, bias=True)
        self.delta = nn.Parameter(torch.zeros(num_thresholds))

    def get_thresholds(self):
        return torch.cumsum(torch.nn.functional.softplus(self.delta), dim=0)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        s = self.score(h).squeeze(-1)
        t = self.get_thresholds()
        return s.unsqueeze(-1) - t


ckpt = torch.load(ORDINAL_HEAD_PATH, map_location="cpu")
hidden_size = ckpt["hidden_size"]

ordinal_head = AutoThresholdHead(hidden_size, NUM_THRESHOLDS)
ordinal_head.load_state_dict(ckpt["state_dict"], strict=False)
ordinal_head = ordinal_head.to(device).to(torch.float32).eval()


# ==================================================
# 3) 读取 video meta（csv）
# ==================================================
def load_video_meta(csv_path):
    meta = {}
    with open(csv_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            vid = (r.get("video_id") or "").strip()
            if not vid:
                continue
            meta[vid] = {
                "title": (r.get("title") or "").strip(),
                "text": (r.get("text") or "").strip(),
            }
    return meta


video_meta = load_video_meta(VIDEO_META_CSV)


# ==================================================
# 4) 读取 segments
# ==================================================
segments = []
with open(SEGMENTS_JSONL, encoding="utf-8") as f:
    for line in f:
        try:
            segments.append(json.loads(line))
        except:
            pass


# ==================================================
# 5) Prompt 构造
# ==================================================
PROMPT_SUFFIX = (
    "你是弹幕评论激烈程度预测器。\n"
    "请判断该视频片段中，观众评论的激烈程度。\n"
    "要大胆预测0和4，不要局限中间状态。\n"
    "你必须只输出一个整数：0/1/2/3/4\n"
)


def build_rich_input(seg, meta):
    ve = seg.get("video_explanation", {}) or {}
    segment = seg.get("segment", {}) or {}

    idx = segment.get("index", 0)
    total = max(segment.get("total", 1), 1)
    rel = (idx + 0.5) / total

    core = ve.get("core_message", "")
    emo = ve.get("emotion_or_tone", "")
    narrative = ve.get("narrative_stage", "")

    triggers = ve.get("potential_comment_triggers", [])
    trigger_text = "\n".join(
        f"- {t.get('trigger_point')}（{t.get('why_it_triggers')}）"
        for t in triggers[:5]
        if isinstance(t, dict)
    ) or "无明显触发点"

    return f"""
【视频整体信息】
- 标题：{meta.get('title', '')}

【当前阶段】
- 阶段索引：{idx + 1}/{total}
- 相对位置：{rel:.2f}
- 叙事阶段：{narrative}

【视频语义】
- 核心内容：{core}
- 情绪/语气：{emo}

【可能引发评论的点】
{trigger_text}

【视频文本信息】
{meta.get('text', '')}
""".strip(), idx, rel


# ==================================================
# 6) 预测函数
# ==================================================
@torch.no_grad()
def predict(prompt_text: str) -> int:
    try:
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        out = model(**inputs, output_hidden_states=True)

        h = out.hidden_states[-1][:, -1, :].float()
        logits = ordinal_head(h)[0]

        # ⚠️ 保留你原来的 controller bias
        BIAS = torch.tensor([-1.0, -0.6, 0.0, 0.4], device=logits.device)
        logits = logits + BIAS

        return int((logits > 0).sum().item())
    except:
        return 2


# ==================================================
# 7) 主推理 + 阶段统计
# ==================================================
records = []
stage_counter = defaultdict(Counter)

print(f"✅ segments loaded: {len(segments)}")

for seg in tqdm(segments, desc="Predicting per-segment intensity"):
    vid = seg.get("video_id")
    if vid not in video_meta:
        continue

    meta = video_meta[vid]
    rich, stage_idx, rel = build_rich_input(seg, meta)

    prompt = (
        "### 指令:\n预测弹幕激烈程度\n\n"
        f"### 输入:\n{rich}\n\n"
        f"### 输出:\n{PROMPT_SUFFIX}"
    )

    pred = predict(prompt)

    stage_counter[stage_idx][pred] += 1

    records.append({
        "video_id": vid,
        "stage_index": stage_idx,
        "relative_position": round(rel, 4),
        "pred": pred,
    })


# ==================================================
# 8) 保存逐 segment 预测
# ==================================================
with open(OUTPUT_PRED_JSONL, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ==================================================
# 9) 计算 & 输出阶段占比
# ==================================================
stage_dist = {}

print("\n== 每个阶段的弹幕激烈程度占比 ==")

for stage, cnt in sorted(stage_counter.items()):
    total = sum(cnt.values())
    dist = {str(k): round(v / total, 4) for k, v in cnt.items()}
    stage_dist[str(stage)] = dist
    print(f"Stage {stage}: {dist}")

with open(OUTPUT_STAGE_DIST_JSON, "w", encoding="utf-8") as f:
    json.dump(stage_dist, f, ensure_ascii=False, indent=2)

print("\n✅ 完成")
print(f"- 逐 segment 预测：{OUTPUT_PRED_JSONL}")
print(f"- 阶段激烈程度分布：{OUTPUT_STAGE_DIST_JSON}")

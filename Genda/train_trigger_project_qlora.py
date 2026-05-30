import os
import re
import csv
import json
import random
from dataclasses import dataclass
from typing import List, Dict, Any

import torch
import torch.nn as nn

from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ==================================================
# 0) 路径配置
# ==================================================
BASE_MODEL_PATH = "Qwen2.5-7B-Instruct"

TRAIN_DATA_PATH = ""
SEGMENTS_JSONL = ""
VIDEO_META_CSV = ""

OUTPUT_DIR = ""
ORDINAL_HEAD_PATH = os.path.join(OUTPUT_DIR, "ordinal_head.pt")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================================================
# 1) 超参
# ==================================================
MAX_LENGTH = 896
BATCH_SIZE = 2
GRAD_ACCUM = 8
LR = 4e-5
EPOCHS = 2
DTYPE = torch.float16
SEED = 42

NUM_CLASSES = 5
NUM_THRESHOLDS = NUM_CLASSES - 1   # 4

LAMBDA_COV = 0.2                   # coverage 权重

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ==================================================
# 2) QLoRA 初始化
# ==================================================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=DTYPE,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL_PATH,
    use_fast=False,
    trust_remote_code=True,
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    device_map="auto",
    trust_remote_code=True,
    quantization_config=bnb_config,
)

base_model = prepare_model_for_kbit_training(base_model)
base_model.config.use_cache = False

model = get_peft_model(
    base_model,
    LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
)
model.print_trainable_parameters()

# ==================================================
# 3) meta & segments
# ==================================================
def load_video_meta(csv_path):
    meta = {}
    with open(csv_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            bvid = (r.get("bvid") or "").strip()
            if not bvid:
                continue
            meta[bvid] = {
                "title": (r.get("title") or "").strip(),
                "view_count": int(float(r.get("view_count", 0) or 0)),
            }
    return meta

def load_segments(path):
    segs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                segs.append(json.loads(line))
            except:
                pass
    return segs

video_meta = load_video_meta(VIDEO_META_CSV)
segments = load_segments(SEGMENTS_JSONL)

# ==================================================
# 4) utils
# ==================================================
REL_RE = re.compile(r"相对位置：([0-9.]+)")

def parse_rel(text):
    m = REL_RE.search(text or "")
    return float(m.group(1)) if m else 0.5

def heat_level_binary(v):
    return "高热度视频" if v >= 1_000_000 else "低热度视频"

def y_to_ordinal(y: int) -> torch.Tensor:
    """
    y in {0..4} -> [4] binary targets
    """
    return torch.tensor(
        [1.0 if y > k else 0.0 for k in range(NUM_THRESHOLDS)],
        dtype=torch.float32,
    )

# ==================================================
# 5) 构造训练集
# ==================================================
raw_ds = load_dataset("json", data_files=TRAIN_DATA_PATH, split="train")
usable_n = min(len(raw_ds), len(segments))
print(f"✅ train size: {usable_n}")

processed = []

for i in range(usable_n):
    ex = raw_ds[i]
    y = int(ex["output"])

    seg = segments[i]
    meta = video_meta.get(seg.get("bvid", ""), {"title": "", "view_count": 0})
    rel = parse_rel(ex.get("input", ""))

    ve = seg.get("video_explanation", {}) or {}
    core = (ve.get("core_message") or "").strip()
    emo = (ve.get("emotion_or_tone") or "").strip()

    rich_input = f"""
【时间与热度】
- 相对位置：{rel:.2f}
- 视频热度类型：{heat_level_binary(meta['view_count'])}

【视频信息】
- 标题：{meta['title']}

【视频语义信息】
- 核心信息：{core}
- 情绪/语气：{emo}

【原始输入】
{ex["input"]}
""".strip()

    prompt = (
        f"### 指令:\n{ex['instruction']}\n\n"
        f"### 输入:\n{rich_input}\n\n"
        f"### 输出:\n你必须只输出一个整数：0/1/2/3/4\n"
    )

    ids = tokenizer(
        prompt,
        truncation=True,
        max_length=MAX_LENGTH,
        add_special_tokens=False,
    )

    processed.append({
        "input_ids": ids["input_ids"],
        "attention_mask": ids["attention_mask"],
        "labels": y_to_ordinal(y),   # Tensor
    })

train_ds = Dataset.from_list(processed)

# ==================================================
# 6) DataCollator
# ==================================================
@dataclass
class OrdinalCollator:
    tokenizer: Any

    def __call__(self, features):
        batch = self.tokenizer.pad(
            {
                "input_ids": [f["input_ids"] for f in features],
                "attention_mask": [f["attention_mask"] for f in features],
            },
            return_tensors="pt",
        )

        # ✅ 关键修复点
        labels = torch.tensor(
            [f["labels"] for f in features],
            dtype=torch.float32
        )
        batch["labels"] = labels

        return batch

# ==================================================
# 7) Delta 单调 Ordinal Head
# ==================================================
class DeltaOrdinalHead(nn.Module):
    """
    score(x) - cumsum(softplus(delta))
    """
    def __init__(self, hidden_size, num_thresholds):
        super().__init__()
        self.score = nn.Linear(hidden_size, 1, bias=False)
        self.delta = nn.Parameter(torch.zeros(num_thresholds))

    def forward(self, h):
        s = self.score(h).squeeze(-1)               # [B]
        thresholds = torch.cumsum(
            torch.nn.functional.softplus(self.delta),
            dim=0
        )                                           # [K-1]
        return s.unsqueeze(-1) - thresholds         # [B, K-1]

# ==================================================
# 8) Trainer（Delta + Coverage）
# ==================================================
class OrdinalTrainer(Trainer):
    def __init__(self, *args, ordinal_head, **kwargs):
        super().__init__(*args, **kwargs)
        self.ordinal_head = ordinal_head
        self.bce = nn.BCEWithLogitsLoss()

        # coverage target（不是 buffer）
        self.target_p = torch.linspace(0.2, 0.8, NUM_THRESHOLDS)

    def compute_loss(self, model, inputs, **kwargs):
        labels = inputs.pop("labels")
        out = model(**inputs, output_hidden_states=True)

        h = out.hidden_states[-1][:, -1, :].float()
        logits = self.ordinal_head(h)

        loss_ord = self.bce(logits, labels)

        # coverage
        p = torch.sigmoid(logits)
        mean_p = p.mean(dim=0)
        target_p = self.target_p.to(logits.device)
        loss_cov = ((mean_p - target_p) ** 2).mean()

        return loss_ord + LAMBDA_COV * loss_cov

# ==================================================
# 9) 训练
# ==================================================
hidden_size = model.base_model.model.config.hidden_size
ordinal_head = DeltaOrdinalHead(hidden_size, NUM_THRESHOLDS).to(model.device)

trainer = OrdinalTrainer(
    model=model,
    ordinal_head=ordinal_head,
    args=TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        num_train_epochs=EPOCHS,
        fp16=True,
        logging_steps=20,
        save_steps=500,
        save_total_limit=2,
        optim="paged_adamw_8bit",
        remove_unused_columns=False,
        report_to="none",
        seed=SEED,
    ),
    train_dataset=train_ds,
    data_collator=OrdinalCollator(tokenizer),
)

trainer.train()

# ==================================================
# 10) 保存
# ==================================================
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

torch.save(
    {
        "state_dict": ordinal_head.state_dict(),
        "hidden_size": hidden_size,
        "num_thresholds": NUM_THRESHOLDS,
    },
    ORDINAL_HEAD_PATH,
)

print("✅ Delta 单调 + Coverage Ordinal 训练完成")
print(f"📁 输出目录: {OUTPUT_DIR}")

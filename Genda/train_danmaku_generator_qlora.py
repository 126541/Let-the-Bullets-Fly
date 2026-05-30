import os
import json
import random
import re
from dataclasses import dataclass
from typing import Dict, Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ==================================================
# 0) 路径配置
# ==================================================
BASE_MODEL = "Qwen2.5-7B-Instruct"

SEGMENTS_JSONL = ""
LEVEL_JSONL = ""

OUTPUT_DIR = ""

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================================================
# 1) 超参
# ==================================================
MAX_LENGTH = 1024
BATCH_SIZE = 2
GRAD_ACCUM = 8
LR = 2e-4
EPOCHS = 2
SEED = 42


LAMBDA_LEVEL = 0.35
LAMBDA_STANCE = 0.35


ENABLE_STANCE_OVERSAMPLE = True
OVERSAMPLE_TARGET = None  

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ==================================================
# 2) QLoRA 初始化
# ==================================================
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    trust_remote_code=True,
    quantization_config=bnb,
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
# 3) 读取数据
# ==================================================
level_data = []
with open(LEVEL_JSONL, encoding="utf-8") as f:
    for line in f:
        level_data.append(json.loads(line))

segments = []
with open(SEGMENTS_JSONL, encoding="utf-8") as f:
    for line in f:
        segments.append(json.loads(line))

usable_n = min(len(level_data), len(segments))
print(f"✅ usable samples: {usable_n}")

# ==================================================
# 4) 构造训练样本：prompt + answer + level + stance
# ==================================================
LEVEL_DESC = {
    0: "几乎无争议，基本没人发弹幕",
    1: "轻微讨论，语气较平和",
    2: "正常讨论，有态度但克制",
    3: "明显争议，观点对立",
    4: "非常激烈，情绪强烈甚至引战",
}

REL_RE = re.compile(r"相对位置：([0-9.]+)")

def parse_rel(text: str) -> str:
    m = REL_RE.search(text or "")
    return m.group(1) if m else "0.5"

# -----------------------------
# 立场标签（弱监督）
# 0: 支持/认同   1: 反对/否定   2: 中立/解释   3: 调侃/玩梗
# -----------------------------
STANCE2ID = {"pro": 0, "con": 1, "neu": 2, "meme": 3}
ID2STANCE = {v: k for k, v in STANCE2ID.items()}

PRO_WORDS = ["支持", "赞成", "说得对", "确实", "同意", "没毛病", "顶", "👍", "有道理", "支持一下"]
CON_WORDS = ["反对", "不同意", "胡说", "扯", "离谱", "别洗", "笑死", "滚", "假的", "造谣", "你在逗我"]
NEU_WORDS = ["科普", "解释", "原来", "所以", "意思是", "背景", "事实", "来源", "细说", "求证"]
MEME_WORDS = ["草", "哈哈", "笑死", "awsl", "绷不住", "??", "xswl", "666", "233", "梗", "已阅", "一言为定"]

def infer_stance(text: str) -> int:
    t = (text or "").strip()
    if not t:
        return STANCE2ID["neu"]

    # 简单规则：命中哪个词表更多就算哪个；否则中立
    score = {"pro": 0, "con": 0, "neu": 0, "meme": 0}
    for w in PRO_WORDS:
        if w in t: score["pro"] += 1
    for w in CON_WORDS:
        if w in t: score["con"] += 1
    for w in NEU_WORDS:
        if w in t: score["neu"] += 1
    for w in MEME_WORDS:
        if w in t: score["meme"] += 1

    # 如果“玩梗”命中很多，优先 meme
    best = max(score, key=score.get)
    if score[best] == 0:
        return STANCE2ID["neu"]
    return STANCE2ID[best]

records = []

for i in range(usable_n):
    seg = segments[i]
    lvl = int(level_data[i]["output"])  # 你这里的 0..4

    ve = seg.get("video_explanation", {}) or {}
    core = ve.get("core_message", "")
    emo = ve.get("emotion_or_tone", "")
    triggers = ve.get("danmaku_triggers", []) or []

    trigger_text = "\n".join(
        f"- {t.get('trigger_point','')}"
        for t in triggers[:5]
        if isinstance(t, dict)
    ) or "无明显触发点"

    danmakus = seg.get("danmaku", []) or []
    if not danmakus:
        continue

    rel = parse_rel(level_data[i].get("input", ""))

    for dm in danmakus:
        text = (dm.get("text", "") or "").strip()
        if not text:
            continue

        stance_id = infer_stance(text)

        # 训练时：在 prompt 中显式要求“立场多样化”
        prompt = f"""
你是一个真实的 B 站用户。请根据视频片段信息发送一条弹幕。
注意：同一强度下弹幕立场要多样化（支持/反对/中立科普/玩梗都可能），像真实评论区一样。

【视频标题】
{seg.get("video_title","")}

【视频内容】
{core}

【情绪/语气】
{emo}

【可能引发弹幕的点】
{trigger_text}

【时间信息】
- 相对位置：{rel}

【弹幕强度/数量等级】
{lvl}（{LEVEL_DESC[lvl]}）

【输出要求】
- 像真实用户
- 不要解释
- 只输出一条弹幕
""".strip()

        records.append({
            "prompt": prompt,
            "answer": text,
            "level": lvl,
            "stance": stance_id,
        })

print(f"✅ raw training samples: {len(records)}")

# ==================================================
# 4.1) stance 过采样（可选）
# ==================================================
def oversample_by_stance(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    buckets = {k: [] for k in STANCE2ID.values()}
    for it in items:
        buckets[it["stance"]].append(it)

    counts = {k: len(v) for k, v in buckets.items()}
    max_c = max(counts.values()) if OVERSAMPLE_TARGET is None else OVERSAMPLE_TARGET
    out = []

    for sid, lst in buckets.items():
        if len(lst) == 0:
            continue
        out.extend(lst)
        if len(lst) < max_c:
            need = max_c - len(lst)
            out.extend(random.choices(lst, k=need))

    random.shuffle(out)
    print("✅ stance counts before:", counts)
    print("✅ stance counts after :", {k: sum(1 for x in out if x["stance"] == k) for k in buckets.keys()})
    return out

if ENABLE_STANCE_OVERSAMPLE:
    records = oversample_by_stance(records)

print(f"✅ final training samples: {len(records)}")

# ==================================================
# 5) Tokenize（同时带上 level / stance 标签）
# ==================================================
def tokenize(ex: Dict[str, Any]) -> Dict[str, Any]:
    p = tokenizer(ex["prompt"], add_special_tokens=False)
    a = tokenizer(ex["answer"], add_special_tokens=False)

    input_ids = p["input_ids"] + a["input_ids"] + [tokenizer.eos_token_id]
    labels = [-100] * len(p["input_ids"]) + a["input_ids"] + [tokenizer.eos_token_id]

    input_ids = input_ids[:MAX_LENGTH]
    labels = labels[:MAX_LENGTH]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "level": int(ex["level"]),
        "stance": int(ex["stance"]),
    }

dataset = Dataset.from_list(records).map(tokenize, remove_columns=["prompt", "answer"])

# ==================================================
# 6) DataCollator：pad + 把 level/stance 堆叠成 tensor
# ==================================================
@dataclass
class ThreeHeadCollator:
    tokenizer: Any
    pad_to_multiple_of: int = 8

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # -------------------------
        # 1) pad input_ids / attention_mask
        # -------------------------
        batch_inputs = self.tokenizer.pad(
            {
                "input_ids": [f["input_ids"] for f in features],
                "attention_mask": [f["attention_mask"] for f in features],
            },
            padding=True,
            return_tensors="pt",
            pad_to_multiple_of=self.pad_to_multiple_of,
        )

        # -------------------------
        # 2) 手动 pad labels（用 -100）
        # -------------------------
        max_len = batch_inputs["input_ids"].size(1)

        labels = []
        for f in features:
            l = f["labels"]
            if len(l) < max_len:
                l = l + [-100] * (max_len - len(l))
            else:
                l = l[:max_len]
            labels.append(l)

        batch_inputs["labels"] = torch.tensor(labels, dtype=torch.long)

        # -------------------------
        # 3) level / stance
        # -------------------------
        batch_inputs["level"] = torch.tensor(
            [int(f["level"]) for f in features], dtype=torch.long
        )
        batch_inputs["stance"] = torch.tensor(
            [int(f["stance"]) for f in features], dtype=torch.long
        )

        return batch_inputs

# ==================================================
# 7) 三头模型：LM + level head + stance head
# ==================================================
class ThreeHeadTrainer(Trainer):
    def __init__(self, *args, num_levels=5, num_stances=4, **kwargs):
        super().__init__(*args, **kwargs)

        hidden = self.model.base_model.model.config.hidden_size

        # 额外两个头（放 float32 更稳定）
        self.level_head = nn.Linear(hidden, num_levels).to(self.model.device).to(torch.float32)
        self.stance_head = nn.Linear(hidden, num_stances).to(self.model.device).to(torch.float32)

        # stance class weight（反频率）让立场更均衡
        # 这里用训练数据统计（dataset 已经 oversample 过的话就会更均衡；不 oversample 时更关键）
        stance_counts = [0] * num_stances
        for x in dataset:
            stance_counts[int(x["stance"])] += 1
        stance_counts = torch.tensor(stance_counts, dtype=torch.float32)
        stance_w = (stance_counts.sum() / torch.clamp(stance_counts, min=1.0))
        stance_w = stance_w / stance_w.mean()
        self.registered_stance_weight = stance_w.to(self.model.device)

        level_counts = [0] * num_levels
        for x in dataset:
            level_counts[int(x["level"])] += 1
        level_counts = torch.tensor(level_counts, dtype=torch.float32)
        level_w = (level_counts.sum() / torch.clamp(level_counts, min=1.0))
        level_w = level_w / level_w.mean()
        self.registered_level_weight = level_w.to(self.model.device)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # 取出额外标签
        level = inputs.pop("level")      # [B]
        stance = inputs.pop("stance")    # [B]

        # 1) LM loss（生成弹幕）
        outputs = model(**inputs, output_hidden_states=True)
        lm_loss = outputs.loss

        # 2) 取 hidden 做分类（用最后 token hidden；也可以换成均值池化）
        h = outputs.hidden_states[-1][:, -1, :]         # [B, H]
        h = h.float()

        # level logits / stance logits
        level_logits = self.level_head(h)               # [B,5]
        stance_logits = self.stance_head(h)             # [B,4]

        # 分类损失：加权 CE（更贴真实分布/更均衡）
        level_loss = F.cross_entropy(
            level_logits,
            level.to(level_logits.device),
            weight=self.registered_level_weight,
        )
        stance_loss = F.cross_entropy(
            stance_logits,
            stance.to(stance_logits.device),
            weight=self.registered_stance_weight,
        )

        loss = lm_loss + LAMBDA_LEVEL * level_loss + LAMBDA_STANCE * stance_loss

        if return_outputs:
            return loss, outputs
        return loss

    def save_model(self, output_dir: str = None, _internal_call: bool = False):
        super().save_model(output_dir, _internal_call=_internal_call)
        out = output_dir or self.args.output_dir
        # 单独保存两个头（LoRA 保存不包含它们）
        torch.save(
            {
                "level_head": self.level_head.state_dict(),
                "stance_head": self.stance_head.state_dict(),
                "level_weight": self.registered_level_weight.detach().cpu(),
                "stance_weight": self.registered_stance_weight.detach().cpu(),
            },
            os.path.join(out, "three_head_aux.pt")
        )

# ==================================================
# 8) 训练
# ==================================================
trainer = ThreeHeadTrainer(
    model=model,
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
        report_to="none",
        remove_unused_columns=False,
        seed=SEED,
        group_by_length=True,
    ),
    train_dataset=dataset,
    data_collator=ThreeHeadCollator(tokenizer=tokenizer, pad_to_multiple_of=8),
)

trainer.train()

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("✅ 三头联合训练完成（LM + level + stance）")
print(f"📁 输出目录: {OUTPUT_DIR}")
print(f"🧠 额外头权重: {os.path.join(OUTPUT_DIR, 'three_head_aux.pt')}")

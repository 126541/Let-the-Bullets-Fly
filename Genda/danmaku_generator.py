import os
import json
import random
import torch
from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel


# ==================================================
# 0) 配置
# ==================================================
BASE_MODEL = "Qwen2.5-7B-Instruct"
LORA_DIR = "./output/danmaku_generator_lora"

SEGMENTS_JSONL = "/mnt/bf2752f5-f401-4e2c-87ab-2d0e553e6201/lxs/Video_Reasoning/data/FakeTT/train_segments_understanding.jsonl"
INTENSITY_JSONL = "/mnt/bf2752f5-f401-4e2c-87ab-2d0e553e6201/lxs/Video_Reasoning/data/FakeTT/train_segment_intensity_predictions.jsonl"

OUTPUT_JSONL = "/mnt/bf2752f5-f401-4e2c-87ab-2d0e553e6201/lxs/Video_Reasoning/data/FakeTT/train_danmaku_generation.jsonl"

MAX_NEW_TOKENS = 30
TEMPERATURE = 0.9
TOP_P = 0.9
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)


# ==================================================
# 1) 加载模型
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

model = PeftModel.from_pretrained(base_model, LORA_DIR)
model.eval()
device = model.device

print("✅ Model loaded")


# ==================================================
# 2) 读取 segments（按 video_id + stage_index 建索引）
# ==================================================
segment_map = {}
with open(SEGMENTS_JSONL, encoding="utf-8") as f:
    for line in f:
        seg = json.loads(line)
        vid = seg.get("video_id")
        idx = seg.get("segment", {}).get("index")
        if vid is not None and idx is not None:
            segment_map[(vid, idx)] = seg

print(f"✅ segments loaded: {len(segment_map)}")


# ==================================================
# 3) 读取强度预测
# ==================================================
intensity_records = []
with open(INTENSITY_JSONL, encoding="utf-8") as f:
    for line in f:
        intensity_records.append(json.loads(line))

print(f"✅ intensity records loaded: {len(intensity_records)}")


# ==================================================
# 4) 弹幕条数策略（保持不变）
# ==================================================
LEVEL_TO_COUNT = {
    0: (0, 0),
    1: (1, 5),
    2: (5, 10),
    3: (10, 20),
    4: (20, 50),
}

LEVEL_DESC = {
    0: "几乎无争议，基本没人发弹幕",
    1: "轻微讨论，语气较平和",
    2: "正常讨论，有态度但克制",
    3: "明显争议，很多人发表评论",
    4: "非常激烈，非常多的人大量发言",
}


# ==================================================
# 5) Prompt 构造（已适配新 segment 结构）
# ==================================================
def build_prompt(seg, level, rel):
    ve = seg.get("video_explanation", {}) or {}

    core = ve.get("core_message", "")
    emo = ve.get("emotion_or_tone", "")

    triggers = ve.get("potential_comment_triggers", [])
    trigger_text = "\n".join(
        f"- {t.get('trigger_point')}：{t.get('why_it_triggers')}"
        for t in triggers[:5]
        if isinstance(t, dict)
    ) or "无明显触发点"

    return f"""
你是一个真实的 B 站用户，请根据视频片段信息发送一条弹幕。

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

【弹幕激烈程度】
{level}（{LEVEL_DESC[level]}）

【要求】
- 从以下职业随机选择一个身份进行回复，不要总是重复同一职业
- 职业：教师，大学教授，科学家，医生，心理学家，历史学家，社会学家，图书管理员，哲学家，语言学家，律师，经济学家，记者，自媒体博主，软件工程师，人工智能研究员，普通市民
- 必须遵循选中职业的口吻
- 像真实用户
- 输出的弹幕不要出现重复内容
- 不要解释
- 只输出一条弹幕
""".strip()


# ==================================================
# 6) 生成函数
# ==================================================
@torch.no_grad()
def generate_danmaku(prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    out = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        eos_token_id=tokenizer.eos_token_id,
    )

    text = tokenizer.decode(out[0], skip_special_tokens=True)
    return text.replace(prompt, "").strip()


# ==================================================
# 7) 主循环（逐条强度记录生成）
# ==================================================
with open(OUTPUT_JSONL, "w", encoding="utf-8") as fout:
    for rec in tqdm(intensity_records, desc="Generating danmakus"):
        vid = rec["video_id"]
        stage_idx = rec["stage_index"]
        level = int(rec["pred"])
        rel = rec["relative_position"]

        seg = segment_map.get((vid, stage_idx))
        if seg is None:
            continue

        min_c, max_c = LEVEL_TO_COUNT[level]
        n = random.randint(min_c, max_c)

        danmakus = []
        if n > 0:
            prompt = build_prompt(seg, level, rel)
            for _ in range(n):
                dm = generate_danmaku(prompt)
                if dm:
                    danmakus.append(dm)

        fout.write(json.dumps({
            "video_id": vid,
            "stage_index": stage_idx,
            "relative_position": rel,
            "level": level,
            "generated_count": len(danmakus),
            "generated_danmakus": danmakus,
        }, ensure_ascii=False) + "\n")

        fout.flush()  # ⭐ 实时落盘

print(f"\n✅ 弹幕生成完成，结果已保存至 {OUTPUT_JSONL}")

import os
import json
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from decord import VideoReader, cpu
from PIL import Image
import torch

from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor
)

# ==================================================
# 1. 全局配置
# ==================================================

MODEL_PATH = "Qwen2.5-VL-7B-Instruct"

TRAIN_CSV = "/mnt/bf2752f5-f401-4e2c-87ab-2d0e553e6201/lxs/Video_Reasoning/data/1/aaa.csv"
VIDEO_ROOT = "/mnt/bf2752f5-f401-4e2c-87ab-2d0e553e6201/lxs/Video_Reasoning/data/1/videos"
OUTPUT_JSONL = "/mnt/bf2752f5-f401-4e2c-87ab-2d0e553e6201/lxs/Video_Reasoning/data/1/aaa.jsonl"

SEGMENT_LEN = 4.0
NUM_FRAMES = 12

DEVICE = "cuda"
DTYPE = torch.float16

ENABLE_RESUME_DEDUP = True
DONE_INDEX_PATH = "/mnt/bf2752f5-f401-4e2c-87ab-2d0e553e6201/lxs/Video_Reasoning/data/1/aaa.done_keys.txt"

# ==================================================
# 2. 加载 Qwen2.5-VL（INT8）
# ==================================================

print("🚀 Loading Qwen2.5-VL model...")

processor = AutoProcessor.from_pretrained(MODEL_PATH)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    device_map="auto",
    torch_dtype=DTYPE,
    load_in_8bit=True
)

model.eval()
print("✅ Model loaded")

# ==================================================
# 3. 视频帧抽取（加固版）
# ==================================================

def extract_frames(video_path, start_sec, end_sec, num_frames):
    try:
        vr = VideoReader(video_path, ctx=cpu(0))
        fps = vr.get_avg_fps()

        if fps <= 0:
            raise ValueError("Invalid FPS")

        start_idx = int(start_sec * fps)
        end_idx = min(int(end_sec * fps), len(vr) - 1)

        if end_idx <= start_idx:
            end_idx = min(start_idx + 1, len(vr) - 1)

        indices = np.linspace(start_idx, end_idx, num_frames).astype(int)
        frames = vr.get_batch(indices).asnumpy()

        return [Image.fromarray(f) for f in frames]

    except Exception as e:
        raise RuntimeError(f"Frame extraction failed: {e}")

# ==================================================
# 4. Prompt 构造
# ==================================================

def build_prompt(
    video_title,
    t0,
    t1,
    text_hint,
    duration,
    segment_idx,
    num_segments
):
    return f"""
你是一个**完整长视频的分段语义理解模型**。

这是一条**单一、完整的视频**，不是剪辑合集。
视频总时长为 {duration:.1f} 秒，
被均匀划分为 {num_segments} 个连续片段。

你当前看到的是：
- 第 {segment_idx} / {num_segments} 个片段
- 时间范围：{t0:.1f} - {t1:.1f} 秒

你将看到的是该时间段内的多帧截图。

你的任务不是描述画面细节，
而是**结合它在整条视频中的位置**，理解并总结：

【这一片段在整条视频中承担的语义角色和信息价值】

请重点关注：
- 该片段处于视频的哪个阶段（开头 / 中段 / 转折 / 结尾）
- 是否引入新的事件、观点或情绪
- 是否推动整体内容发展
- 哪些点可能引发观众评论或讨论

请严格按照 JSON 输出，不要输出任何多余文本。

【视频标题】
{video_title}

【补充文本信息】
{text_hint}

【JSON 格式】
{{
  "core_message": "",
  "supporting_context": "",
  "emotion_or_tone": "",
  "narrative_stage": "",
  "potential_comment_triggers": [
    {{
      "trigger_point": "",
      "why_it_triggers": ""
    }}
  ]
}}
""".strip()

# ==================================================
# 5. 单个视频片段推理
# ==================================================

@torch.no_grad()
def run_segment(
    video_path,
    video_title,
    t0,
    t1,
    text_hint,
    duration,
    segment_idx,
    num_segments
):
    images = extract_frames(video_path, t0, t1, NUM_FRAMES)

    messages = [{
        "role": "user",
        "content": (
            [{"type": "image"} for _ in images] +
            [{"type": "text", "text": build_prompt(
                video_title,
                t0,
                t1,
                text_hint,
                duration,
                segment_idx,
                num_segments
            )}]
        )
    }]

    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = processor(
        images=images,
        text=prompt,
        return_tensors="pt"
    ).to(DEVICE)

    output = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False,
        eos_token_id=processor.tokenizer.eos_token_id
    )

    return processor.batch_decode(
        output,
        skip_special_tokens=True
    )[0]

# ==================================================
# 6. JSON 提取
# ==================================================

def extract_json(text: str):
    text = text.strip()

    code_block = re.search(
        r"```json\s*(\{.*?\})\s*```",
        text,
        re.DOTALL | re.IGNORECASE
    )
    if code_block:
        return json.loads(code_block.group(1))

    brace_match = re.search(r"\{.*?\}", text, re.DOTALL)
    if brace_match:
        return json.loads(brace_match.group(0))

    raise ValueError("无法从模型输出中提取 JSON")

# ==================================================
# 7. 断点续跑
# ==================================================

def make_key(video_id, t0, t1):
    return f"{video_id}\t{t0:.2f}\t{t1:.2f}"

done_keys = set()
if ENABLE_RESUME_DEDUP and os.path.exists(DONE_INDEX_PATH):
    with open(DONE_INDEX_PATH, "r", encoding="utf-8") as f:
        done_keys = set(line.strip() for line in f if line.strip())

# ==================================================
# 8. 主流程（视频级加固）
# ==================================================

df = pd.read_csv(TRAIN_CSV)

with open(OUTPUT_JSONL, "a", encoding="utf-8") as out_f, \
     open(DONE_INDEX_PATH, "a", encoding="utf-8") as key_f:

    for _, row in tqdm(df.iterrows(), total=len(df)):
        video_id = str(row["video_id"])
        title = str(row.get("title", ""))
        text_hint = str(row.get("text", ""))

        video_path = os.path.join(VIDEO_ROOT, f"{video_id}.mp4")
        if not os.path.exists(video_path):
            continue

        # 🔒 视频级 try / except（关键）
        try:
            vr = VideoReader(video_path, ctx=cpu(0))
            fps = vr.get_avg_fps()
            if fps <= 0:
                raise ValueError("Invalid FPS")

            duration = len(vr) / fps
            num_segments = int(duration // SEGMENT_LEN) + 1

        except Exception as e:
            print(f"⚠️ Skip broken video: {video_id}, reason: {e}")
            continue

        for i in range(num_segments):
            t0 = i * SEGMENT_LEN
            t1 = min((i + 1) * SEGMENT_LEN, duration)
            segment_idx = i + 1

            key = make_key(video_id, t0, t1)
            if ENABLE_RESUME_DEDUP and key in done_keys:
                continue

            try:
                raw = run_segment(
                    video_path,
                    title,
                    t0,
                    t1,
                    text_hint,
                    duration,
                    segment_idx,
                    num_segments
                )
                explanation = extract_json(raw)

            except Exception as e:
                # segment 级失败，直接跳
                continue

            out_f.write(json.dumps({
                "video_id": video_id,
                "video_title": title,
                "segment": {
                    "start": round(t0, 2),
                    "end": round(t1, 2),
                    "index": segment_idx,
                    "total": num_segments
                },
                "video_explanation": explanation
            }, ensure_ascii=False) + "\n")
            out_f.flush()

            key_f.write(key + "\n")
            key_f.flush()
            done_keys.add(key)

print("✅ 视频分段语义理解完成（稳定版，支持坏视频）")

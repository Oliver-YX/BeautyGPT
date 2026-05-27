#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import json
import base64
import argparse
import re
from pathlib import Path
from datetime import datetime

import pandas as pd
from openai import OpenAI


# ========== A/B parsing ==========
CHOICE_RE_FALLBACK = re.compile(r"\b([AB])\b", re.IGNORECASE)


FINAL_ANSWER_RE = re.compile(
    r"(?:Final\s*Answer|FINAL\s*ANSWER|Final\s*answer|最终答案|答案|Answer)\s*[:：]\s*([AB])\b",
    re.IGNORECASE,
)


def data_url(path: str) -> str:
    mime = "image/jpeg"
    low = path.lower()
    if low.endswith(".png"):
        mime = "image/png"
    elif low.endswith(".webp"):
        mime = "image/webp"
    elif low.endswith(".bmp"):
        mime = "image/bmp"
    with open(path, "rb") as f:
        return f"data:{mime};base64," + base64.b64encode(f.read()).decode()


def normalize_choice(text: str, require_final_tag: bool = False):
    """
    Parse A/B from model output.
    - Prefer 'Final Answer: A/B' or '最终答案：A/B' (also accepts 'Answer:' / '答案:')
    - If require_final_tag=True, only accept tagged answers; otherwise fallback to any standalone A/B.
    """
    if text is None:
        return None
    s = str(text).strip()

    m = FINAL_ANSWER_RE.search(s)
    if m:
        return m.group(1).upper()

    if require_final_tag:
        return None

    m2 = CHOICE_RE_FALLBACK.search(s)
    return m2.group(1).upper() if m2 else None


def build_instruction(template_name: str, zh: str, en: str, options: list[str]) -> str:
    """
    Build prompt that ALLOWS analysis and requires a final A/B answer with a stable tag.
    Keep compatibility with <image> style for non-qwen templates.
    """
    opts = "; ".join(options) if options else "A; B"

    body = (
        f"{zh}\n"
        f"选项 Options: {opts}\n\n"
        f"请你先分析图中人脸的相关属性，再给出答案。\n"
        f"请按如下格式作答：\n"
        f"Analysis: <你的分析>\n"
        f"Final Answer: <A 或 B>\n\n"
        f"注意：Final Answer 必须是 A 或 B 中的一个。"
    )
    
    
    template_name = "qwen3_vl"

    if template_name in ("qwen3_vl", "qwen2_vl", "qwen_vl"):
        return body
    else:
        # use "<image>" marker for some templates
        return f"<image>\n{body}"


def run(args):
    # Load benchmark
    with open(args.benchmark, "r", encoding="utf-8") as f:
        bench = json.load(f)
    items = bench["items"]

    # Prepare outputs
    os.makedirs(Path(args.out_json).parent, exist_ok=True)
    os.makedirs(Path(args.out_xlsx).parent, exist_ok=True)

    # API client
    client = OpenAI(base_url=args.api_base, api_key=args.api_key)

    # Optional generation args
    gen_kwargs = {}
    if args.temperature is not None:
        gen_kwargs["temperature"] = float(args.temperature)
    if args.top_p is not None:
        gen_kwargs["top_p"] = float(args.top_p)
    if args.max_tokens is not None:
        gen_kwargs["max_tokens"] = int(args.max_tokens)
    if args.do_sample is not None:
        gen_kwargs.setdefault("extra_body", {})["do_sample"] = bool(args.do_sample)

    # Results aggregation
    rows = []
    json_out = []
    total_pred, total_hit = 0, 0

    # For each image
    for item in items:
        image_rel = item["image"]
        image_path = os.path.join(args.image_root, image_rel)

        if not os.path.exists(image_path):
            print(f"⚠️ Missing image: {image_rel} -> 跳过该图")
            continue

        image_b64 = data_url(image_path)

        per_image = {"image": image_rel, "qa": []}
        img_total, img_hit = 0, 0

        # Ask all questions
        for q_idx, q in enumerate(item["questions"], start=1):
            qid = q["id"]
            zh = q.get("zh") or ""
            en = q.get("en") or ""
            options = q.get("options") or ["A", "B"]
            gt = q.get("answer")

            instruction = build_instruction(args.template, zh, en, options)

            content = [
                {"type": "text", "text": instruction},
                {"type": "image_url", "image_url": {"url": image_b64}},
            ]

            req = {"model": args.model, "messages": [{"role": "user", "content": content}]}
            req.update(gen_kwargs)

            req.setdefault("extra_body", {})
            req["extra_body"]["use_system_prompt"] = False

            try:
                resp = client.chat.completions.create(**req)
                text = (resp.choices[0].message.content or "").strip()
            except Exception as e:
                text = f"__ERROR__: {e}"

            pred = normalize_choice(text, require_final_tag=args.require_final_tag)

            hit = None
            if gt in ("A", "B") and pred in ("A", "B"):
                hit = int(pred == gt)
                total_pred += 1
                total_hit += hit
                img_total += 1
                img_hit += hit

            record = {
                "id": qid,
                "zh": zh,
                "en": en,
                "options": options,
                "gt": gt,
                "raw": text,
                "pred": pred,
                "hit": hit,
            }
            per_image["qa"].append(record)

            # Print full raw reply for first N questions per image
            if args.print_first_n > 0 and q_idx <= args.print_first_n:
                print("\n" + "=" * 80)
                print(f"[IMAGE] {image_rel}")
                print(f"[Q {q_idx}/{len(item['questions'])}] id={qid}")
                if zh:
                    print(f"[ZH] {zh}")
                if en:
                    print(f"[EN] {en}")
                print(f"[OPTIONS] {options}")
                print(f"[GT] {gt}  |  [PRED] {pred}")
                print("-" * 80)
                print(text)
                print("=" * 80 + "\n")

        # Per-image row for spreadsheet
        acc = (img_hit / img_total) if img_total > 0 else None
        rows.append(
            {
                "image": image_rel,
                "num_questions": len(item["questions"]),
                "num_scored": img_total,
                "correct": img_hit,
                "accuracy": acc,
            }
        )
        json_out.append(per_image)

        print(
            f"✅ {image_rel}: {img_hit}/{img_total} correct"
            + (f" (acc={acc:.3f})" if acc is not None else "")
        )

    # Overall
    overall_acc = (total_hit / total_pred) if total_pred > 0 else None
    print("\n📊 Overall:", f"{total_hit}/{total_pred} correct", f"acc={overall_acc:.4f}" if overall_acc is not None else "(no GT)")

    # Save JSON
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "meta": bench.get("meta", {}),
                "results": json_out,
                "overall": {"total_pred": total_pred, "total_hit": total_hit, "accuracy": overall_acc},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Save XLSX
    df = pd.DataFrame(rows)
    df.to_excel(args.out_xlsx, index=False)

    # Append overall accuracy to log
    acc_log_path = getattr(args, "acc_log", "beauty_benchmark/attribute/attribute_acc_results.txt")
    os.makedirs(Path(acc_log_path).parent, exist_ok=True)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if overall_acc is not None:
        line = f"{ts}\tmodel={args.model}\tacc={overall_acc:.6f}\t({total_hit}/{total_pred})\n"
    else:
        line = f"{ts}\tmodel={args.model}\tacc=NA\t({total_hit}/{total_pred})\n"

    with open(acc_log_path, "a", encoding="utf-8") as f:
        f.write(line)

    print(f"📝 Appended overall acc to: {acc_log_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default="sk-local")
    ap.add_argument("--template", default="")
    ap.add_argument("--model", default="models/llama_vision_lora_sft")
    ap.add_argument("--benchmark", default="./data/benchmark/Attribute-test/attribute_benchmark.json")
    ap.add_argument("--image-root", default="./data/benchmark/Attribute-test")
    ap.add_argument("--out-json", default="beauty_benchmark/attribute/our_lora_sft/attr45_results.json")
    ap.add_argument("--out-xlsx", default="beauty_benchmark/attribute/our_lora_sft/attr45_results.xlsx")

    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top_p", type=float, default=None)

    # Increase default to allow analysis + final answer
    ap.add_argument("--max_tokens", type=int, default=256)

    ap.add_argument("--do_sample", type=lambda s: s.lower() in ("1", "true", "yes", "y"), default=None)

    # Require "Final Answer:" tag for scoring (more robust parsing)
    ap.add_argument(
        "--require-final-tag",
        action="store_true",
        help="If set, only accept answers that include 'Final Answer: X' (or '最终答案：X').",
    )

    # Print full raw reply for first N questions per image (default 3)
    ap.add_argument(
        "--print-first-n",
        type=int,
        default=3,
        help="Print full raw model replies for the first N questions per image (0 disables).",
    )

    args = ap.parse_args()
    run(args)

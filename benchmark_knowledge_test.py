#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import re
import json
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
from openai import OpenAI

# ========== default path ==========
DEFAULT_BENCHMARK = "/data/xieyuan/BeautyGPT_finetune/data/benchmark/beauty_knowledge/knowledge_benchmark_rewritten_strong_clean_shuffled.json"
KNOWLEDGE_OUT_BASE = "/data/xieyuan/BeautyGPT_finetune/beauty_benchmark/knowledge"
ACC_LOG_PATH = "/data/xieyuan/BeautyGPT_finetune/beauty_benchmark/knowledge/knowledge_acc_results.txt"

CHOICE_RE_FALLBACK = re.compile(r"\b([ABCD])\b", re.IGNORECASE)

# match answer
FINAL_ANSWER_RE = re.compile(
    r"(?:Final\s*Answer|Final\s*answer|FINAL\s*ANSWER|最终答案|答案)\s*[:：]\s*([ABCD])\b",
    re.IGNORECASE
)


def sanitize_model_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip())


def parse_choice(text: str, require_final_tag: bool = False):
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


def build_prompt(stem: str, options: list[str]) -> str:
    opts_block = "\n".join(options)
    return (
        f"{stem}\n"
        f"{opts_block}\n\n"
        "请按以下格式作答：\n"
        "Analysis: <你的推理过程，可简可详>\n"
        "Final Answer: <A/B/C/D>\n\n"
        "Hard requirement: Final Answer must be exactly one of A, B, C, D."
    )

def run(args):
    with open(args.benchmark, "r", encoding="utf-8") as f:
        bench = json.load(f)
    items = bench.get("items", [])
    if not items:
        raise ValueError("基准 JSON 中 items 为空。")

    safe_model = sanitize_model_name(args.model)
    out_dir = os.path.join(KNOWLEDGE_OUT_BASE, safe_model)
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "knowledge_results.json")
    out_xlsx = os.path.join(out_dir, "knowledge_results.xlsx")

    client = OpenAI(base_url=args.api_base, api_key=args.api_key)

    gen_kwargs = {}
    if args.temperature is not None:
        gen_kwargs["temperature"] = float(args.temperature)
    if args.top_p is not None:
        gen_kwargs["top_p"] = float(args.top_p)
    if args.max_tokens is not None:
        gen_kwargs["max_tokens"] = int(args.max_tokens)
    if args.do_sample is not None:
        gen_kwargs.setdefault("extra_body", {})["do_sample"] = bool(args.do_sample)

    results = []
    total_hit, total_pred = 0, 0

    print(f"\n=== Running knowledge test via port: {args.model} ===")
    for idx, q in enumerate(items, start=1):
        stem = q.get("stem", "")
        options = q.get("options", [])
        gt = q.get("answer", None)
        source = q.get("source", "")

        prompt = build_prompt(stem, options)

        req = {
            "model": args.model,
            "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        }
        req.update(gen_kwargs)

        try:
            resp = client.chat.completions.create(**req)
            text = (resp.choices[0].message.content or "").strip()
        except Exception as e:
            text = f"__ERROR__: {e}"

        pred = parse_choice(text, require_final_tag=args.require_final_tag)
        hit = None
        if gt in ("A", "B", "C", "D") and pred in ("A", "B", "C", "D"):
            hit = int(pred == gt)
            total_pred += 1
            total_hit += hit

        results.append(
            {
                "id": idx,
                "source": source,
                "stem": stem,
                "options": options,
                "gt": gt,
                "raw": text,
                "pred": pred,
                "hit": hit,
            }
        )

        mark = "✓" if hit == 1 else ("-" if hit is None else "×")
        print(f"{idx:>4}: {mark}  pred={pred or 'NA'}  gt={gt or 'NA'}  [{source}]")

    overall_acc = (total_hit / total_pred) if total_pred > 0 else None
    if overall_acc is not None:
        print(f"\n📊 Overall: {total_hit}/{total_pred} correct (acc={overall_acc:.4f})")
    else:
        print("\n⚠️ Overall: 无可计分样本（可能没有 GT 或预测为空）")

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "meta": bench.get("meta", {}),
                "results": results,
                "overall": {"total_pred": total_pred, "total_hit": total_hit, "accuracy": overall_acc},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"📝 Saved JSON: {out_json}")

    df = pd.DataFrame(
        [
            {
                "id": r["id"],
                "source": r["source"],
                "stem": r["stem"],
                "gt": r["gt"],
                "pred": r["pred"],
                "hit": r["hit"],
            }
            for r in results
        ]
    )
    df.to_excel(out_xlsx, index=False)
    print(f"📗 Saved XLSX: {out_xlsx}")

    os.makedirs(Path(ACC_LOG_PATH).parent, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if overall_acc is not None:
        line = f"{ts}\tmodel={args.model}\tacc={overall_acc:.6f}\t({total_hit}/{total_pred})\n"
    else:
        line = f"{ts}\tmodel={args.model}\tacc=NA\t({total_hit}/{total_pred})\n"
    with open(ACC_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line)
    print(f"🧾 Appended overall accuracy to: {ACC_LOG_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default="sk-local")
    ap.add_argument("--model", default="models/llama_vision_lora_sft")
    ap.add_argument("--benchmark", default=DEFAULT_BENCHMARK)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top_p", type=float, default=None)
    ap.add_argument("--max_tokens", type=int, default=256)  
    ap.add_argument("--do_sample", type=lambda s: s.lower() in ("1", "true", "yes", "y"), default=None)

    ap.add_argument(
        "--require-final-tag",
        action="store_true",
        help="If set, only accept answers that include 'Final Answer: X' (or '最终答案：X').",
    )

    args = ap.parse_args()
    run(args)

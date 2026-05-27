#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import glob
import json
import base64
import re
import math
import argparse
from pathlib import Path

import pandas as pd
from openai import OpenAI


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


_num_pat = re.compile(r"(-?\d+(\.\d+)?)")


def parse_score(text: str):
    if text is None:
        return None
    s = str(text).strip()
    if s == "":
        return None

    try:
        v = float(s)
    except Exception:
        m = _num_pat.search(s)
        if not m:
            return None
        try:
            v = float(m.group(1))
        except Exception:
            return None

    if v < 1:
        v = 1.0
    if v > 5:
        v = 5.0
    return v


def list_images(img_dir: str):
    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    return sorted(p for p in glob.glob(os.path.join(img_dir, "*")) if p.lower().endswith(exts))


def safe_model_name(model_path: str) -> str:
    model_path = model_path.rstrip("/\\")
    name = os.path.basename(model_path)
    if not name:
        name = model_path.replace("/", "_").replace("\\", "_")
    return name


def compute_metrics(preds, gts):
    pairs = [(p, g) for p, g in zip(preds, gts) if p is not None and g is not None]
    n = len(pairs)
    if n == 0:
        return {
            "PC": None,
            "MAE": None,
            "RMSE": None,
            "N": 0,
        }

    pred_vals = [p for p, _ in pairs]
    gt_vals = [g for _, g in pairs]

    abs_errs = [abs(p - g) for p, g in pairs]
    sq_errs = [(p - g) ** 2 for p, g in pairs]

    mae = sum(abs_errs) / n
    rmse = math.sqrt(sum(sq_errs) / n)

    # Pearson Correlation
    mean_p = sum(pred_vals) / n
    mean_g = sum(gt_vals) / n
    num = sum((p - mean_p) * (g - mean_g) for p, g in pairs)
    den1 = math.sqrt(sum((p - mean_p) ** 2 for p in pred_vals))
    den2 = math.sqrt(sum((g - mean_g) ** 2 for g in gt_vals))

    if den1 == 0 or den2 == 0:
        pc = None
    else:
        pc = num / (den1 * den2)

    return {
        "PC": pc,
        "MAE": mae,
        "RMSE": rmse,
        "N": n,
    }


def build_user_instruction(template: str, prompt: str) -> str:
    if template in ("qwen3_vl", "qwen2_vl", "qwen_vl"):
        return prompt
    else:
        return prompt
        # return f"<image>{prompt}"


def main(args):
    model_name = safe_model_name(args.model)

    out_dir = os.path.join(args.out_root, model_name)
    os.makedirs(out_dir, exist_ok=True)

    json_out = os.path.join(out_dir, "beauty_analysis.json")
    pred_xlsx_out = os.path.join(out_dir, "predict_score_compare.xlsx")
    metrics_txt_out = os.path.join(out_dir, "metrics.txt")

    user_instruct = build_user_instruction(args.template, args.prompt)

    image_files = list_images(args.image_dir)
    if not image_files:
        print("⚠️ 未找到图片")
        return

    if not os.path.exists(args.xlsx_path):
        raise FileNotFoundError(f"找不到Excel：{args.xlsx_path}")

    df = pd.read_excel(args.xlsx_path)

    if args.target_col not in df.columns:
        df[args.target_col] = pd.NA

    image_to_idx = {}
    has_image_col = "Image" in df.columns
    if has_image_col:
        for idx, val in df["Image"].items():
            if isinstance(val, str):
                image_to_idx[os.path.basename(val)] = idx

    if has_image_col:
        print("🧭 使用 Excel 的 Image 列进行按文件名匹配对齐。")
    else:
        print("🧭 Excel 不含 Image 列，改用顺序对齐。")

    def get_gt_for_image(basename: str, idx_by_order: int):
        if args.gt_col not in df.columns:
            return None
        if has_image_col and basename in image_to_idx:
            return parse_score(df.at[image_to_idx[basename], args.gt_col])
        if 0 <= idx_by_order < len(df):
            return parse_score(df.at[idx_by_order, args.gt_col])
        return None

    client = OpenAI(base_url=args.api_base, api_key=args.api_key)

    results_json = []
    scores = []
    gts_for_scores = []

    for i, p in enumerate(image_files):
        fname = os.path.basename(p)
        try:
            content = [
                {"type": "text", "text": user_instruct},
                {"type": "image_url", "image_url": {"url": data_url(p)}},
            ]

            req_kwargs = {
                "model": args.model,
                "messages": [{"role": "user", "content": content}],
            }

            if args.temperature is not None:
                req_kwargs["temperature"] = float(args.temperature)
            if args.top_p is not None:
                req_kwargs["top_p"] = float(args.top_p)
            if args.max_tokens is not None:
                req_kwargs["max_tokens"] = int(args.max_tokens)

            extra_body = {}
            if args.do_sample is not None:
                extra_body["do_sample"] = bool(args.do_sample)
            if args.disable_system_prompt:
                extra_body["use_system_prompt"] = False
            if extra_body:
                req_kwargs["extra_body"] = extra_body

            resp = client.chat.completions.create(**req_kwargs)

            text = (resp.choices[0].message.content or "").strip()
            pred = parse_score(text)
            gt = get_gt_for_image(fname, i)

            scores.append(pred)
            gts_for_scores.append(gt)

            err = None
            if pred is not None and gt is not None:
                err = abs(pred - gt)

            results_json.append({
                "image": fname,
                "raw": text,
                "score": pred,
                "gt": gt,
                "abs_error": err,
            })

            if gt is None and args.gt_col not in df.columns:
                print(f"✅ {fname} -> pred: {pred} (GT: N/A, 未找到 {args.gt_col} 列)  raw: {text}")
            else:
                print(
                    f"✅ {fname} -> pred: {pred} | GT: {gt}"
                    + (f" | |err|: {err:.3f}" if err is not None else "")
                    + f"  (raw: {text})"
                )

        except Exception as e:
            print(f"❌ {fname}: {e}")
            scores.append(None)
            gts_for_scores.append(get_gt_for_image(fname, i))
            results_json.append({
                "image": fname,
                "error": str(e),
                "score": None,
                "gt": get_gt_for_image(fname, i),
                "abs_error": None,
            })

    n = min(len(scores), len(df))
    if len(scores) != len(df) and not has_image_col:
        print(f"⚠️ 行数不一致：图片 {len(scores)} 张，Excel {len(df)} 行；仅写入前 {n} 行（顺序对齐，可能错位）。")

    if has_image_col:
        for i, p in enumerate(image_files):
            fname = os.path.basename(p)
            if fname in image_to_idx:
                df.at[image_to_idx[fname], args.target_col] = scores[i]
        print(f"📗 已按文件名匹配写入到 [{args.target_col}] 列。")
    else:
        df.loc[:n - 1, args.target_col] = scores[:n]
        print(f"📗 已写入 {n} 条到 [{args.target_col}] 列（顺序对齐）。")

    df.to_excel(pred_xlsx_out, index=False)
    print(f"💾 已保存预测 Excel：{pred_xlsx_out}")

    if args.update_source_xlsx:
        df.to_excel(args.xlsx_path, index=False)
        print(f"📝 已同步更新原始 Excel：{args.xlsx_path}")
    else:
        print("ℹ️ 未修改原始 Excel（默认行为）")

    if args.save_json:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(results_json, f, ensure_ascii=False, indent=2)
        print(f"📝 已保存 JSON：{json_out}")

    metrics = compute_metrics(scores, gts_for_scores)
    pc = metrics["PC"]
    mae = metrics["MAE"]
    rmse = metrics["RMSE"]
    valid_n = metrics["N"]

    if valid_n > 0:
        print("\n📊 Metrics")
        print(f"   N    = {valid_n}")
        print(f"   PC   = {pc:.6f}" if pc is not None else "   PC   = NA")
        print(f"   MAE  = {mae:.6f}" if mae is not None else "   MAE  = NA")
        print(f"   RMSE = {rmse:.6f}" if rmse is not None else "   RMSE = NA")
    else:
        print("\n⚠️ 没有可计算指标的有效样本（可能 GT 或预测为空）")

    with open(metrics_txt_out, "w", encoding="utf-8") as f:
        f.write(f"model={args.model}\n")
        f.write(f"model_name={model_name}\n")
        f.write(f"target_col={args.target_col}\n")
        f.write(f"image_dir={args.image_dir}\n")
        f.write(f"xlsx_path={args.xlsx_path}\n")
        f.write(f"valid_samples={valid_n}\n")
        f.write(f"PC={pc:.6f}\n" if pc is not None else "PC=NA\n")
        f.write(f"MAE={mae:.6f}\n" if mae is not None else "MAE=NA\n")
        f.write(f"RMSE={rmse:.6f}\n" if rmse is not None else "RMSE=NA\n")

    print(f"📝 已保存指标文件：{metrics_txt_out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    # API / Model
    ap.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default="sk-local")
    ap.add_argument("--model", required=True, help="模型路径或模型名，如 models/BeautyGPT")
    ap.add_argument("--template", default="qwen2_vl")

    # Input data
    ap.add_argument("--image-dir", default="./data/benchmark/GPT-test-image")
    ap.add_argument("--xlsx-path", default="./beauty_benchmark/prediction/predict_score_compare.xlsx")
    ap.add_argument("--gt-col", default="GT")
    ap.add_argument("--target-col", default=None, help="写回Excel的预测列名；默认使用完整model字符串")

    # Output
    ap.add_argument("--out-root", default="./beauty_benchmark/prediction")
    ap.add_argument("--save-json", action="store_true")

    # Prompt
    ap.add_argument(
        "--prompt",
        default="请给图中人脸的美丽程度从1.0到5.0分打分，只输出一个数字。"
    )

    # Generation params
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top_p", type=float, default=None)
    ap.add_argument("--max_tokens", type=int, default=None)
    ap.add_argument(
        "--do_sample",
        type=lambda s: s.lower() in ("1", "true", "yes", "y"),
        default=None
    )

    # Extra behavior
    ap.add_argument(
        "--disable-system-prompt",
        action="store_true",
        help="若设置，则 extra_body.use_system_prompt=False"
    )
    
    ap.add_argument(
        "--update-source-xlsx",
        action="store_true",
        help="If set, also write predictions back to the original source Excel file."
    )

    args = ap.parse_args()

    if args.target_col is None:
        args.target_col = args.model

    main(args)
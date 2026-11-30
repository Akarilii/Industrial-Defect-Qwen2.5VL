import argparse
import json
import re
import time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel


def parse_json_response(text: str):
    """Strict JSON check first, then fenced JSON fallback (still tracks strictness)."""
    raw = text.strip()
    required_keys = {"is_anomalous", "defect_category", "location", "reasoning"}
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and required_keys.issubset(obj.keys()):
            return True, obj
    except Exception:
        pass
    # Try extracting from ```json ... ``` block (counts as non-strict if needed, or salvage)
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and required_keys.issubset(obj.keys()):
                return False, obj
        except Exception:
            pass
    return False, None


def normalize_cat(val) -> str:
    return str(val).strip().lower().replace(" ", "_")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="/data/jinhao/models/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--adapter", type=str, default=None, help="Optional LoRA adapter directory")
    parser.add_argument("--test-jsonl", type=str, default="/data/jinhao/projects/project1_industrial_vlm/data/test.jsonl")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="/data/jinhao/projects/project1_industrial_vlm/eval")
    parser.add_argument("--max-pixels", type=int, default=501760)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--limit", type=int, default=0, help="0 = evaluate all samples")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{args.exp_name}] Loading base model: {args.model} (FP16, SDPA)")
    processor = AutoProcessor.from_pretrained(
        args.model, min_pixels=256 * 28 * 28, max_pixels=args.max_pixels
    )
    processor.tokenizer.padding_side = "left"

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    if args.adapter:
        print(f"[{args.exp_name}] Loading & merging LoRA adapter in RAM: {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    model.eval()

    with open(args.test_jsonl, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if args.limit > 0:
        records = records[: args.limit]
    print(f"[{args.exp_name}] Evaluating {len(records)} samples (batch_size={args.batch_size}) ...")

    t0 = time.time()
    total = len(records)
    strict_json_ok = 0
    any_json_ok = 0
    tp = fp = tn = fn = 0
    defect_total = 0
    defect_cls_correct = 0
    normal_total = 0
    normal_false_alarm = 0

    all_preds = []
    bad_cases = []

    for start in range(0, total, args.batch_size):
        batch = records[start : start + args.batch_size]
        texts = []
        image_inputs_all = []
        for rec in batch:
            sys_msg = rec["messages"][0]["content"]
            usr_text = rec["messages"][1]["content"].replace("<image>\n", "").replace("<image>", "")
            img_path = rec["images"][0]
            qwen_msgs = [
                {"role": "system", "content": sys_msg},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": f"file://{img_path}"},
                        {"type": "text", "text": usr_text},
                    ],
                },
            ]
            texts.append(processor.apply_chat_template(qwen_msgs, tokenize=False, add_generation_prompt=True))
            image_inputs_all.append(Image.open(img_path).convert("RGB"))

        inputs = processor(
            text=texts,
            images=image_inputs_all,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )

        trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
        decoded = processor.batch_decode(trimmed, skip_special_tokens=True)

        for rec, pred_text in zip(batch, decoded):
            gt = json.loads(rec["messages"][2]["content"])
            gt_anom = bool(gt["is_anomalous"])
            gt_cat = normalize_cat(gt["defect_category"])

            is_strict, pred_obj = parse_json_response(pred_text)
            if is_strict:
                strict_json_ok += 1
            if pred_obj is not None:
                any_json_ok += 1

            pred_anom = bool(pred_obj["is_anomalous"]) if pred_obj is not None else False
            pred_cat = normalize_cat(pred_obj["defect_category"]) if pred_obj is not None else "parse_error"

            if gt_anom:
                defect_total += 1
                if pred_obj is not None and pred_anom:
                    tp += 1
                    if pred_cat == gt_cat:
                        defect_cls_correct += 1
                else:
                    fn += 1
            else:
                normal_total += 1
                if pred_obj is not None and pred_anom:
                    fp += 1
                    normal_false_alarm += 1
                else:
                    tn += 1

            entry = {
                "image": rec["images"][0],
                "gt": gt,
                "pred_raw": pred_text,
                "pred_parsed": pred_obj,
                "strict_json": is_strict,
            }
            all_preds.append(entry)

            is_error = (
                (pred_obj is None)
                or (pred_anom != gt_anom)
                or (gt_anom and pred_cat != gt_cat)
            )
            if is_error:
                bad_cases.append(entry)

        if (start // args.batch_size + 1) % 20 == 0 or (start + len(batch)) == total:
            elapsed = time.time() - t0
            print(f"  Progress: {start + len(batch)}/{total} ({elapsed:.1f}s)")

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    strict_json_rate = strict_json_ok / max(total, 1)
    any_json_rate = any_json_ok / max(total, 1)
    defect_cls_acc = defect_cls_correct / max(defect_total, 1)
    false_alarm_rate = normal_false_alarm / max(normal_total, 1)

    metrics = {
        "exp_name": args.exp_name,
        "total_samples": total,
        "normal_samples": normal_total,
        "anomalous_samples": defect_total,
        "strict_json_rate": round(strict_json_rate * 100, 2),
        "any_json_rate": round(any_json_rate * 100, 2),
        "anomaly_precision": round(precision * 100, 2),
        "anomaly_recall": round(recall * 100, 2),
        "anomaly_f1": round(f1 * 100, 2),
        "defect_cls_acc": round(defect_cls_acc * 100, 2),
        "normal_false_alarm_rate": round(false_alarm_rate * 100, 2),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    print(f"\n================ [{args.exp_name}] 4-Metric Benchmark ================")
    for k, v in metrics.items():
        print(f"  {k:26s}: {v}")

    (out_dir / f"metrics_{args.exp_name}.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with open(out_dir / f"preds_{args.exp_name}.jsonl", "w", encoding="utf-8") as f:
        for e in all_preds:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(out_dir / f"bad_cases_{args.exp_name}.jsonl", "w", encoding="utf-8") as f:
        for e in bad_cases:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"Saved metrics & {len(bad_cases)} bad cases to {out_dir}")


if __name__ == "__main__":
    main()

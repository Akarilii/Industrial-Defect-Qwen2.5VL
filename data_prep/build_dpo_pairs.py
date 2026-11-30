import argparse
import json
import random
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel


def normalize_cat(val) -> str:
    return str(val).strip().lower().replace(" ", "_")


def parse_json_obj(text: str):
    try:
        obj = json.loads(text.strip())
        if isinstance(obj, dict) and {"is_anomalous", "defect_category", "location", "reasoning"}.issubset(obj.keys()):
            return obj
    except Exception:
        pass
    return None


def make_hard_negative(rec: dict, gt: dict, rng: random.Random) -> str:
    """Fallback realistic hard negative when SFT model gets a sample right even under sampling."""
    usr = rec["messages"][1]["content"]
    # Extract candidate list from prompt: Valid defect_category values: [none, ...]
    cands = []
    if "[" in usr and "]" in usr:
        inside = usr.split("[", 1)[1].split("]", 1)[0]
        cands = [c.strip() for c in inside.split(",") if c.strip() and c.strip() != "none"]
    if not cands:
        cands = ["structural_anomalies"]

    if not gt["is_anomalous"]:
        # Realistic normal-sample hallucination (false alarm on reflection/texture)
        fake_cat = rng.choice(cands)
        fake_loc = rng.choice(["center", "top left", "bottom right", "upper edge", "surface"])
        return json.dumps(
            {
                "is_anomalous": True,
                "defect_category": fake_cat,
                "location": fake_loc,
                "reasoning": f"Observed slight surface reflection or texture variation near {fake_loc}, misidentified as {fake_cat}.",
            },
            ensure_ascii=False,
        )
    else:
        # Either missed defect (false negative) or wrong defect category
        other_cands = [c for c in cands if c != normalize_cat(gt["defect_category"])]
        if other_cands and rng.random() < 0.65:
            wrong_cat = rng.choice(other_cands)
            return json.dumps(
                {
                    "is_anomalous": True,
                    "defect_category": wrong_cat,
                    "location": gt["location"],
                    "reasoning": f"Detected {wrong_cat} defect at {gt['location']}.",
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "is_anomalous": False,
                "defect_category": "none",
                "location": "none",
                "reasoning": "Product surface appears normal with no visible defects detected.",
            },
            ensure_ascii=False,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="/data/jinhao/models/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--adapter", type=str, required=True)
    parser.add_argument("--val-jsonl", type=str, default="/data/jinhao/projects/project1_industrial_vlm/data/val.jsonl")
    parser.add_argument("--train-jsonl", type=str, default="/data/jinhao/projects/project1_industrial_vlm/data/train.jsonl")
    parser.add_argument("--out-jsonl", type=str, default="/data/jinhao/projects/project1_industrial_vlm/data/dpo_train.jsonl")
    parser.add_argument("--target-pairs", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-pixels", type=int, default=501760)
    args = parser.parse_args()

    rng = random.Random(42)
    # Strictly use ONLY val + train (NEVER test.jsonl!)
    with open(args.val_jsonl, "r", encoding="utf-8") as f:
        val_recs = [json.loads(l) for l in f if l.strip()]
    with open(args.train_jsonl, "r", encoding="utf-8") as f:
        train_recs = [json.loads(l) for l in f if l.strip()]

    # Prioritize all normal samples in val + train (to crush False Alarm Rate!) + balanced anomalous samples
    train_good = [r for r in train_recs if not json.loads(r["messages"][2]["content"])["is_anomalous"]]
    train_anom = [r for r in train_recs if json.loads(r["messages"][2]["content"])["is_anomalous"]]
    rng.shuffle(train_good)
    rng.shuffle(train_anom)

    pool = val_recs + train_good[:500] + train_anom[:500]
    rng.shuffle(pool)
    print(f"[DPO Prep] Sampling on-policy predictions from {len(pool)} non-test images ...")

    processor = AutoProcessor.from_pretrained(
        args.model, min_pixels=256 * 28 * 28, max_pixels=args.max_pixels
    )
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.float16, attn_implementation="sdpa", device_map="auto"
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    on_policy_pairs = []
    fallback_candidates = []

    for start in range(0, len(pool), args.batch_size):
        batch = pool[start : start + args.batch_size]
        texts, imgs = [], []
        for rec in batch:
            sys_msg = rec["messages"][0]["content"]
            usr_text = rec["messages"][1]["content"].replace("<image>\n", "").replace("<image>", "")
            qwen_msgs = [
                {"role": "system", "content": sys_msg},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": f"file://{rec['images'][0]}"},
                        {"type": "text", "text": usr_text},
                    ],
                },
            ]
            texts.append(processor.apply_chat_template(qwen_msgs, tokenize=False, add_generation_prompt=True))
            imgs.append(Image.open(rec["images"][0]).convert("RGB"))

        inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=True,
                temperature=0.75,
                top_p=0.9,
            )
        trimmed = [o[len(i) :] for i, o in zip(inputs.input_ids, gen_ids)]
        decoded = processor.batch_decode(trimmed, skip_special_tokens=True)

        for rec, pred_raw in zip(batch, decoded):
            gt = json.loads(rec["messages"][2]["content"])
            pred_obj = parse_json_obj(pred_raw)
            is_err = (
                pred_obj is None
                or bool(pred_obj["is_anomalous"]) != bool(gt["is_anomalous"])
                or (gt["is_anomalous"] and normalize_cat(pred_obj["defect_category"]) != normalize_cat(gt["defect_category"]))
            )
            if is_err and pred_raw.strip() != rec["messages"][2]["content"].strip():
                on_policy_pairs.append(
                    {
                        "messages": rec["messages"],
                        "rejected_response": pred_raw.strip(),
                        "images": rec["images"],
                    }
                )
            else:
                fallback_candidates.append((rec, gt))

        if (start // args.batch_size + 1) % 30 == 0 or (start + len(batch)) == len(pool):
            print(f"  Processed {start + len(batch)}/{len(pool)} | On-policy error pairs found: {len(on_policy_pairs)}")

    # Supplement with realistic hard negatives (heavily weighted toward normal anti-hallucination) if needed
    dpo_pairs = list(on_policy_pairs)
    rng.shuffle(fallback_candidates)
    # Put normal samples first in fallback so anti-hallucination pairs are well-represented
    fallback_candidates.sort(key=lambda x: 0 if not x[1]["is_anomalous"] else 1)

    for rec, gt in fallback_candidates:
        if len(dpo_pairs) >= args.target_pairs:
            break
        neg = make_hard_negative(rec, gt, rng)
        dpo_pairs.append(
            {
                "messages": rec["messages"],
                "rejected_response": neg,
                "images": rec["images"],
            }
        )

    rng.shuffle(dpo_pairs)
    dpo_pairs = dpo_pairs[: args.target_pairs]
    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for p in dpo_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    normal_pairs = sum(1 for p in dpo_pairs if not json.loads(p["messages"][2]["content"])["is_anomalous"])
    print(
        f"[DPO Prep] Saved {len(dpo_pairs)} preference pairs to {out_path} "
        f"(on-policy real mistakes: {len(on_policy_pairs)}, normal anti-hallucination pairs: {normal_pairs})"
    )


if __name__ == "__main__":
    main()

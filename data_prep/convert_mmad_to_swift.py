import json
import random
from collections import Counter, defaultdict
from pathlib import Path

MMAD_ROOT = Path("/data/jinhao/datasets/MMAD_data")
OUT_DIR = Path("/data/jinhao/projects/project1_industrial_vlm/data")
ALLOWED_PREFIXES = ("DS-MVTec/", "MVTec-LOCO/")

SYSTEM_PROMPT = (
    "You are an expert industrial visual quality inspection AI. "
    "Inspect the given product image carefully and respond ONLY with a valid JSON object "
    "matching the exact schema: "
    '{"is_anomalous": bool, "defect_category": str, "location": str, "reasoning": str}. '
    "Do not include markdown code fences or any extra text outside the JSON object."
)


def clean_text(s: str) -> str:
    return " ".join(s.strip().rstrip(".").split())


def extract_answer_text(qa: dict) -> str:
    ans_key = qa.get("Answer", "")
    opts = qa.get("Options", {})
    if isinstance(opts, dict) and ans_key in opts:
        return clean_text(str(opts[ans_key]))
    return clean_text(str(ans_key))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(MMAD_ROOT / "mmad.json", "r", encoding="utf-8") as f:
        mmad = json.load(f)

    # First pass: collect valid images and per-product defect taxonomy
    raw_items = []
    product_defects = defaultdict(set)

    for rel_key, entry in mmad.items():
        if not rel_key.startswith(ALLOWED_PREFIXES):
            continue
        img_path = MMAD_ROOT / rel_key
        if not img_path.exists():
            continue

        parts = rel_key.split("/")
        dataset_name = parts[0]
        product = parts[1]
        # Path format: DS-MVTec/<product>/image/<defect_or_good>/<file> or MVTec-LOCO/<product>/test/<defect_or_good>/<file>
        folder_label = parts[-2].lower()
        is_good = folder_label == "good"

        convs = entry.get("conversation", [])
        q_by_type = {q.get("type", ""): q for q in convs}

        if is_good:
            defect_cat = "none"
            location = "none"
            details = []
            for qt in ("Object Structure", "Object Details"):
                if qt in q_by_type:
                    details.append(extract_answer_text(q_by_type[qt]))
            if details:
                reasoning = f"Normal {product} with intact appearance ({'; '.join(details)}). No visible defects detected."
            else:
                reasoning = f"Normal {product} with intact surface and structure. No visible defects detected."
        else:
            defect_cat = folder_label
            product_defects[product].add(defect_cat)
            if "Defect Localization" in q_by_type:
                location = extract_answer_text(q_by_type["Defect Localization"]).lower()
            else:
                location = "unspecified"
            desc_parts = []
            if "Defect Classification" in q_by_type:
                desc_parts.append(extract_answer_text(q_by_type["Defect Classification"]))
            if "Defect Description" in q_by_type:
                desc_parts.append(extract_answer_text(q_by_type["Defect Description"]))
            if desc_parts:
                reasoning = f"Detected {defect_cat} defect on {product} at {location}: {'; '.join(desc_parts)}."
            else:
                reasoning = f"Detected {defect_cat} defect on {product} at {location}."

        raw_items.append(
            {
                "rel_key": rel_key,
                "abs_path": str(img_path),
                "dataset": dataset_name,
                "product": product,
                "is_anomalous": not is_good,
                "defect_category": defect_cat,
                "location": location,
                "reasoning": reasoning,
            }
        )

    # Stratified split by (dataset, product, is_anomalous) on UNIQUE image paths
    # Target: test ~550 images (with good ratio >= 25%), val ~10%, train ~73%
    rng = random.Random(42)
    groups = defaultdict(list)
    for item in raw_items:
        groups[(item["dataset"], item["product"], item["is_anomalous"])].append(item)

    train_items, val_items, test_items = [], [], []
    # 73% train / 10% val / 17% test -> ~550 test images out of 3235, maintaining good ratio >= 25%
    for gkey, items in sorted(groups.items()):
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, int(round(n * 0.17))) if n >= 3 else 0
        n_val = max(1, int(round(n * 0.10))) if n >= 5 else 0
        test_items.extend(items[:n_test])
        val_items.extend(items[n_test : n_test + n_val])
        train_items.extend(items[n_test + n_val :])

    # Strict anti-leakage assertions on unique image paths
    tr_set = {x["abs_path"] for x in train_items}
    va_set = {x["abs_path"] for x in val_items}
    te_set = {x["abs_path"] for x in test_items}
    assert len(tr_set) == len(train_items), "Duplicate image in train!"
    assert len(va_set) == len(val_items), "Duplicate image in val!"
    assert len(te_set) == len(test_items), "Duplicate image in test!"
    assert (tr_set & va_set) == set(), "Data leakage between train and val!"
    assert (tr_set & te_set) == set(), "Data leakage between train and test!"
    assert (va_set & te_set) == set(), "Data leakage between val and test!"

    def to_swift_record(item: dict) -> dict:
        candidates = sorted(product_defects[item["product"]])
        cand_str = ", ".join(["none"] + candidates)
        user_prompt = (
            f"<image>\n"
            f"Product category: {item['product']}.\n"
            f"Valid defect_category values: [{cand_str}].\n"
            f"Inspect this industrial product image and determine whether it is normal or anomalous. "
            f"If normal, set is_anomalous to false, defect_category to \"none\", and location to \"none\". "
            f"If anomalous, set is_anomalous to true, choose the exact defect_category from the valid list above, "
            f"specify the defect location, and provide concise visual reasoning.\n"
            f"Return ONLY a valid JSON object."
        )
        target_json = json.dumps(
            {
                "is_anomalous": item["is_anomalous"],
                "defect_category": item["defect_category"],
                "location": item["location"],
                "reasoning": item["reasoning"],
            },
            ensure_ascii=False,
        )
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": target_json},
            ],
            "images": [item["abs_path"]],
        }

    for name, split_items in [("train", train_items), ("val", val_items), ("test", test_items)]:
        rng.shuffle(split_items)
        out_path = OUT_DIR / f"{name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for it in split_items:
                f.write(json.dumps(to_swift_record(it), ensure_ascii=False) + "\n")
        good_n = sum(1 for x in split_items if not x["is_anomalous"])
        anom_n = sum(1 for x in split_items if x["is_anomalous"])
        print(
            f"[{name.upper():5s}] {len(split_items):4d} imgs | "
            f"good={good_n:4d} ({good_n/len(split_items)*100:4.1f}%) | "
            f"anomalous={anom_n:4d} ({anom_n/len(split_items)*100:4.1f}%) -> {out_path}"
        )

    print("Anti-leakage check PASSED: train ∩ val = ∅, train ∩ test = ∅, val ∩ test = ∅")


if __name__ == "__main__":
    main()

import json
import random
from pathlib import Path

DATA_DIR = Path("/data/jinhao/projects/project1_industrial_vlm/data")


def main():
    rng = random.Random(42)
    with open(DATA_DIR / "dpo_train.jsonl", "r", encoding="utf-8") as f:
        old_pairs = [json.loads(l) for l in f if l.strip()]

    normal_anti_halluc = []
    defect_wrong_cat = []
    defect_fn = []

    for p in old_pairs:
        gt = json.loads(p["messages"][2]["content"])
        try:
            rej = json.loads(p["rejected_response"])
        except Exception:
            rej = {}
        if not gt["is_anomalous"]:
            normal_anti_halluc.append(p)
        else:
            if rej.get("is_anomalous") is False:
                defect_fn.append(p)
            else:
                defect_wrong_cat.append(p)

    # Also create explicit false-negative contrast pairs from anomalous samples so DPO preserves high recall
    anom_all = defect_wrong_cat + defect_fn
    rng.shuffle(anom_all)
    fn_extra = []
    for p in anom_all:
        if len(defect_fn) + len(fn_extra) >= 350:
            break
        fn_extra.append(
            {
                "messages": p["messages"],
                "rejected_response": json.dumps(
                    {
                        "is_anomalous": False,
                        "defect_category": "none",
                        "location": "none",
                        "reasoning": "Normal product with intact surface and structure. No visible defects detected.",
                    },
                    ensure_ascii=False,
                ),
                "images": p["images"],
            }
        )

    rng.shuffle(normal_anti_halluc)
    rng.shuffle(defect_wrong_cat)
    rng.shuffle(defect_fn)

    # Balanced 1,000 pairs: 350 normal anti-hallucination + 350 anomaly recall protection + 300 fine-grained defect cls
    selected = normal_anti_halluc[:350] + (defect_fn + fn_extra)[:350] + defect_wrong_cat[:300]
    rng.shuffle(selected)

    out_path = DATA_DIR / "dpo_train_balanced.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for p in selected:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(
        f"Saved {len(selected)} balanced DPO pairs to {out_path} "
        f"(normal_anti_halluc={min(350, len(normal_anti_halluc))}, "
        f"recall_protect={min(350, len(defect_fn)+len(fn_extra))}, "
        f"fine_cls={min(300, len(defect_wrong_cat))})"
    )


if __name__ == "__main__":
    main()

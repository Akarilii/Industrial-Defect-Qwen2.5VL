import json
from pathlib import Path

EVAL_DIR = Path("/data/jinhao/projects/project1_industrial_vlm/eval")


def load_preds(name: str):
    path = EVAL_DIR / f"preds_{name}.jsonl"
    if not path.exists():
        return {}
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            out[obj["image"]] = obj
    return out


def main():
    p0 = load_preds("exp0_zeroshot")
    p1 = load_preds("exp1_llm_only")
    p2 = load_preds("exp2_unfreeze_aligner")
    p3 = load_preds("exp3_sft_dpo")

    # Find normal (good) samples where Zero-shot hallucinated (FP), and track evolution across SFT -> SFT+DPO
    normal_rescued = []
    defect_rescued = []

    for img, r0 in p0.items():
        gt = r0["gt"]
        r1 = p1.get(img)
        r2 = p2.get(img)
        r3 = p3.get(img)
        if not (r1 and r2 and r3):
            continue

        o0 = r0.get("pred_parsed") or {}
        o2 = r2.get("pred_parsed") or {}
        o3 = r3.get("pred_parsed") or {}

        if not gt["is_anomalous"]:
            # Zero-shot hallucinated defect, DPO fixed it to normal!
            if o0.get("is_anomalous") is True and o3.get("is_anomalous") is False:
                # Prioritize cases where even SFT (Exp 2) still hallucinated and DPO rescued it!
                sft_still_fp = 1 if o2.get("is_anomalous") is True else 0
                normal_rescued.append((sft_still_fp, img, r0, r1, r2, r3))
        else:
            # Zero-shot missed or misclassified, SFT+DPO got exact category right
            gt_cat = str(gt["defect_category"]).strip().lower()
            c0 = str(o0.get("defect_category", "")).strip().lower()
            c3 = str(o3.get("defect_category", "")).strip().lower()
            if (o0.get("is_anomalous") is not True or c0 != gt_cat) and (o3.get("is_anomalous") is True and c3 == gt_cat):
                defect_rescued.append((img, r0, r1, r2, r3))

    normal_rescued.sort(key=lambda x: x[0], reverse=True)

    lines = [
        "# Bad Case Evolution Report: Zero-shot → SFT → SFT+DPO",
        "",
        "> 展示同一批工业质检测试样本在 `Exp 0 (Zero-shot)` → `Exp 1 (LLM LoRA)` → `Exp 2 (+Unfreeze Aligner)` → `Exp 3 (+On-policy DPO)` 四阶段的真实推理输出演变。",
        "",
        "## 一、 正常良品幻觉修正对比（Normal-Sample Hallucination Recovery）",
        "",
    ]

    for idx, (sft_fp, img, r0, r1, r2, r3) in enumerate(normal_rescued[:5], 1):
        rel_img = img.replace("/data/jinhao/datasets/MMAD_data/", "")
        tag = "（SFT 阶段仍残留幻觉，经 DPO 成功消除！）" if sft_fp else "（SFT+DPO 稳定判定为正常良品）"
        lines.extend(
            [
                f"### 案例 {idx}：`{rel_img}` {tag}",
                f"- **Ground Truth**：`is_anomalous=false, defect_category=\"none\"`",
                f"- **Exp 0 (Zero-shot)**：`{r0['pred_raw'].strip()}`",
                f"- **Exp 1 (LLM LoRA)**：`{r1['pred_raw'].strip()}`",
                f"- **Exp 2 (+Unfreeze Aligner)**：`{r2['pred_raw'].strip()}`",
                f"- **Exp 3 (+On-policy DPO)**：`{r3['pred_raw'].strip()}`",
                "",
            ]
        )

    lines.extend(["## 二、 工业缺陷细分类修正对比（Fine-Grained Defect Classification Recovery）", ""])
    for idx, (img, r0, r1, r2, r3) in enumerate(defect_rescued[:3], 1):
        rel_img = img.replace("/data/jinhao/datasets/MMAD_data/", "")
        gt = r0["gt"]
        lines.extend(
            [
                f"### 案例 {idx}：`{rel_img}`",
                f"- **Ground Truth**：`is_anomalous=true, defect_category=\"{gt['defect_category']}\", location=\"{gt['location']}\"`",
                f"- **Exp 0 (Zero-shot)**：`{r0['pred_raw'].strip()}`",
                f"- **Exp 2 (+Unfreeze Aligner)**：`{r2['pred_raw'].strip()}`",
                f"- **Exp 3 (+On-policy DPO)**：`{r3['pred_raw'].strip()}`",
                "",
            ]
        )

    out_md = EVAL_DIR / "bad_case_analysis.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated {out_md} (normal rescued: {len(normal_rescued)}, defect rescued: {len(defect_rescued)})")


if __name__ == "__main__":
    main()

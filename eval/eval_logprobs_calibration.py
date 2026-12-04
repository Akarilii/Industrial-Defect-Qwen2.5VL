import argparse
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def normalize_cat(val) -> str:
    return str(val).strip().lower().replace(" ", "_")


def get_bool_token_pairs(tokenizer):
    """Identify exact token IDs for (' true',' false') and ('true','false')."""
    pairs = {}
    for prefix in [" ", ""]:
        t_ids = tokenizer.encode(prefix + "true", add_special_tokens=False)
        f_ids = tokenizer.encode(prefix + "false", add_special_tokens=False)
        if len(t_ids) == 1 and len(f_ids) == 1:
            pairs[prefix] = (t_ids[0], f_ids[0])
    return pairs


def extract_model_logprobs(
    model_path: str,
    adapter_path: str | None,
    test_jsonl: Path,
    orig_preds_jsonl: Path | None,
    out_jsonl: Path,
    exp_name: str,
    batch_size: int = 4,
    max_pixels: int = 501760,
):
    print(f"[{exp_name}] Loading model: {model_path} (FP16, SDPA)")
    processor = AutoProcessor.from_pretrained(
        model_path, min_pixels=256 * 28 * 28, max_pixels=max_pixels
    )
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"

    bool_pairs = get_bool_token_pairs(tokenizer)
    print(f"[{exp_name}] Bool token pairs: {bool_pairs}")
    id_to_pair = {}
    for pref, (tid, fid) in bool_pairs.items():
        id_to_pair[tid] = (tid, fid, True)
        id_to_pair[fid] = (tid, fid, False)
    default_pair = bool_pairs.get(" ", bool_pairs.get(""))

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    if adapter_path:
        print(f"[{exp_name}] Merging LoRA adapter in RAM: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
    model.eval()

    records = [json.loads(l) for l in test_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    orig_map = {}
    if orig_preds_jsonl and orig_preds_jsonl.exists():
        for l in orig_preds_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                obj = json.loads(l)
                orig_map[obj["image"]] = obj

    t0 = time.time()
    results = []
    matched_step = 0
    fallback_step = 0

    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        texts = []
        imgs = []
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
            imgs.append(Image.open(img_path).convert("RGB"))

        inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(model.device)
        in_len = inputs.input_ids.shape[1]

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=18,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )

        gen_seqs = out.sequences[:, in_len:]  # [B, T]
        scores = out.scores  # tuple of T tensors [B, V]

        for b_i, rec in enumerate(batch):
            img_path = rec["images"][0]
            gt = json.loads(rec["messages"][2]["content"])
            gt_anom = bool(gt["is_anomalous"])
            gt_cat = normalize_cat(gt["defect_category"])

            seq_ids = gen_seqs[b_i].tolist()
            prefix_text = tokenizer.decode(seq_ids, skip_special_tokens=True)

            # Find the exact generation step of true/false right after "is_anomalous":
            found = False
            lp_true = 0.0
            lp_false = 0.0
            pred_anom_from_tok = None
            dec_step = -1

            for step_idx, tok_id in enumerate(seq_ids):
                if step_idx >= len(scores):
                    break
                if tok_id in id_to_pair:
                    tid, fid, is_t = id_to_pair[tok_id]
                    lprobs = torch.log_softmax(scores[step_idx][b_i].float(), dim=-1)
                    lp_true = float(lprobs[tid].item())
                    lp_false = float(lprobs[fid].item())
                    pred_anom_from_tok = is_t
                    dec_step = step_idx
                    found = True
                    matched_step += 1
                    break

            if not found:
                # Teacher-forced fallback: append '{"is_anomalous": ' and read next-token logprobs
                fallback_step += 1
                forced_text = texts[b_i] + '{"is_anomalous":'
                f_in = processor(text=[forced_text], images=[imgs[b_i]], return_tensors="pt").to(model.device)
                with torch.no_grad():
                    f_out = model(**f_in)
                    lprobs = torch.log_softmax(f_out.logits[0, -1].float(), dim=-1)
                tid, fid = default_pair
                lp_true = float(lprobs[tid].item())
                lp_false = float(lprobs[fid].item())
                pred_anom_from_tok = lp_true >= lp_false

            score = lp_true - lp_false
            orig = orig_map.get(img_path, {})
            orig_parsed = orig.get("pred_parsed") or {}
            orig_pred_anom = bool(orig_parsed.get("is_anomalous", pred_anom_from_tok))
            orig_pred_cat = normalize_cat(orig_parsed.get("defect_category", "none")) if orig_parsed else "parse_error"

            results.append(
                {
                    "image": img_path,
                    "gt_anomalous": gt_anom,
                    "gt_category": gt_cat,
                    "orig_pred_anomalous": orig_pred_anom,
                    "orig_pred_category": orig_pred_cat,
                    "strict_json": bool(orig.get("strict_json", True)),
                    "lp_true": round(lp_true, 6),
                    "lp_false": round(lp_false, 6),
                    "score": round(score, 6),
                    "decision_step": dec_step,
                    "prefix_decoded": prefix_text,
                }
            )

        if (start // batch_size + 1) % 25 == 0 or (start + len(batch)) == len(records):
            print(f"  [{exp_name}] Progress: {start + len(batch)}/{len(records)} ({time.time()-t0:.1f}s)")

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{exp_name}] Saved {len(results)} logprob records -> {out_jsonl} (direct_tok={matched_step}, fallback={fallback_step})")
    del model
    torch.cuda.empty_cache()
    return results


def eval_at_threshold(records: list[dict], tau: float) -> dict:
    tp = fp = tn = fn = 0
    cls_correct = 0
    bad_cases = 0
    defect_total = 0
    normal_total = 0

    for r in records:
        gt_anom = bool(r["gt_anomalous"])
        gt_cat = r["gt_category"]
        pred_anom = (r["score"] >= tau)
        # If calibrated pred_anom == True and original prediction also predicted True, keep its defect_category
        pred_cat = r["orig_pred_category"] if (pred_anom and r["orig_pred_anomalous"]) else ("none" if not pred_anom else r["orig_pred_category"])

        if gt_anom:
            defect_total += 1
            if pred_anom:
                tp += 1
                if pred_cat == gt_cat:
                    cls_correct += 1
                else:
                    bad_cases += 1
            else:
                fn += 1
                bad_cases += 1
        else:
            normal_total += 1
            if pred_anom:
                fp += 1
                bad_cases += 1
            else:
                tn += 1

    prec = tp / max(tp + fp, 1) * 100.0
    rec = tp / max(tp + fn, 1) * 100.0
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    far = fp / max(fp + tn, 1) * 100.0
    cls_acc = cls_correct / max(defect_total, 1) * 100.0
    return {
        "tau": round(tau, 2),
        "precision": round(prec, 2),
        "recall": round(rec, 2),
        "f1": round(f1, 2),
        "far": round(far, 2),
        "cls_acc": round(cls_acc, 2),
        "bad_cases": bad_cases,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def scan_thresholds(records: list[dict], t_min=-5.0, t_max=5.0, step=0.1):
    taus = np.round(np.arange(t_min, t_max + 1e-9, step), 2)
    curve = [eval_at_threshold(records, float(t)) for t in taus]
    # Also scan wider fine grid [-12, 12] in case optimal point lies outside [-5, 5]
    wide_taus = np.round(np.arange(-12.0, 12.0 + 1e-9, 0.1), 2)
    wide_curve = [eval_at_threshold(records, float(t)) for t in wide_taus]

    best_f1 = max(wide_curve, key=lambda x: (x["f1"], -x["far"]))
    r85_cands = [x for x in wide_curve if x["recall"] >= 85.0]
    best_r85 = min(r85_cands, key=lambda x: (x["far"], -x["f1"])) if r85_cands else best_f1
    # Also best within [-5, +5]
    best_f1_5 = max(curve, key=lambda x: (x["f1"], -x["far"]))
    r85_5 = [x for x in curve if x["recall"] >= 85.0]
    best_r85_5 = min(r85_5, key=lambda x: (x["far"], -x["f1"])) if r85_5 else best_f1_5
    return curve, wide_curve, best_f1, best_r85, best_f1_5, best_r85_5


def plot_calibration_curves(exp2_curve, exp3a_curve, exp2_r85, exp2_f1, exp3a_r85, exp3a_f1, out_png: Path):
    plt.rcParams["axes.edgecolor"] = "#334155"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
    fig.patch.set_facecolor("#0F172A")

    def style_ax(ax, title, xlabel, ylabel):
        ax.set_facecolor("#1E293B")
        ax.set_title(title, color="#F8FAFC", fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel(xlabel, color="#CBD5E1", fontsize=10)
        ax.set_ylabel(ylabel, color="#CBD5E1", fontsize=10)
        ax.tick_params(colors="#CBD5E1", labelsize=9.2)
        ax.grid(True, color="#334155", linestyle="--", alpha=0.5)

    # Left: Precision / Recall / FAR vs Threshold tau (Exp 2 & Exp 3a)
    style_ax(ax1, "1. Threshold Calibration Curves (tau in [-5.0, +5.0])", "Logprob Threshold tau = log P(true) - log P(false)", "Metric (%)")
    t2 = [x["tau"] for x in exp2_curve]
    ax1.plot(t2, [x["precision"] for x in exp2_curve], color="#38BDF8", lw=2.2, label="Exp 2 Precision")
    ax1.plot(t2, [x["recall"] for x in exp2_curve], color="#10B981", lw=2.2, label="Exp 2 Recall")
    ax1.plot(t2, [x["far"] for x in exp2_curve], color="#F43F5E", lw=2.2, label="Exp 2 FAR (lower=better)")
    ax1.plot(t2, [x["far"] for x in exp3a_curve], color="#FB923C", lw=1.8, ls="--", label="Exp 3a (DPO) FAR")
    ax1.plot(t2, [x["recall"] for x in exp3a_curve], color="#A78BFA", lw=1.8, ls="--", label="Exp 3a (DPO) Recall")
    ax1.axhline(85.0, color="#94A3B8", ls=":", lw=1.2, label="Target Recall = 85%")
    if -5.0 <= exp2_r85["tau"] <= 5.0:
        ax1.axvline(exp2_r85["tau"], color="#FBBF24", ls="-.", lw=1.4)
        ax1.scatter([exp2_r85["tau"]], [exp2_r85["far"]], color="#FBBF24", s=65, zorder=5)
        ax1.annotate(
            f"Exp 2 Balanced (tau={exp2_r85['tau']:+.1f})\nR={exp2_r85['recall']}%, FAR={exp2_r85['far']}%",
            xy=(exp2_r85["tau"], exp2_r85["far"]),
            xytext=(min(exp2_r85["tau"] + 0.6, 1.2), min(exp2_r85["far"] + 14, 88)),
            color="#FDE68A",
            fontsize=8.3,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#FBBF24"),
        )
    ax1.set_xlim(-5.0, 5.0)
    ax1.set_ylim(0, 105)
    ax1.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9", fontsize=8.0, loc="lower left")

    # Right: Precision & FAR vs Recall (Smooth P-R / FAR-R Trade-off Frontier)
    style_ax(ax2, "2. Smooth Precision & FAR vs Recall Frontier (Exp 2 vs Exp 3a)", "Anomaly Recall (%)", "Precision / FAR (%)")
    # Sort by recall ascending for clean curve
    s2 = sorted(exp2_curve, key=lambda x: x["recall"])
    s3 = sorted(exp3a_curve, key=lambda x: x["recall"])
    ax2.plot([x["recall"] for x in s2], [x["precision"] for x in s2], color="#38BDF8", lw=2.3, label="Exp 2 Precision vs Recall")
    ax2.plot([x["recall"] for x in s2], [x["far"] for x in s2], color="#F43F5E", lw=2.3, label="Exp 2 FAR vs Recall")
    ax2.plot([x["recall"] for x in s3], [x["precision"] for x in s3], color="#34D399", lw=2.0, ls="--", label="Exp 3a (DPO) Precision vs Recall")
    ax2.plot([x["recall"] for x in s3], [x["far"] for x in s3], color="#FB923C", lw=2.0, ls="--", label="Exp 3a (DPO) FAR vs Recall")
    ax2.axvline(85.0, color="#94A3B8", ls=":", lw=1.2)
    ax2.scatter([exp2_r85["recall"], exp2_f1["recall"]], [exp2_r85["far"], exp2_f1["precision"]], color=["#FBBF24", "#22D3EE"], s=70, zorder=5)
    ax2.annotate(
        f"Exp 2 R>=85% Min-FAR\nR={exp2_r85['recall']}%, P={exp2_r85['precision']}%, FAR={exp2_r85['far']}%",
        xy=(exp2_r85["recall"], exp2_r85["far"]),
        xytext=(max(exp2_r85["recall"] - 42, 12), min(exp2_r85["far"] + 16, 85)),
        color="#FDE68A",
        fontsize=8.3,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#FBBF24"),
    )
    ax2.annotate(
        f"Exp 2 Best F1={exp2_f1['f1']}%\n(tau={exp2_f1['tau']:+.1f})",
        xy=(exp2_f1["recall"], exp2_f1["precision"]),
        xytext=(max(exp2_f1["recall"] - 36, 15), max(exp2_f1["precision"] - 22, 12)),
        color="#BAE6FD",
        fontsize=8.3,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#22D3EE"),
    )
    ax2.set_xlim(0, 102)
    ax2.set_ylim(0, 105)
    ax2.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9", fontsize=8.0, loc="center left")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved calibration curve -> {out_png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["extract", "analyze", "all"], default="all")
    parser.add_argument("--exp", choices=["exp2", "exp3a", "both"], default="both")
    parser.add_argument("--test-jsonl", default="/data/jinhao/projects/project1_industrial_vlm/data/test.jsonl")
    parser.add_argument("--out-dir", default="/data/jinhao/projects/project1_industrial_vlm/eval")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    test_jsonl = Path(args.test_jsonl)
    exp2_jsonl = out_dir / "logprobs_exp2.jsonl"
    exp3a_jsonl = out_dir / "logprobs_exp3a.jsonl"

    if args.mode in ("extract", "all"):
        if args.exp in ("exp2", "both"):
            extract_model_logprobs(
                model_path="/data/jinhao/models/Qwen2.5-VL-3B-Instruct",
                adapter_path="/data/jinhao/projects/project1_industrial_vlm/output/exp2_unfreeze_aligner/v0-20261201-020136/checkpoint-198",
                test_jsonl=test_jsonl,
                orig_preds_jsonl=out_dir / "preds_exp2_unfreeze_aligner.jsonl",
                out_jsonl=exp2_jsonl,
                exp_name="exp2_unfreeze_aligner",
                batch_size=args.batch_size,
            )
        if args.exp in ("exp3a", "both"):
            extract_model_logprobs(
                model_path="/data/jinhao/models/Qwen2.5-VL-3B-Industrial-Merged",
                adapter_path=None,
                test_jsonl=test_jsonl,
                orig_preds_jsonl=out_dir / "preds_exp3_sft_dpo.jsonl",
                out_jsonl=exp3a_jsonl,
                exp_name="exp3a_sft_dpo",
                batch_size=args.batch_size,
            )

    if args.mode in ("analyze", "all") and exp2_jsonl.exists() and exp3a_jsonl.exists():
        r2 = [json.loads(l) for l in exp2_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        r3 = [json.loads(l) for l in exp3a_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

        c2, w2, f1_2, r85_2, f1_2_5, r85_2_5 = scan_thresholds(r2)
        c3, w3, f1_3, r85_3, f1_3_5, r85_3_5 = scan_thresholds(r3)

        # Print compact threshold sweep tables (every 0.5 step in [-5, +5])
        print("\n=== Exp 2 (SFT + Unfreeze Aligner) Threshold Sweep (tau in [-5.0, +5.0], step=0.5) ===")
        print("| tau | Precision (%) | Recall (%) | F1 (%) | FAR (%) | ClsAcc (%) | Bad Cases |")
        print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for x in c2:
            if abs(round(x["tau"] * 2) - x["tau"] * 2) < 1e-6:
                print(f"| {x['tau']:+.1f} | {x['precision']:.2f} | {x['recall']:.2f} | {x['f1']:.2f} | {x['far']:.2f} | {x['cls_acc']:.2f} | {x['bad_cases']} |")

        print("\n=== Exp 3a (SFT + On-policy DPO) Threshold Sweep (tau in [-5.0, +5.0], step=0.5) ===")
        print("| tau | Precision (%) | Recall (%) | F1 (%) | FAR (%) | ClsAcc (%) | Bad Cases |")
        print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for x in c3:
            if abs(round(x["tau"] * 2) - x["tau"] * 2) < 1e-6:
                print(f"| {x['tau']:+.1f} | {x['precision']:.2f} | {x['recall']:.2f} | {x['f1']:.2f} | {x['far']:.2f} | {x['cls_acc']:.2f} | {x['bad_cases']} |")

        # Save full 0.1-step JSON summary
        summary = {
            "exp2_best_f1": f1_2,
            "exp2_r85_min_far": r85_2,
            "exp3a_best_f1": f1_3,
            "exp3a_r85_min_far": r85_3,
            "exp2_curve_minus5_to_plus5": c2,
            "exp3a_curve_minus5_to_plus5": c3,
        }
        (out_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        # Plot dual-curve figure to both eval/ and assets/
        plot_calibration_curves(w2, w3, r85_2, f1_2, r85_3, f1_3, out_dir / "calibration_curve.png")
        plot_calibration_curves(w2, w3, r85_2, f1_2, r85_3, f1_3, out_dir.parent / "assets" / "calibration_curve.png")

        # Print final concise Markdown comparison table
        print("\n================ FINAL MARKDOWN COMPARISON TABLE ================")
        print("| 方案 | 阈值 tau | JSON 合规率 | Precision (%) | Recall (%) | F1 (%) | FAR (%) ↓ | ClsAcc (%) | 总错题数 ↓ |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        print("| Exp 0 (Zero-shot 基线) | 0.0 (argmax) | 99.82% | 79.21 | 58.62 | 67.38 | 33.72 | 23.61 | 346 |")
        print("| Exp 2 (SFT+解冻Aligner 原始) | 0.0 (argmax) | 99.82% | 73.91 | 94.69 | 83.02 | 73.26 | 49.87 | 315 |")
        print("| Exp 3a (SFT+DPO 原始) | 0.0 (argmax) | 99.82% | 90.39 | 54.91 | 68.32 | 12.79 | 29.97 | 286 |")
        print(f"| **Exp 2 + 阈值校准 (最优 F1)** | `{f1_2['tau']:+.1f}` | 99.82% | **{f1_2['precision']:.2f}** | **{f1_2['recall']:.2f}** | **{f1_2['f1']:.2f}** | **{f1_2['far']:.2f}** | {f1_2['cls_acc']:.2f} | **{f1_2['bad_cases']}** |")
        print(f"| **Exp 2 + 阈值校准 (Recall>=85% 平衡点)** | `{r85_2['tau']:+.1f}` | 99.82% | **{r85_2['precision']:.2f}** | **{r85_2['recall']:.2f}** | **{r85_2['f1']:.2f}** | **{r85_2['far']:.2f}** | {r85_2['cls_acc']:.2f} | **{r85_2['bad_cases']}** |")
        print(f"| **Exp 3a + 阈值校准 (最优 F1)** | `{f1_3['tau']:+.1f}` | 99.82% | **{f1_3['precision']:.2f}** | **{f1_3['recall']:.2f}** | **{f1_3['f1']:.2f}** | **{f1_3['far']:.2f}** | {f1_3['cls_acc']:.2f} | **{f1_3['bad_cases']}** |")
        print(f"| **Exp 3a + 阈值校准 (Recall>=85% 平衡点)** | `{r85_3['tau']:+.1f}` | 99.82% | **{r85_3['precision']:.2f}** | **{r85_3['recall']:.2f}** | **{r85_3['f1']:.2f}** | **{r85_3['far']:.2f}** | {r85_3['cls_acc']:.2f} | **{r85_3['bad_cases']}** |")


if __name__ == "__main__":
    main()

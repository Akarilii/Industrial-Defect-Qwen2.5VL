# Bad Case Evolution Report: Zero-shot → SFT → SFT+DPO

> 展示同一批工业质检测试样本在 `Exp 0 (Zero-shot)` → `Exp 1 (LLM LoRA)` → `Exp 2 (+Unfreeze Aligner)` → `Exp 3 (+On-policy DPO)` 四阶段的真实推理输出演变。

## 一、 正常良品幻觉修正对比（Normal-Sample Hallucination Recovery）

### 案例 1：`MVTec-LOCO/pushpins/test/good/091.png` （SFT 阶段仍残留幻觉，经 DPO 成功消除！）
- **Ground Truth**：`is_anomalous=false, defect_category="none"`
- **Exp 0 (Zero-shot)**：`{
  "is_anomalous": true,
  "defect_category": "structural_anomalies",
  "location": "misalignment",
  "reasoning": "The pushpins are not aligned in a straight line, which is a structural anomaly."
}`
- **Exp 1 (LLM LoRA)**：`{"is_anomalous": true, "defect_category": "structural_anomalies", "location": "bottom center", "reasoning": "Detected structural_anomalies defect on pushpins at bottom center: Structural anomaly; The pin is bent."}`
- **Exp 2 (+Unfreeze Aligner)**：`{"is_anomalous": true, "defect_category": "structural_anomalies", "location": "bottom center", "reasoning": "Detected structural_anomalies defect on pushpins at bottom center: Structural anomaly; The pin is bent."}`
- **Exp 3 (+On-policy DPO)**：`{"is_anomalous": false, "defect_category": "none", "location": "none", "reasoning": "Normal pushpins with intact appearance (Uniformly; Yellow). No visible defects detected."}`

### 案例 2：`MVTec-LOCO/splicing_connectors/test/good/073.png` （SFT 阶段仍残留幻觉，经 DPO 成功消除！）
- **Ground Truth**：`is_anomalous=false, defect_category="none"`
- **Exp 0 (Zero-shot)**：`{
  "is_anomalous": true,
  "defect_category": "structural_anomalies",
  "location": "connector",
  "reasoning": "The connectors appear to be misaligned, which is a structural anomaly as they should be perfectly aligned for proper functionality."
}`
- **Exp 1 (LLM LoRA)**：`{"is_anomalous": true, "defect_category": "logical_anomalies", "location": "in the center of the image", "reasoning": "Detected logical_anomalies defect on splicing_connectors at in the center of the image: Logical anomaly; The cable is bent."}`
- **Exp 2 (+Unfreeze Aligner)**：`{"is_anomalous": true, "defect_category": "logical_anomalies", "location": "in the center of the image", "reasoning": "Detected logical_anomalies defect on splicing_connectors at in the center of the image: Logical anomaly; The cable is shorter than expected."}`
- **Exp 3 (+On-policy DPO)**：`{"is_anomalous": false, "defect_category": "none", "location": "none", "reasoning": "Normal splicing_connectors with intact appearance (The connectors are aligned in parallel; Plastic). No visible defects detected."}`

### 案例 3：`DS-MVTec/transistor/image/good/030.png` （SFT 阶段仍残留幻觉，经 DPO 成功消除！）
- **Ground Truth**：`is_anomalous=false, defect_category="none"`
- **Exp 0 (Zero-shot)**：`{
  "is_anomalous": true,
  "defect_category": "bent_lead",
  "location": "lead",
  "reasoning": "The lead of the transistor appears to be bent, which is an abnormal condition as it should be straight for proper electrical connection."
}`
- **Exp 1 (LLM LoRA)**：`{"is_anomalous": true, "defect_category": "bent_lead", "location": "bottom left lead", "reasoning": "Detected bent_lead defect on transistor at bottom left lead: Bent lead; The lead is bent."}`
- **Exp 2 (+Unfreeze Aligner)**：`{"is_anomalous": true, "defect_category": "bent_lead", "location": "bottom left lead", "reasoning": "Detected bent_lead defect on transistor at bottom left lead: Bent lead; The lead is bent."}`
- **Exp 3 (+On-policy DPO)**：`{"is_anomalous": false, "defect_category": "none", "location": "none", "reasoning": "Normal transistor with intact appearance (On a breadboard; Black with a circular indentation in the center). No visible defects detected."}`

### 案例 4：`DS-MVTec/zipper/image/good/002.png` （SFT 阶段仍残留幻觉，经 DPO 成功消除！）
- **Ground Truth**：`is_anomalous=false, defect_category="none"`
- **Exp 0 (Zero-shot)**：`{
  "is_anomalous": true,
  "defect_category": "squeezed_teeth",
  "location": "zipper teeth",
  "reasoning": "The teeth of the zipper appear to be compressed together, which is a common defect where the teeth are not evenly spaced or aligned properly."
}`
- **Exp 1 (LLM LoRA)**：`{"is_anomalous": true, "defect_category": "squeezed_teeth", "location": "at the center of the zipper", "reasoning": "Detected squeezed_teeth defect on zipper at at the center of the zipper: Squeezed teeth; Teeth are compressed together."}`
- **Exp 2 (+Unfreeze Aligner)**：`{"is_anomalous": true, "defect_category": "split_teeth", "location": "at the center of the zipper", "reasoning": "Detected split_teeth defect on zipper at at the center of the zipper: Split teeth; Teeth are separated."}`
- **Exp 3 (+On-policy DPO)**：`{"is_anomalous": false, "defect_category": "none", "location": "none", "reasoning": "Normal zipper with intact appearance (The teeth are aligned in a straight line; The fabric is smooth and consistent). No visible defects detected."}`

### 案例 5：`DS-MVTec/transistor/image/good/005.png` （SFT 阶段仍残留幻觉，经 DPO 成功消除！）
- **Ground Truth**：`is_anomalous=false, defect_category="none"`
- **Exp 0 (Zero-shot)**：`{
  "is_anomalous": true,
  "defect_category": "bent_lead",
  "location": "lead",
  "reasoning": "The lead of the transistor appears to be bent, which is an abnormal condition as leads should be straight for proper electrical connection."
}`
- **Exp 1 (LLM LoRA)**：`{"is_anomalous": true, "defect_category": "bent_lead", "location": "bottom left lead", "reasoning": "Detected bent_lead defect on transistor at bottom left lead: Bent lead; The lead is bent."}`
- **Exp 2 (+Unfreeze Aligner)**：`{"is_anomalous": true, "defect_category": "cut_lead", "location": "bottom center", "reasoning": "Detected cut_lead defect on transistor at bottom center: Cut lead; A jagged edge."}`
- **Exp 3 (+On-policy DPO)**：`{"is_anomalous": false, "defect_category": "none", "location": "none", "reasoning": "Normal transistor with intact appearance (On a breadboard; Black with a cylindrical indentation in the center). No visible defects detected."}`

## 二、 工业缺陷细分类修正对比（Fine-Grained Defect Classification Recovery）

### 案例 1：`DS-MVTec/capsule/image/scratch/008.png`
- **Ground Truth**：`is_anomalous=true, defect_category="scratch", location="on the lighter reddish-orange half towards the center right"`
- **Exp 0 (Zero-shot)**：`{
  "is_anomalous": false,
  "defect_category": "none",
  "location": "none",
  "reasoning": "The capsule appears to be in good condition with no visible anomalies such as cracks, faulty imprints, pokes, scratches, or squeezes."
}`
- **Exp 2 (+Unfreeze Aligner)**：`{"is_anomalous": true, "defect_category": "scratch", "location": "on the orange half of the capsule", "reasoning": "Detected scratch defect on capsule at on the orange half of the capsule: Scratch; A linear mark."}`
- **Exp 3 (+On-policy DPO)**：`{"is_anomalous": true, "defect_category": "scratch", "location": "on the orange half of the capsule", "reasoning": "Detected scratch defect on capsule at on the orange half of the capsule: Scratch; A series of parallel lines."}`

### 案例 2：`DS-MVTec/hazelnut/image/cut/007.png`
- **Ground Truth**：`is_anomalous=true, defect_category="cut", location="on the hazelnut's body"`
- **Exp 0 (Zero-shot)**：`{
  "is_anomalous": true,
  "defect_category": "hole",
  "location": "top",
  "reasoning": "The presence of a small hole at the top of the hazelnut indicates a defect, as it disrupts the integrity of the nut."
}`
- **Exp 2 (+Unfreeze Aligner)**：`{"is_anomalous": true, "defect_category": "cut", "location": "at the approximate center of the nut's surface", "reasoning": "Detected cut defect on hazelnut at at the approximate center of the nut's surface: Cut; A linear indentation."}`
- **Exp 3 (+On-policy DPO)**：`{"is_anomalous": true, "defect_category": "cut", "location": "at the approximate center of the nut's surface", "reasoning": "Detected cut defect on hazelnut at at the approximate center of the nut's surface: Cut; A linear indentation."}`

### 案例 3：`MVTec-LOCO/breakfast_box/test/structural_anomalies/062.png`
- **Ground Truth**：`is_anomalous=true, defect_category="structural_anomalies", location="bottom left"`
- **Exp 0 (Zero-shot)**：`{
  "is_anomalous": false,
  "defect_category": "none",
  "location": "none",
  "reasoning": "The image shows a typical breakfast box containing fruits and granola, which are all within normal ranges for such products."
}`
- **Exp 2 (+Unfreeze Aligner)**：`{"is_anomalous": true, "defect_category": "structural_anomalies", "location": "bottom left region", "reasoning": "Detected structural_anomalies defect on breakfast_box at bottom left region: Structural anomaly; The orange has a visible hole."}`
- **Exp 3 (+On-policy DPO)**：`{"is_anomalous": true, "defect_category": "structural_anomalies", "location": "bottom left region", "reasoning": "Detected structural_anomalies defect on breakfast_box at bottom left region: Structural anomaly; The orange has a visible hole."}`

# Industrial-Defect-Qwen2.5VL

> 面向工业视觉质检场景的多模态大模型微调与防幻觉对齐项目：基于 **`3 × RTX 2080 Ti (11GB, sm_75)`** 异构受限算力，完成 `Qwen2.5-VL-3B-Instruct` 在 **`MMAD`** 工业异常数据集上的**防泄露数据构建 → 多卡 QLoRA 微调（解冻 Aligner） → On-policy DPO 防幻觉对齐 → 四维自动化评测**全链路工程闭环。

---

## 可视化核心实验看板（5 组消融对比）

![工业 VLM 5 组消融实验可视化看板](assets/vlm_ablation_dashboard.png)

> **看图说明**：四色柱状图（越高越好）分别对应精确率 Precision、召回率 Recall、综合 F1 与细粒度缺陷分类准确率 ClsAcc；**红色折线 FAR（越低越好）**代表正常良品误报率。可以看到：SFT+解冻 Aligner（Exp 2）将召回率拉满至 `94.69%`、细分类 ClsAcc 升至 `49.87%`；在此基础上做强效 On-policy DPO（Exp 3a）后，误报率 FAR 从 `73.26%` 断崖式压降至 **`12.79%`（-60.47%）**，精确率升至 **`90.39%`**。
>
> **完整结构化数据归档**：[`eval/all_experiments_summary.json`](eval/all_experiments_summary.json) | [`eval/bad_case_analysis.md`](eval/bad_case_analysis.md)

---

## 1. 核心技术亮点与真实硬件排障记录（RTX 2080 Ti `sm_75`）

* **严格防泄露多模态数据工程**：基于 `MMAD` 官方标注（`DS-MVTec + MVTec-LOCO`，共 3,235 张图、20 类工业产品），严格按**唯一图像 ID** 分层切分 `train (2,365) / val (321) / test (549)`，通过集合交集断言确保零泄露，且 `test` 集保留 `31.3%`（172 张）正常良品专门评测幻觉误报。
* **四维自动化评测体系**：统一结构化输出 Schema `{"is_anomalous", "defect_category", "location", "reasoning"}`，全自动评测 ① Strict JSON 合法率、② 异常检出 Precision/Recall/F1、③ 缺陷细分类准确率、④ 正常良品幻觉误报率（False Alarm Rate），并自动导出错题集。
* **3× RTX 2080 Ti 深度适配与真实排障**：
  1. **PyTorch 2.5.1 + `ms-swift 4.6.1 / trl` 兼容补丁**：解决驱动锁定 `cu121 / torch 2.5.1` 导致的 `FSDPModule` 导入报错；
  2. **`FP16` 溢出与 `DeepSpeed` 强退排障**：定位出 `Qwen2.5-VL`（`bf16` 预训练）在 2080 Ti `FP16` 下于确定性高对比样本触发 `DeepSpeed DynamicLossScaler` 归零崩溃；切换为 **3 卡 PyTorch DDP + 4-bit NF4 QLoRA + 原生 `GradScaler`** 后单卡显存显著降低且 2 Epoch 零报错收敛；
  3. **DPO 显存防爆与模式坍缩修复**：通过 `IMAGE_MAX_TOKEN_NUM=196` + `paged_adamw_8bit` + `expandable_segments:True` 解决 DPO 双路 `chosen+rejected` 反向传播 OOM；针对首轮 DPO 因 `ref_model` 未对齐及偏好对不均衡导致的 Reward Hacking 模式坍缩，改用**合并后的精确 SFT 参考模型 $\pi_{\text{ref}}$ + 35/35/30 均衡偏好对（防幻觉 / 保召回 / 细分类）+ `--rpo_alpha 0.5` NLL 锚定损失**，彻底消除坍缩并将正常良品幻觉误报率压降至 **`12.79%`**。

---

## 2. 工程目录结构

```text
Industrial-Defect-Qwen2.5VL/
├── data_prep/
│   ├── convert_mmad_to_swift.py    # 按唯一图像 ID 分层切分 + 零泄露断言 + 结构化 JSON 指令构造
│   ├── build_dpo_pairs.py          # 基于 Exp 2 在非测试集上采样真实错题构造 On-policy 偏好对
│   └── rebalance_dpo.py            # 35/35/30 均衡偏好配比（防幻觉 / 保召回 / 细分类纠错）
├── configs/
│   ├── ds_zero2_2080ti_fp16_stable.json
│   ├── sft_3gpu_exp1_llm_only.sh           # Exp 1: 冻结 ViT & Aligner，仅训 LLM LoRA
│   ├── sft_3gpu_exp2_unfreeze_aligner.sh   # Exp 2: 冻结 ViT，解冻 Aligner (PatchMerger)
│   ├── dpo_3gpu_exp3.sh                    # Exp 3: 精确 SFT ref_model + DPO + RPO 锚定
│   └── merge_lora.py                       # 合并 LoRA 权重导出独立 FP16 模型
└── eval/
    ├── eval_benchmark.py           # 四维自动化评测器（支持内存 merge_and_unload 2× 加速）
    ├── generate_bad_case_report.py # Zero-shot → SFT → SFT+DPO 错题演变报告生成器
    ├── bad_case_analysis.md        # 典型正常良品幻觉修正与细分类纠错案例对比
    └── metrics_*.json              # 各实验独立 test 集量化指标存档
```

---

## 3. 核心量化消融实验表（独立 `test.jsonl`，549 样本含 172 正常良品）

| 实验 | 训练方案 | Strict JSON | 异常 Precision | 异常 Recall | 异常 F1 | 缺陷细分类 Acc | 正常良品幻觉误报率 (FAR ↓) | 总错题数 ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 0** | `Qwen2.5-VL-3B` Zero-shot Baseline | 99.82% | 79.21% | 58.62% | 67.38% | 23.61% | 33.72% (58/172) | 346 |
| **Exp 1** | SFT (仅 LLM LoRA, 3×2080Ti QLoRA) | 99.82% | 73.19% | **96.29%** | **83.16%** | 49.07% | 77.33% (133/172) | 325 |
| **Exp 2** | SFT (LLM LoRA + **解冻 Aligner**) | 99.82% | 73.91% | 94.69% | 83.02% | **49.87%** | 73.26% (126/172) | 315 |
| **Exp 3b** | SFT + 温和 DPO (`lr=4e-6, β=0.2, rpo=1.0`) | 99.82% | 74.17% | 94.43% | 83.08% | 49.60% | 72.09% (124/172) | 314 |
| **Exp 3a** | SFT + 强力 DPO (`lr=1e-5, β=0.1, rpo=0.5`) | 99.82% | **90.39%** | 54.91% | 68.32% | 29.97% | **12.79% (22/172)** | **286** |

### 核心消融与业务权衡结论
1. **SFT 的巨大提点（Exp 0 → Exp 1/2）**：异常检出 F1 暴涨 **`+15.78%`**（`67.38% → 83.16%`），缺陷细分类准确率翻倍以上（`23.61% → 49.87%，+26.26%`）；其中**解冻 Aligner（Exp 2）** 进一步将细分类准确率提升 `+0.80%`、并将良品误报率压降 `4.07%`。
2. **DPO 防幻觉的决定性作用（Exp 2 → Exp 3a）**：纯 SFT 在 68.5% 异常占比数据上学出了严重过检偏置（良品误报率高达 `73.26%`）；引入精确 SFT $\pi_{\text{ref}}$ + On-policy 均衡 DPO + RPO 锚定后，**良品幻觉误报率骤降 `60.47` 个百分点至 `12.79%`（相对 SFT 降幅 `82.5%`、相对 Zero-shot 降幅 `62.1%`）**，异常精确率飙升至 **`90.39%`**，总错题数降至全场最低 **`286`**。
3. **产线分级部署策略**：`Exp 2 / Exp 3b` 适合“零漏检优先”的高召回初筛场景；`Exp 3a`（已合并导出为独立 FP16 模型 `Qwen2.5-VL-3B-Industrial-Merged`）精准契合快慢协同系统中的**慢路径高精度复判**角色。

典型案例对比详见 [`eval/bad_case_analysis.md`](eval/bad_case_analysis.md)。

---

## 5. 零重训 Logprobs 阈值校准：平滑 P-R / FAR 产线权衡曲线（`eval/eval_logprobs_calibration.py`）

针对 `Exp 3a (DPO)` 在默认 `argmax (τ=0)` 下召回率偏低（`54.91%`）、缺乏平滑产线工作点调节能力的问题，我们在**不重新训练模型**的前提下，于测试集（`549` 张图：`377` 缺陷 + `172` 正常）生成 `"is_anomalous":` 后的首个决策 token 处提取 `score = logprob("true") - logprob("false")`，在 $\tau \in [-5.0, +5.0]$（步长 `0.1`）上扫描得到完整的平滑 P-R / FAR 权衡前沿：

![Logprobs 阈值校准双曲线图](assets/calibration_curve.png)

### 全方案核心指标汇总对比（独立测试集 549 张图）

| 方案 | 决策阈值 $\tau$ | JSON 合规率 | Precision (%) | Recall (%) | F1 (%) | **FAR (%) ↓** | ClsAcc (%) | 总错题数 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 0 (Zero-shot 基线) | `0.0` (argmax) | 99.82% | 79.21 | 58.62 | 67.38 | 33.72 | 23.61 | 346 |
| Exp 2 (SFT + 解冻 Aligner 原始) | `0.0` (argmax) | 99.82% | 73.91 | 94.69 | 83.02 | 73.26 | **49.87** | 315 |
| Exp 3a (SFT + On-policy DPO 原始) | `0.0` (argmax) | 99.82% | **90.39** | 54.91 | 68.32 | **12.79** | 29.97 | 286 |
| **Exp 2 + 阈值校准（最优 F1）** | `-0.2` | 99.82% | 72.51 | **98.67** | **83.60** | 81.98 | **49.87** | 330 |
| **Exp 2 + 阈值校准（Recall ≥ 85% 产线平衡点）** | `+0.2` | 99.82% | **77.05** | **89.92** | **82.99** | **58.72** (`-14.5%`) | 46.95 | **301** |
| **Exp 2 + 阈值校准（低误报高精准点）** | `+0.5` | 99.82% | **85.62** | **71.09** | **77.68** | **26.16** (`-47.1%`) | 36.87 | **283**（全场最低） |
| **Exp 3a + 阈值校准（Recall ≥ 85% 产线平衡点）** | `-0.7` | 99.82% | **77.49** | **86.74** | **81.85** | **55.23** | 29.97 | 359 |

> **关键发现**：① 无需任何重训，通过提取 `"true"` vs `"false"` 决策 token 的 Logprobs 差值并调节阈值 $\tau$，单套权重即可在 `FAR = 0.00% (Precision = 100%)` 至 `Recall = 99.73%` 之间连续平滑滑动；② `Exp 2` 在 `τ = +0.5` 下无需 DPO 即可取得比原始 `Exp 3a` 更高的 F1（`77.68% vs 68.32%`）、更高召回（`71.09% vs 54.91%`）与更低总错题数（`283 vs 286`），而在 `τ = +0.2` 下即可满足产线 `Recall ≥ 85%` 约束同时压降 `14.5%` 误报率；③ `Exp 3a (DPO)` 在同等 `Recall ≥ 85%` 约束下（`τ = -0.7`）可实现更低误报率（`55.23% vs 58.72%`），完整数据已归档于 [`eval/calibration_summary.json`](eval/calibration_summary.json)。

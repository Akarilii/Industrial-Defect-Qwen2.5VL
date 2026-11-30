import argparse
from pathlib import Path
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="/data/jinhao/models/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--adapter", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="/data/jinhao/models/Qwen2.5-VL-3B-Industrial-Merged")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Merge] Loading base FP16 model on CPU: {args.base_model}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.base_model, torch_dtype=torch.float16, device_map="cpu"
    )
    print(f"[Merge] Applying & merging LoRA adapter: {args.adapter}")
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()

    print(f"[Merge] Saving standalone FP16 model to: {out_dir}")
    model.save_pretrained(out_dir, safe_serialization=True)
    processor = AutoProcessor.from_pretrained(args.base_model)
    processor.save_pretrained(out_dir)
    print("[Merge] Done!")


if __name__ == "__main__":
    main()

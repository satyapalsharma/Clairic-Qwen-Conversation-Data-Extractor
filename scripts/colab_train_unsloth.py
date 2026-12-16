#!/usr/bin/env python3
"""Google Colab A100 (40GB/80GB) & G4 (RTX PRO 6000 Blackwell 96GB) Training Script.

Fine-tunes `Qwen4-35B-A3B` in Clairic System-One mode (`reasoning_effort=off`, pre-closed `<think>`)
using Unsloth's `gguf_packed=True` workflow so the 20B N-gram (Engram/PLE) table stays memory-mapped
in host RAM/disk while LoRA adapters train strictly on slot response tokens.

Usage on Google Colab:
    python scripts/colab_train_unsloth.py \
        --config configs/train_colab_unsloth.yaml \
        --train-jsonl data/processed/train_slots.jsonl \
        --val-jsonl data/processed/val_slots.jsonl \
        --output-dir artifacts/qwen4_35b_a3b_clairic
"""

from __future__ import annotations

import argparse
from pathlib import Path
import yaml


def detect_colab_hardware_profile(cfg: dict) -> tuple[str, dict, str]:
    """Auto-selects G4 (96GB Blackwell), A100-80GB, or A100-40GB hyperparameters."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected! In Google Colab, go to Runtime -> Change runtime type -> A100 or G4."
        )

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    gpu_name = props.name
    profiles = cfg["hardware_profiles"]
    model_cfg = cfg["model"]

    print(f"[Hardware] Detected GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")

    if vram_gb >= 88.0 or "6000" in gpu_name or "Blackwell" in gpu_name:
        return (
            "colab_g4_blackwell_96gb",
            profiles["colab_g4_blackwell_96gb"],
            model_cfg["gguf_file_g4_96gb"],
        )
    if vram_gb >= 70.0:
        return (
            "colab_a100_80gb",
            profiles["colab_a100_80gb"],
            model_cfg["gguf_file_a100_80gb"],
        )
    if vram_gb >= 35.0:
        return (
            "colab_a100_40gb",
            profiles["colab_a100_40gb"],
            model_cfg["gguf_file_a100_40gb"],
        )
    if vram_gb >= 21.0:
        return (
            "colab_l4_24gb",
            profiles["colab_l4_24gb"],
            model_cfg["gguf_file_l4_24gb"],
        )
    return (
        "colab_t4_16gb",
        profiles["colab_t4_16gb"],
        model_cfg["gguf_file_t4_16gb"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Clairic-Qwen4-35B-A3B on Colab G4/A100")
    parser.add_argument("--config", default="configs/train_colab_unsloth.yaml")
    parser.add_argument("--train-jsonl", default="data/processed/train_slots.jsonl")
    parser.add_argument("--val-jsonl", default="data/processed/val_slots.jsonl")
    parser.add_argument("--output-dir", default="artifacts/qwen4_35b_a3b_clairic")
    parser.add_argument(
        "--export-merged-target",
        choices=["none", "l4_24gb", "t4_16gb", "both"],
        default="none",
        help="Optionally export full merged GGUF(s) in addition to the lightweight LoRA GGUF adapter.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Optional max optimizer steps override (-1 runs full num_train_epochs).",
    )
    parser.add_argument(
        "--resume-if-checkpoint",
        action="store_true",
        help="Resume automatically if checkpoints exist in output_dir/checkpoints.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate config and dataset without loading GPU weights.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    train_path = Path(args.train_jsonl)
    val_path = Path(args.val_jsonl)
    if not train_path.exists():
        raise FileNotFoundError(
            f"Training JSONL not found at {train_path}. Run `python scripts/generate_seed_multilingual.py` first."
        )

    if args.dry_run:
        num_train = sum(1 for _ in train_path.open(encoding="utf-8"))
        num_val = sum(1 for _ in val_path.open(encoding="utf-8")) if val_path.exists() else 0
        print(f"[Dry-Run OK] Config validated. train_slots={num_train}, val_slots={num_val}")
        return

    # Lazy-import GPU training dependencies inside Colab runtime (import `unsloth` FIRST!)
    import inspect
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    profile_name, hw_cfg, gguf_file = detect_colab_hardware_profile(cfg)
    print(f"[Profile] Using hardware profile '{profile_name}' with GGUF '{gguf_file}'")

    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    train_cfg = cfg["training"]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Qwen4-35B-A3B (stock split-PLE or single-file TableFree) with packed GGUF
    load_repo = model_cfg["hf_gguf_repo"]
    if model_cfg.get("hf_base_repo") and model_cfg.get("tokenizer_subfolder"):
        import shutil
        from huggingface_hub import hf_hub_download

        local_stage = out_dir / "_staged_gguf_base"
        local_stage.mkdir(parents=True, exist_ok=True)
        base_repo = str(model_cfg["hf_base_repo"])
        tok_sub = str(model_cfg["tokenizer_subfolder"]).strip("/")
        print(f"[Stage] Assembling local TableFree config + fast tokenizer + GGUF in {local_stage}...", flush=True)
        for cfg_name in ("config.json", "generation_config.json"):
            src_p = hf_hub_download(repo_id=base_repo, filename=cfg_name)
            shutil.copyfile(src_p, local_stage / cfg_name)
        for tok_name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
            try:
                src_p = hf_hub_download(repo_id=base_repo, filename=f"{tok_sub}/{tok_name}")
                shutil.copyfile(src_p, local_stage / tok_name)
            except Exception:
                pass
        gguf_cached = Path(hf_hub_download(repo_id=load_repo, filename=gguf_file))
        gguf_dest = local_stage / Path(gguf_file).name
        if gguf_dest.exists() or gguf_dest.is_symlink():
            gguf_dest.unlink()
        gguf_dest.symlink_to(gguf_cached.resolve())
        load_repo = str(local_stage)
        gguf_file = gguf_dest.name

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=load_repo,
        gguf_file=gguf_file,
        gguf_packed=bool(model_cfg.get("gguf_packed", True)),
        offload_layers=hw_cfg.get("offload_layers", model_cfg.get("offload_layers", "auto")),
        max_seq_length=int(hw_cfg["max_seq_length"]),
        dtype=None,
        load_in_4bit=False,
    )

    # 2. Attach LoRA adapters ONLY to attention/DeltaNet + MoE projections (20B N-gram stays frozen!)
    model = FastLanguageModel.get_peft_model(
        model,
        r=int(lora_cfg["r"]),
        target_modules=list(lora_cfg["target_modules"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        bias=str(lora_cfg["bias"]),
        use_gradient_checkpointing=lora_cfg.get("use_gradient_checkpointing", "unsloth"),
        random_state=int(train_cfg["seed"]),
    )

    # 3. Load pre-formatted parallel-slot SFT JSONL (`formatted_text` has pre-closed `<think>\n\n</think>\n`)
    data_files = {"train": str(train_path)}
    if val_path.exists():
        data_files["validation"] = str(val_path)
    dataset = load_dataset("json", data_files=data_files)

    sft_sig_params = inspect.signature(SFTConfig.__init__).parameters
    len_kwarg = (
        {"max_length": int(hw_cfg["max_seq_length"])}
        if "max_length" in sft_sig_params
        else {"max_seq_length": int(hw_cfg["max_seq_length"])}
    )

    pack_kwarg = (
        {"packing": bool(train_cfg.get("packing", True))}
        if "packing" in sft_sig_params
        else {}
    )

    sft_args = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        dataset_text_field="formatted_text",
        **len_kwarg,
        **pack_kwarg,
        per_device_train_batch_size=int(hw_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(hw_cfg["gradient_accumulation_steps"]),
        learning_rate=float(train_cfg["learning_rate"]),
        lr_scheduler_type=str(train_cfg["lr_scheduler_type"]),
        warmup_ratio=float(train_cfg["warmup_ratio"]),
        num_train_epochs=float(train_cfg["num_train_epochs"]),
        max_steps=int(args.max_steps),
        weight_decay=float(train_cfg["weight_decay"]),
        bf16=bool(hw_cfg.get("bf16", True)),
        fp16=bool(hw_cfg.get("fp16", False)),
        optim=str(hw_cfg["optim"]),
        logging_steps=10,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        dataloader_num_workers=2,
        seed=int(train_cfg["seed"]),
        report_to="none",
    )

    trainer_sig_params = inspect.signature(SFTTrainer.__init__).parameters
    tok_kwarg = (
        {"tokenizer": tokenizer}
        if "tokenizer" in trainer_sig_params
        else {"processing_class": tokenizer}
    )

    trainer = SFTTrainer(
        model=model,
        **tok_kwarg,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        args=sft_args,
    )

    # 4. Mask loss on the long transcript prefix: train STRICTLY on slot output tokens!
    if train_cfg.get("train_on_responses_only", True):
        trainer = train_on_responses_only(
            trainer,
            instruction_part="<|im_start|>user\n",
            response_part="<|im_start|>assistant\n<think>\n\n</think>\n",
        )

    print("[Training] Starting Clairic System-One slot fine-tuning...", flush=True)
    import json
    import torch

    torch.cuda.reset_peak_memory_stats()
    ckpt_dir = out_dir / "checkpoints"
    has_ckpts = ckpt_dir.exists() and any(ckpt_dir.glob("checkpoint-*"))
    resume_arg = True if (args.resume_if_checkpoint and has_ckpts) else None
    if resume_arg:
        print(f"[Resume] Resuming from latest checkpoint in {ckpt_dir}...", flush=True)
    train_result = trainer.train(resume_from_checkpoint=resume_arg)
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    metrics_payload = {
        "hardware_profile": profile_name,
        "gpu_name": torch.cuda.get_device_name(0),
        "gguf_file": gguf_file,
        "peak_vram_allocated_gb": round(peak_vram_gb, 3),
        "train_runtime_sec": round(train_result.metrics.get("train_runtime", 0.0), 2),
        "final_train_loss": train_result.training_loss,
        "log_history": trainer.state.log_history,
    }
    (out_dir / "training_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    print(f"[Metrics] Peak VRAM={peak_vram_gb:.2f} GB | Final Loss={train_result.training_loss:.4f}", flush=True)

    # 5. Save HF PEFT adapter + llama.cpp GGUF LoRA adapter (hot-loadable via `llama-server --lora`)
    peft_dir = out_dir / "peft_adapter"
    model.save_pretrained(str(peft_dir))
    tokenizer.save_pretrained(str(peft_dir))
    print(f"[Saved] PEFT adapter -> {peft_dir}")

    if cfg.get("export", {}).get("save_lora_gguf", True):
        lora_gguf_dir = out_dir / "lora_gguf"
        model.save_pretrained_gguf(
            str(lora_gguf_dir),
            tokenizer,
            save_method="lora",
        )
        print(f"[Saved] llama-server compatible LoRA GGUF -> {lora_gguf_dir}")

    export_cfg = cfg.get("export", {})
    if args.export_merged_target in ("l4_24gb", "both"):
        q_l4 = export_cfg.get("merged_quant_l4_24gb", "q4_k_m")
        model.save_pretrained_gguf(str(out_dir / f"merged_{q_l4}"), tokenizer, quantization_method=q_l4)
    if args.export_merged_target in ("t4_16gb", "both"):
        q_t4 = export_cfg.get("merged_quant_t4_16gb", "q3_k_s")
        model.save_pretrained_gguf(str(out_dir / f"merged_{q_t4}"), tokenizer, quantization_method=q_t4)


if __name__ == "__main__":
    main()

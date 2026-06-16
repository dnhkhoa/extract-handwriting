from __future__ import annotations

import argparse
import inspect
import logging
from pathlib import Path
from typing import Any

from htr_training.config import load_yaml, resolve_path, save_yaml
from htr_training.logging_utils import setup_logging
from htr_training.seed import set_seed
from htr_training.unsloth_vlm_dataset import UnslothVisionOCRDataset

LOGGER = logging.getLogger(__name__)


def _import_unsloth_stack() -> tuple[Any, Any, Any, Any]:
    try:
        import torch
        from unsloth import FastVisionModel
        from unsloth.trainer import UnslothVisionDataCollator
        from transformers import TrainingArguments
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise ImportError(
            "Unsloth VLM training dependencies are missing. Install them explicitly after CUDA PyTorch works:\n"
            "  pip install -r training/requirements-unsloth.txt\n"
            "On Windows, verify `python -m htr_training.env_check` first. Unsloth requires a working PyTorch/CUDA stack."
        ) from exc
    sft_args_cls = SFTConfig if SFTConfig is not None else TrainingArguments
    return torch, FastVisionModel, UnslothVisionDataCollator, (SFTTrainer, sft_args_cls)


def _cls_kwargs(cls: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(cls.__init__).parameters
    if "eval_strategy" in parameters and "evaluation_strategy" in kwargs:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
    if "processing_class" in parameters and "tokenizer" in kwargs:
        kwargs["processing_class"] = kwargs.pop("tokenizer")
    return {k: v for k, v in kwargs.items() if k in parameters}


def _require_cuda(torch: Any, allow_cpu: bool) -> None:
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        LOGGER.info("CUDA available: using GPU 0: %s (%.1f GB VRAM)", device_name, total_vram)
        return
    if allow_cpu:
        LOGGER.warning("CUDA unavailable. CPU mode is only useful for tiny smoke tests.")
        return
    raise RuntimeError(
        "CUDA is not available. Unsloth VLM OCR fine-tuning is GPU-only for practical runs. "
        "Fix CUDA PyTorch first or set training.allow_cpu: true only for a tiny smoke test."
    )


def _tokenizer_from_processing_class(processing_class: Any) -> Any:
    return getattr(processing_class, "tokenizer", processing_class)


def _resolve_special_token(tokenizer: Any, configured: str | None, fallback_attr: str, fallback_token: str) -> str:
    if configured:
        token_id = tokenizer.convert_tokens_to_ids(configured)
        if token_id is not None and token_id != tokenizer.unk_token_id:
            return configured
        raise ValueError(
            f"Configured token {configured!r} is not present in the processor vocabulary. "
            f"Use an existing token such as {fallback_token!r}."
        )
    fallback = getattr(tokenizer, fallback_attr, None)
    if fallback:
        return str(fallback)
    token_id = tokenizer.convert_tokens_to_ids(fallback_token)
    if token_id is not None and token_id != tokenizer.unk_token_id:
        return fallback_token
    raise ValueError(f"Could not resolve a valid {fallback_attr}; checked tokenizer and {fallback_token!r}.")


def _first_parameter_dtype(model: Any) -> Any | None:
    try:
        return next(model.parameters()).dtype
    except StopIteration:
        return None
    except Exception:
        return None


def run(config_path: Path) -> None:
    cfg = load_yaml(config_path)
    project = cfg.get("project", {})
    paths = cfg.get("paths", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    lora_cfg = cfg.get("lora", {})
    prompt_cfg = cfg.get("prompt", {})
    seed = int(project.get("seed", 42))
    set_seed(seed)

    experiment_name = str(project.get("experiment_name", "unsloth_vlm_ocr"))
    experiment_dir = resolve_path(paths.get("experiment_dir", f"training/experiments/{experiment_name}"))
    output_dir = resolve_path(paths.get("output_dir", "training/checkpoints/unsloth_vlm"))
    setup_logging(experiment_dir / "train.log")
    save_yaml(experiment_dir / "config_snapshot.yaml", cfg)

    torch, FastVisionModel, UnslothVisionDataCollator, trainer_stack = _import_unsloth_stack()
    SFTTrainer, sft_args_cls = trainer_stack
    _require_cuda(torch, allow_cpu=bool(train_cfg.get("allow_cpu", False)))

    model_name = str(model_cfg.get("name_or_path", "unsloth/Qwen2.5-VL-3B-Instruct-unsloth-bnb-4bit"))
    LOGGER.info("Loading Unsloth VLM model: %s", model_name)
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name,
        load_in_4bit=bool(model_cfg.get("load_in_4bit", True)),
        use_gradient_checkpointing=model_cfg.get("use_gradient_checkpointing", "unsloth"),
        max_seq_length=int(model_cfg.get("max_seq_length", 1024)),
    )
    text_tokenizer = _tokenizer_from_processing_class(tokenizer)
    eos_token = _resolve_special_token(
        text_tokenizer,
        train_cfg.get("eos_token"),
        "eos_token",
        "<|im_end|>",
    )
    pad_token = _resolve_special_token(
        text_tokenizer,
        train_cfg.get("pad_token"),
        "pad_token",
        eos_token,
    )
    LOGGER.info("Using SFT special tokens: eos_token=%r, pad_token=%r", eos_token, pad_token)
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=bool(lora_cfg.get("finetune_vision_layers", True)),
        finetune_language_layers=bool(lora_cfg.get("finetune_language_layers", True)),
        finetune_attention_modules=bool(lora_cfg.get("finetune_attention_modules", True)),
        finetune_mlp_modules=bool(lora_cfg.get("finetune_mlp_modules", True)),
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 16)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.0)),
        bias=str(lora_cfg.get("bias", "none")),
        target_modules=lora_cfg.get("target_modules", "all-linear"),
        random_state=seed,
    )

    instruction = str(prompt_cfg.get("instruction") or "")
    train_dataset = UnslothVisionOCRDataset(paths["train_jsonl"], instruction=instruction)
    val_dataset = UnslothVisionOCRDataset(paths["val_jsonl"], instruction=instruction)

    model_dtype = _first_parameter_dtype(model)
    use_fp16 = bool(train_cfg.get("fp16", True)) and torch.cuda.is_available()
    use_bf16 = bool(train_cfg.get("bf16", False)) and torch.cuda.is_available()
    if model_dtype == torch.bfloat16 and use_fp16:
        LOGGER.warning("Model parameters are bfloat16; overriding trainer precision to bf16=True, fp16=False.")
        use_fp16 = False
        use_bf16 = True
    elif model_dtype == torch.float16 and use_bf16:
        LOGGER.warning("Model parameters are float16; overriding trainer precision to fp16=True, bf16=False.")
        use_fp16 = True
        use_bf16 = False
    LOGGER.info("Trainer precision: model_dtype=%s, fp16=%s, bf16=%s", model_dtype, use_fp16, use_bf16)

    args_kwargs = {
        "output_dir": str(output_dir),
        "num_train_epochs": float(train_cfg.get("epochs", 2)),
        "per_device_train_batch_size": int(train_cfg.get("batch_size", 1)),
        "per_device_eval_batch_size": int(train_cfg.get("eval_batch_size", 1)),
        "gradient_accumulation_steps": int(train_cfg.get("gradient_accumulation_steps", 8)),
        "learning_rate": float(train_cfg.get("learning_rate", 2e-4)),
        "weight_decay": float(train_cfg.get("weight_decay", 0.0)),
        "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.03)),
        "eos_token": eos_token,
        "pad_token": pad_token,
        "lr_scheduler_type": str(train_cfg.get("scheduler", "cosine")),
        "fp16": use_fp16,
        "bf16": use_bf16,
        "logging_steps": int(train_cfg.get("logging_steps", 25)),
        "eval_steps": int(train_cfg.get("eval_steps", 500)),
        "save_steps": int(train_cfg.get("save_steps", 500)),
        "save_total_limit": int(train_cfg.get("save_total_limit", 3)),
        "evaluation_strategy": "steps",
        "report_to": ["tensorboard"],
        "logging_dir": str(experiment_dir / "tensorboard"),
        "seed": seed,
        "data_seed": seed,
        "dataloader_num_workers": int(train_cfg.get("num_workers", 0)),
        "remove_unused_columns": False,
    }
    if train_cfg.get("max_steps") is not None:
        args_kwargs["max_steps"] = int(train_cfg["max_steps"])
    training_args = sft_args_cls(**_cls_kwargs(sft_args_cls, args_kwargs))
    if hasattr(training_args, "eos_token"):
        training_args.eos_token = eos_token
    if hasattr(training_args, "pad_token"):
        training_args.pad_token = pad_token
    LOGGER.info(
        "SFTConfig tokens after construction: eos_token=%r, pad_token=%r",
        getattr(training_args, "eos_token", None),
        getattr(training_args, "pad_token", None),
    )

    trainer = SFTTrainer(
        **_cls_kwargs(
            SFTTrainer,
            {
                "model": model,
                "tokenizer": tokenizer,
                "train_dataset": train_dataset,
                "eval_dataset": val_dataset,
                "data_collator": UnslothVisionDataCollator(model, tokenizer),
                "args": training_args,
            },
        )
    )
    LOGGER.info("Starting Unsloth VLM OCR R&D training. Output: %s", output_dir)
    trainer.train()
    trainer.save_model(str(output_dir / "final_lora"))
    tokenizer.save_pretrained(str(output_dir / "final_lora"))
    LOGGER.info("Unsloth VLM LoRA saved to %s", output_dir / "final_lora")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune an Unsloth VLM for Vietnamese line OCR R&D.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()

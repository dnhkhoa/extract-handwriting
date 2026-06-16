from __future__ import annotations

import argparse
import inspect
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from htr_training.augmentations import AugmentationConfig, SafeLineAugmenter
from htr_training.collator import TrOCRDataCollator
from htr_training.config import load_yaml, resolve_path, save_yaml
from htr_training.dataset import TrOCRLineDataset, read_jsonl
from htr_training.error_analysis import predict_and_report
from htr_training.logging_utils import setup_logging
from htr_training.metrics import cer, line_accuracy, wer
from htr_training.seed import set_seed
from htr_training.source_weighted_dataset import SourceWeightedTrOCRLineDataset

LOGGER = logging.getLogger(__name__)


def _import_training_stack() -> tuple[Any, Any, Any, Any, Any, Any]:
    try:
        import torch
        from transformers import (
            AutoProcessor,
            EarlyStoppingCallback,
            Seq2SeqTrainer,
            Seq2SeqTrainingArguments,
            TrOCRProcessor,
            VisionEncoderDecoderModel,
        )
    except ImportError as exc:
        raise ImportError(
            "Training requires torch, transformers, and accelerate. "
            "Install with `pip install -r training/requirements-training.txt`."
        ) from exc
    return torch, AutoProcessor, EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments, TrOCRProcessor, VisionEncoderDecoderModel


def load_processor(model_name: str, AutoProcessor: Any, TrOCRProcessor: Any) -> Any:
    try:
        return TrOCRProcessor.from_pretrained(model_name)
    except Exception:
        return AutoProcessor.from_pretrained(model_name)


def configure_model(model: Any, processor: Any, max_length: int = 192, generation_cfg: dict[str, Any] | None = None) -> None:
    generation_cfg = generation_cfg or {}
    tokenizer = processor.tokenizer
    decoder_start_token_id = (
        tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    )
    model.config.decoder_start_token_id = decoder_start_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.generation_config.decoder_start_token_id = decoder_start_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.max_length = int(generation_cfg.get("max_length", max_length))
    if generation_cfg.get("max_new_tokens") is not None:
        model.generation_config.max_new_tokens = int(generation_cfg["max_new_tokens"])
    model.generation_config.early_stopping = True
    model.generation_config.no_repeat_ngram_size = int(generation_cfg.get("no_repeat_ngram_size", 3))
    model.generation_config.length_penalty = float(generation_cfg.get("length_penalty", 2.0))
    model.generation_config.num_beams = int(generation_cfg.get("num_beams", 4))


def make_compute_metrics(processor: Any):
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id
    if pad_token_id is None:
        pad_token_id = 0

    def clean_ids_for_decode(token_ids: Any) -> np.ndarray:
        ids = np.asarray(token_ids)
        if ids.ndim == 3:
            ids = ids.argmax(axis=-1)
        ids = ids.astype(np.int64, copy=False)
        ids[ids < 0] = int(pad_token_id)
        return ids

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        pred_ids = eval_pred.predictions
        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]
        label_ids = eval_pred.label_ids
        pred_texts = processor.batch_decode(clean_ids_for_decode(pred_ids), skip_special_tokens=True)
        label_texts = processor.batch_decode(clean_ids_for_decode(label_ids), skip_special_tokens=True)
        return {
            "cer": float(np.mean([cer(gt, pred) for gt, pred in zip(label_texts, pred_texts)])),
            "wer": float(np.mean([wer(gt, pred) for gt, pred in zip(label_texts, pred_texts)])),
            "line_accuracy": float(
                np.mean([line_accuracy(gt, pred) for gt, pred in zip(label_texts, pred_texts)])
            ),
        }

    return compute_metrics


def _training_args_cls_kwargs(cls: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(cls.__init__).parameters
    if "eval_strategy" in parameters and "evaluation_strategy" in kwargs:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
    return {k: v for k, v in kwargs.items() if k in parameters}


def _trainer_cls_kwargs(cls: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(cls.__init__).parameters
    if "processing_class" in parameters and "tokenizer" in kwargs:
        kwargs["processing_class"] = kwargs.pop("tokenizer")
    return {k: v for k, v in kwargs.items() if k in parameters}


def _validate_training_schedule(train_cfg: dict[str, Any]) -> None:
    eval_steps = int(train_cfg.get("eval_steps", 500))
    save_steps = int(train_cfg.get("save_steps", 500))
    if eval_steps <= 0 or save_steps <= 0:
        raise ValueError("training.eval_steps and training.save_steps must both be positive integers.")
    if save_steps % eval_steps != 0:
        raise ValueError(
            "Invalid training schedule: because load_best_model_at_end is enabled, "
            f"training.save_steps ({save_steps}) must be a round multiple of "
            f"training.eval_steps ({eval_steps}). Set save_steps to {eval_steps}, "
            f"{eval_steps * 2}, or another multiple."
        )


def _checkpoint_step(path: Path) -> int:
    try:
        return int(path.name.rsplit("-", 1)[-1])
    except ValueError:
        return -1


def _find_latest_checkpoint(output_dir: Path) -> Path | None:
    if not output_dir.exists():
        return None
    checkpoints = [
        path
        for path in output_dir.iterdir()
        if path.is_dir() and path.name.startswith("checkpoint-") and _checkpoint_step(path) >= 0
    ]
    if not checkpoints:
        return None
    return max(checkpoints, key=_checkpoint_step)


def run(config_path: Path, resume: bool = False, resume_weights_only: bool = False) -> None:
    cfg = load_yaml(config_path)
    project = cfg.get("project", {})
    paths = cfg.get("paths", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    sampling_cfg = cfg.get("sampling", {})
    _validate_training_schedule(train_cfg)
    seed = int(project.get("seed", 42))
    set_seed(seed)

    experiment_name = str(project.get("experiment_name", "trocr_experiment"))
    experiment_dir = resolve_path(paths.get("experiment_dir", f"training/experiments/{experiment_name}"))
    report_dir = resolve_path(paths.get("report_dir", "training/reports/error_analysis"))
    setup_logging(experiment_dir / "train.log")
    save_yaml(experiment_dir / "config_snapshot.yaml", cfg)

    torch, AutoProcessor, EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments, TrOCRProcessor, VisionEncoderDecoderModel = _import_training_stack()
    cuda_available = torch.cuda.is_available()
    allow_cpu = bool(train_cfg.get("allow_cpu", False))
    if not cuda_available and not allow_cpu:
        raise RuntimeError(
            "CUDA is not available. For real TrOCR fine-tuning use an NVIDIA GPU. "
            "Set training.allow_cpu: true only for debugging small runs."
        )
    if cuda_available:
        device_name = torch.cuda.get_device_name(0)
        total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        LOGGER.info("CUDA available: using GPU 0: %s (%.1f GB VRAM)", device_name, total_vram)
    else:
        LOGGER.warning("CUDA unavailable and CPU fallback is enabled. Training will be very slow.")

    output_dir = resolve_path(paths.get("output_dir", "training/checkpoints/trocr"))
    checkpoint_for_weights: Path | None = None
    if resume_weights_only:
        configured_checkpoint = train_cfg.get("resume_from_checkpoint")
        checkpoint_for_weights = resolve_path(configured_checkpoint) if configured_checkpoint else _find_latest_checkpoint(output_dir)
        if checkpoint_for_weights is None or not checkpoint_for_weights.exists():
            raise FileNotFoundError(
                "Could not find a checkpoint for --resume-weights-only. "
                f"Checked training.resume_from_checkpoint and checkpoint-* under {output_dir}."
            )
        LOGGER.warning(
            "Using weights-only resume from %s. Optimizer, scheduler, and global step will start fresh. "
            "Use normal --resume after upgrading torch to >=2.6 if exact optimizer-state continuation is required.",
            checkpoint_for_weights,
        )

    model_name = str(checkpoint_for_weights or model_cfg.get("name_or_path", "microsoft/trocr-base-handwritten"))
    LOGGER.info("Loading processor and model: %s", model_name)
    processor = load_processor(model_name, AutoProcessor, TrOCRProcessor)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    image_height = int(model_cfg.get("image_height", 64))
    max_width = int(model_cfg.get("max_image_width", 1024))
    max_target_length = int(model_cfg.get("max_target_length", 192))
    train_jsonl = resolve_path(paths["train_jsonl"])
    val_jsonl = resolve_path(paths["val_jsonl"])
    _assert_prepared_split_ready(train_jsonl, "train")
    _assert_prepared_split_ready(val_jsonl, "val")
    configure_model(model, processor, max_length=max_target_length, generation_cfg=cfg.get("generation"))
    if bool(train_cfg.get("gradient_checkpointing", False)):
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        if hasattr(model, "decoder") and hasattr(model.decoder.config, "use_cache"):
            model.decoder.config.use_cache = False

    train_dataset_cls = SourceWeightedTrOCRLineDataset if bool(sampling_cfg.get("enabled", False)) else TrOCRLineDataset
    train_dataset_kwargs: dict[str, Any] = {}
    if bool(sampling_cfg.get("enabled", False)):
        train_dataset_kwargs.update(
            {
                "source_weights": sampling_cfg.get("source_weights"),
                "paper_type_weights": sampling_cfg.get("paper_type_weights"),
                "seed": seed,
                "target_size": sampling_cfg.get("target_size"),
                "report_path": Path(sampling_cfg["report_path"]) if sampling_cfg.get("report_path") else None,
            }
        )
    train_dataset = train_dataset_cls(
        train_jsonl,
        processor,
        image_height,
        max_width,
        max_target_length,
        augmenter=SafeLineAugmenter(AugmentationConfig.from_dict(cfg.get("augment"))),
        **train_dataset_kwargs,
    )
    val_dataset = TrOCRLineDataset(
        val_jsonl,
        processor,
        image_height,
        max_width,
        max_target_length,
        augmenter=None,
    )

    args_kwargs = {
        "output_dir": str(output_dir),
        "overwrite_output_dir": bool(train_cfg.get("overwrite_output_dir", True)),
        "num_train_epochs": float(train_cfg.get("epochs", 30)),
        "per_device_train_batch_size": int(train_cfg.get("batch_size", 4)),
        "per_device_eval_batch_size": int(train_cfg.get("eval_batch_size", 4)),
        "gradient_accumulation_steps": int(train_cfg.get("gradient_accumulation_steps", 2)),
        "learning_rate": float(train_cfg.get("learning_rate", 5e-5)),
        "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
        "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.05)),
        "lr_scheduler_type": str(train_cfg.get("scheduler", "cosine")),
        "fp16": bool(train_cfg.get("fp16", True)) and cuda_available,
        "bf16": bool(train_cfg.get("bf16", False)) and cuda_available,
        "max_grad_norm": float(train_cfg.get("gradient_clip_norm", 1.0)),
        "evaluation_strategy": "steps",
        "eval_steps": int(train_cfg.get("eval_steps", 500)),
        "save_steps": int(train_cfg.get("save_steps", 500)),
        "logging_steps": int(train_cfg.get("logging_steps", 50)),
        "save_total_limit": int(train_cfg.get("save_total_limit", 3)),
        "predict_with_generate": True,
        "generation_max_length": int((cfg.get("generation") or {}).get("max_new_tokens", max_target_length)),
        "load_best_model_at_end": True,
        "metric_for_best_model": "cer",
        "greater_is_better": False,
        "dataloader_num_workers": int(train_cfg.get("num_workers", 2)),
        "dataloader_pin_memory": bool(train_cfg.get("pin_memory", True)),
        "dataloader_persistent_workers": bool(train_cfg.get("persistent_workers", False)),
        "report_to": ["tensorboard"],
        "logging_dir": str(experiment_dir / "tensorboard"),
        "seed": seed,
        "data_seed": seed,
        "remove_unused_columns": False,
    }
    training_args = Seq2SeqTrainingArguments(**_training_args_cls_kwargs(Seq2SeqTrainingArguments, args_kwargs))
    LOGGER.info(
        "Trainer device=%s, n_gpu=%s, fp16=%s, train_batch_size=%s, grad_accum=%s",
        training_args.device,
        training_args.n_gpu,
        training_args.fp16,
        training_args.per_device_train_batch_size,
        training_args.gradient_accumulation_steps,
    )
    trainer = Seq2SeqTrainer(
        **_trainer_cls_kwargs(
            Seq2SeqTrainer,
            {
                "model": model,
                "args": training_args,
                "train_dataset": train_dataset,
                "eval_dataset": val_dataset,
                "data_collator": TrOCRDataCollator(),
                "tokenizer": processor,
                "compute_metrics": make_compute_metrics(processor),
                "callbacks": [
                    EarlyStoppingCallback(
                        early_stopping_patience=int(train_cfg.get("early_stopping_patience", 5))
                    )
                ],
            },
        )
    )

    resume_path = train_cfg.get("resume_from_checkpoint")
    if resume and not resume_path:
        latest = output_dir / "latest"
        resume_path = str(latest) if latest.exists() else True
    try:
        LOGGER.info("Starting training. Output: %s", output_dir)
        trainer.train(resume_from_checkpoint=resume_path if resume and not resume_weights_only else None)
    except ValueError as exc:
        message = str(exc)
        if "torch.load" in message and "upgrade torch" in message:
            raise RuntimeError(
                "Cannot resume optimizer/scheduler state because this Transformers version blocks torch.load "
                "with PyTorch < 2.6. Fix options:\n"
                "1) Upgrade CUDA PyTorch to >=2.6 and run normal --resume, or\n"
                "2) Run with --resume-weights-only to load model weights from the latest checkpoint and restart "
                "optimizer/scheduler."
            ) from exc
        raise
    except RuntimeError as exc:
        message = str(exc).lower()
        if "out of memory" in message or "cuda" in message and "memory" in message:
            raise RuntimeError(
                "CUDA out of memory during TrOCR fine-tuning. Try: reduce batch_size, reduce "
                "max_image_width, increase gradient_accumulation_steps, enable fp16, or use a larger GPU."
            ) from exc
        raise

    best_dir = output_dir / "best"
    latest_dir = output_dir / "latest"
    trainer.save_model(str(best_dir))
    processor.save_pretrained(str(best_dir))
    trainer.save_model(str(latest_dir))
    processor.save_pretrained(str(latest_dir))

    val_metrics = predict_and_report(trainer, processor, val_dataset, report_dir, "val")
    (experiment_dir / "best_metrics.json").write_text(
        json.dumps(val_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metrics_history = trainer.state.log_history
    (experiment_dir / "metrics.json").write_text(
        json.dumps(metrics_history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    try:
        import pandas as pd

        pd.DataFrame(metrics_history).to_csv(experiment_dir / "metrics.csv", index=False)
    except Exception:
        LOGGER.warning("Could not write metrics.csv", exc_info=True)
    dataset_report_dir = resolve_path("training/experiments/dataset_preparation")
    source_stats = dataset_report_dir / "dataset_statistics.json"
    source_failures = dataset_report_dir / "failed_samples.jsonl"
    if source_stats.exists():
        shutil.copy2(source_stats, experiment_dir / "dataset_statistics.json")
    else:
        dataset_stats = {
            "train_count": len(train_dataset),
            "val_count": len(val_dataset),
            "image_height": image_height,
            "max_image_width": max_width,
        }
        (experiment_dir / "dataset_statistics.json").write_text(
            json.dumps(dataset_stats, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if source_failures.exists():
        shutil.copy2(source_failures, experiment_dir / "failed_samples.jsonl")
    else:
        (experiment_dir / "failed_samples.jsonl").write_text("", encoding="utf-8")
    LOGGER.info("Best checkpoint saved to %s", best_dir)


def _assert_prepared_split_ready(path: Path, split_name: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared {split_name} split not found: {path}\n"
            "Run: python -m htr_training.split_dataset --config training/configs/dataset.yaml"
        )
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(
            f"Prepared {split_name} split is empty: {path}\n"
            "Your custom training dataset is currently empty. Add cropped line images under "
            "training/data/custom/lines and JSONL labels in "
            "training/data/custom/annotations/line_annotations.jsonl, then run:\n"
            "python -m htr_training.split_dataset --config training/configs/dataset.yaml"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune TrOCR for Vietnamese handwritten line OCR.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--resume-weights-only",
        action="store_true",
        help="Load model weights from the latest checkpoint without loading optimizer/scheduler state.",
    )
    args = parser.parse_args()
    run(args.config, resume=args.resume, resume_weights_only=args.resume_weights_only)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from htr_training.config import load_yaml, resolve_path
from htr_training.dataset import read_jsonl, write_jsonl
from htr_training.image_io import read_image_rgb, resize_line_preserve_aspect
from htr_training.metrics import cer, line_accuracy, wer
from htr_training.text_normalizer import normalize_text


DEFAULT_DATASETS = [
    {
        "name": "public_v2_test",
        "jsonl": "training/data/public/normalized/viet_handwriting_ocr_v2_test.jsonl",
    },
    {
        "name": "public_v1_test",
        "jsonl": "training/data/public/normalized/viet_handwriting_ocr_v1_test.jsonl",
        "optional": True,
    },
    {
        "name": "custom_blank_test",
        "jsonl": "training/data/custom/annotations/blank_test.jsonl",
        "optional": True,
        "paper_type": "blank",
    },
    {
        "name": "custom_lined_test",
        "jsonl": "training/data/custom/annotations/lined_test.jsonl",
        "optional": True,
        "paper_type": "lined",
    },
    {
        "name": "custom_grid_test",
        "jsonl": "training/data/custom/annotations/grid_test.jsonl",
        "optional": True,
        "paper_type": "grid",
    },
]


def run_benchmark(config_path: Path, checkpoint: Path, output_dir: Path | None = None) -> None:
    cfg = load_yaml(config_path)
    model_cfg = cfg.get("model", {})
    benchmark_cfg = cfg.get("benchmark", {})
    output_dir = resolve_path(output_dir or benchmark_cfg.get("output_dir", "training/reports/final_benchmark"))
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = resolve_path(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    try:
        import torch
        from transformers import AutoProcessor, VisionEncoderDecoderModel
    except ImportError as exc:
        raise ImportError("Benchmark requires transformers and torch.") from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(str(checkpoint))
    model = VisionEncoderDecoderModel.from_pretrained(str(checkpoint)).to(device)
    model.eval()

    image_height = int(model_cfg.get("image_height", 64))
    max_width = int(model_cfg.get("max_image_width", 1024))
    max_new_tokens = int((cfg.get("generation") or {}).get("max_new_tokens", model_cfg.get("max_target_length", 192)))
    num_beams = int((cfg.get("generation") or {}).get("num_beams", 4))
    eval_batch_size = int(cfg.get("training", {}).get("eval_batch_size", 4))
    dataset_specs = benchmark_cfg.get("datasets") or DEFAULT_DATASETS

    all_predictions: list[dict[str, Any]] = []
    for spec in dataset_specs:
        jsonl_path = resolve_path(spec["jsonl"])
        if not jsonl_path.exists():
            if spec.get("optional", False):
                continue
            raise FileNotFoundError(f"Benchmark dataset not found: {jsonl_path}")
        rows = read_jsonl(jsonl_path)
        predictions = predict_rows(
            rows=rows,
            dataset_name=str(spec["name"]),
            model=model,
            processor=processor,
            device=device,
            image_height=image_height,
            max_width=max_width,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            batch_size=eval_batch_size,
            torch_module=torch,
            override_paper_type=spec.get("paper_type"),
        )
        all_predictions.extend(predictions)

    if not all_predictions:
        raise ValueError("No benchmark datasets were available; nothing to evaluate.")

    write_jsonl(output_dir / "predictions.jsonl", all_predictions)
    df = pd.DataFrame(all_predictions)
    df.to_csv(output_dir / "error_analysis.csv", index=False, encoding="utf-8-sig")
    metrics_by_dataset = grouped_metrics(df, "dataset")
    metrics_by_paper_type = grouped_metrics(df, "paper_type")
    metrics_by_source = grouped_metrics(df, "source")
    metrics_by_length_bucket = grouped_metrics(df, "text_length_bucket")
    metrics_by_width_bucket = grouped_metrics(df, "image_width_bucket")
    (output_dir / "metrics_by_dataset.json").write_text(json.dumps(metrics_by_dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "metrics_by_paper_type.json").write_text(json.dumps(metrics_by_paper_type, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "metrics_by_source.json").write_text(json.dumps(metrics_by_source, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "metrics_by_text_length_bucket.json").write_text(json.dumps(metrics_by_length_bucket, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "metrics_by_image_width_bucket.json").write_text(json.dumps(metrics_by_width_bucket, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(render_summary(metrics_by_dataset, metrics_by_paper_type), encoding="utf-8")
    print(f"Final benchmark written to {output_dir}")


def predict_rows(
    rows: list[dict[str, Any]],
    dataset_name: str,
    model: Any,
    processor: Any,
    device: str,
    image_height: int,
    max_width: int,
    max_new_tokens: int,
    num_beams: int,
    batch_size: int,
    torch_module: Any,
    override_paper_type: str | None = None,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    batch_images: list[Any] = []
    batch_rows: list[dict[str, Any]] = []
    for row in tqdm(rows, desc=f"benchmark:{dataset_name}", unit="line"):
        image = read_image_rgb(resolve_path(row["image_path"]))
        image_width, image_height_original = image.size
        batch_images.append(resize_line_preserve_aspect(image, image_height=image_height, max_width=max_width))
        enriched = dict(row)
        enriched["_image_width"] = image_width
        enriched["_image_height"] = image_height_original
        batch_rows.append(enriched)
        if len(batch_images) >= batch_size:
            output.extend(
                _predict_batch(
                    batch_images,
                    batch_rows,
                    dataset_name,
                    model,
                    processor,
                    device,
                    max_new_tokens,
                    num_beams,
                    torch_module,
                    override_paper_type,
                )
            )
            batch_images, batch_rows = [], []
    if batch_images:
        output.extend(
            _predict_batch(
                batch_images,
                batch_rows,
                dataset_name,
                model,
                processor,
                device,
                max_new_tokens,
                num_beams,
                torch_module,
                override_paper_type,
            )
        )
    return output


def _predict_batch(
    images: list[Any],
    rows: list[dict[str, Any]],
    dataset_name: str,
    model: Any,
    processor: Any,
    device: str,
    max_new_tokens: int,
    num_beams: int,
    torch_module: Any,
    override_paper_type: str | None,
) -> list[dict[str, Any]]:
    pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(device)
    with torch_module.inference_mode():
        ids = model.generate(pixel_values, max_new_tokens=max_new_tokens, num_beams=num_beams)
    predictions = processor.batch_decode(ids, skip_special_tokens=True)
    records: list[dict[str, Any]] = []
    for row, pred in zip(rows, predictions):
        gt = normalize_text(row.get("text", ""))
        hyp = normalize_text(pred)
        text_len = len(gt)
        width = int(row.get("_image_width") or row.get("width") or 0)
        paper_type = override_paper_type or str(row.get("paper_type") or "unknown")
        records.append(
            {
                "dataset": dataset_name,
                "image_path": row.get("image_path"),
                "ground_truth": gt,
                "prediction": hyp,
                "cer": cer(gt, hyp),
                "wer": wer(gt, hyp),
                "line_accuracy": line_accuracy(gt, hyp),
                "paper_type": paper_type,
                "writer_id": row.get("writer_id"),
                "source": row.get("source", dataset_name),
                "granularity": row.get("granularity", "unknown"),
                "text_length": text_len,
                "text_length_bucket": length_bucket(text_len),
                "image_width": width,
                "image_width_bucket": width_bucket(width),
            }
        )
    return records


def grouped_metrics(df: pd.DataFrame, group_col: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for value, group in df.groupby(group_col, dropna=False):
        result[str(value)] = {
            "count": int(len(group)),
            "cer": float(group["cer"].mean()),
            "wer": float(group["wer"].mean()),
            "line_accuracy": float(group["line_accuracy"].mean()),
        }
    return result


def length_bucket(length: int) -> str:
    if length <= 16:
        return "000_016"
    if length <= 32:
        return "017_032"
    if length <= 64:
        return "033_064"
    if length <= 128:
        return "065_128"
    return "129_plus"


def width_bucket(width: int) -> str:
    if width <= 256:
        return "000_256"
    if width <= 512:
        return "257_512"
    if width <= 1024:
        return "513_1024"
    if width <= 1536:
        return "1025_1536"
    return "1537_plus"


def render_summary(metrics_by_dataset: dict[str, Any], metrics_by_paper_type: dict[str, Any]) -> str:
    lines = ["# Final Benchmark Summary", "", "## Metrics By Dataset", ""]
    for name, metrics in metrics_by_dataset.items():
        lines.append(f"- {name}: count={metrics['count']}, CER={metrics['cer']:.5f}, WER={metrics['wer']:.5f}, line_acc={metrics['line_accuracy']:.5f}")
    lines.extend(["", "## Metrics By Paper Type", ""])
    for name, metrics in metrics_by_paper_type.items():
        lines.append(f"- {name}: count={metrics['count']}, CER={metrics['cer']:.5f}, WER={metrics['wer']:.5f}, line_acc={metrics['line_accuracy']:.5f}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run final benchmark for exported/fine-tuned TrOCR checkpoints.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", default=Path("training/reports/final_benchmark"), type=Path)
    args = parser.parse_args()
    run_benchmark(args.config, args.checkpoint, args.output_dir)


if __name__ == "__main__":
    main()

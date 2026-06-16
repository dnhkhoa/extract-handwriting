# 09 AI Model And Rule Logic

## AI / Model Components

| Component | Model/provider | Local/API | Input | Output | Status |
|---|---|---|---|---|---|
| TrOCR training | `microsoft/trocr-base-handwritten`, Hugging Face Transformers | Local GPU | cropped RGB line image + text label | fine-tuned checkpoint | Implemented, training in progress |
| TrOCR inference adapter | HF `VisionEncoderDecoderModel`/processor | Local | single line image | text, model name, confidence currently null | Adapter exists |
| VietOCR adapter | VietOCR/VGG-Transformer style, optional `DungHugging/vietocr-handwritten-finetune` reference | Local | single line image | text | Placeholder/adapter boundary |
| HTR-VT | Research transformer HTR | Local | line image | text | Placeholder only |
| Dummy recognizer | none | local | line image | empty string | Structure testing only |

## TrOCR Training Details

Source files:

- `training/src/htr_training/train_trocr.py`
- `training/src/htr_training/dataset.py`
- `training/src/htr_training/collator.py`
- `training/src/htr_training/augmentations.py`
- `training/configs/trocr_finetune.yaml`

Key settings:

- model: `microsoft/trocr-base-handwritten`
- image height: `64`
- max image width: `1024`
- max target length: `192`
- epochs: `30`
- batch size: `4`
- gradient accumulation: `2`
- fp16: `true`
- scheduler: `cosine`
- early stopping patience: `5`
- metric for best model: validation CER
- device confirmed in logs: `cuda:0`, RTX 3060 12GB

## Dataset Model Inputs

The public dataset prep generated:

- 60,247 valid samples.
- 0 failed samples.
- train/val/test: 48,198 / 6,025 / 6,024.
- source: `5CD-AI/Viet-Handwriting-OCR-v2`.
- inferred columns: `image` and `text`.

## Prompt Templates

No LLM or prompt templates are currently used. This is OCR/HTR model training and deterministic processing.

## Fallback Logic

Current:

- `DummyRecognizer` provides structural fallback for full-page pipeline testing.
- `VietOCRRecognizer` raises clear setup errors when dependencies/weights are missing.
- `TrOCRRecognizer` raises if optional dependencies are missing.
- Public dataset loader catches HF access errors and prints auth/terms instructions.
- Training env checks detect CUDA/PyTorch issues.

Desired:

- Full-page OCR should fallback from cleaned to raw crop when paper cleaning harms recognition.
- Inference should mark low-confidence or failed lines as `review_required`.
- Training should save checkpoint before first expensive evaluation.

## Confidence Logic

Current:

- `RecognitionResult.confidence` exists but is usually `None`.
- Dummy recognizer returns `None`.
- TrOCR adapter currently does not compute a confidence.

Needed:

- sequence log probability or average token probability from generation,
- calibration threshold,
- review-required rules based on confidence, empty outputs, suspicious text length, or failed preprocessing.

## Rule-Based Logic

Implemented:

- extension and file size validation,
- PDF page render errors,
- image resize with aspect ratio,
- page boundary attempt,
- skew angle estimation,
- paper type detection via horizontal/vertical rule masks,
- line detection via adaptive threshold + morphology + connected components,
- reading-order sorting,
- Unicode NFC normalization,
- repeated-space and punctuation spacing cleanup,
- CER/WER/line accuracy.

Limitations:

- no formal schema validation,
- no confidence/review rules,
- no learned line detector,
- no domain-specific Vietnamese lexicon validation.

## Performance Considerations

- Full training config creates 180,750 total training steps for 30 epochs with current batch/accumulation setup.
- Generation-based validation every 500 steps is expensive.
- CPU image decode/augmentation may bottleneck GPU utilization.
- RTX 3060 12GB can run current config, but long training time is expected.

Recommendations:

- For debug: train 1 epoch or use `--max-samples`.
- For first full run: save every 250 steps, evaluate every 1000+ steps.
- Track base-model vs fine-tuned CER on a fixed validation subset.

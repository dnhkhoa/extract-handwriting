# Checkpoints

TrOCR training writes checkpoints under `training/checkpoints/trocr`.

- `latest/` is reserved for the most recent exported or copied checkpoint.
- `best/` is reserved for the checkpoint selected by lowest validation CER.

Hugging Face `Seq2SeqTrainer` also writes numbered `checkpoint-*` directories during training.

# 08 Technical Decisions And Rationale

| Decision | Rationale | Trade-off | Alternative | Recommendation |
|---|---|---|---|---|
| Train on line-level crops, not full A4 pages | TrOCR maps one image to one sequence; line-level labels make the task learnable. | Requires segmentation/cropping before training. | End-to-end page OCR model. | Keep line-level recognition as core. |
| Use TrOCR as primary training model | HF ecosystem, encoder-decoder architecture, pretrained handwriting baseline, real fine-tuning path. | Large model, slower than CRNN, generation evaluation is expensive. | VietOCR/VGG-Transformer, CRNN-CTC, HTR-VT. | Continue TrOCR first; compare alternatives later. |
| Keep full-page preprocessing deterministic | OpenCV is inspectable, debuggable, and does not require page-level labels. | Less robust for complex layouts. | Learned document/line detector from start. | Keep baseline, add learned detector plugin after benchmarks. |
| Preserve raw and cleaned paper images | Line/grid removal can damage handwriting and diacritics. | More artifacts and possible recognizer branching. | Always use cleaned image. | Use adaptive raw-vs-cleaned selection later. |
| Save debug images at every stage | Critical for technical review and OCR failure diagnosis. | Disk usage grows. | Minimal logs only. | Keep debug mode configurable. |
| Conservative Vietnamese post-processing | Avoid over-correcting names/rare words/handwriting intent; preserve diacritics. | Some obvious OCR errors remain. | Aggressive dictionary/LLM correction. | Add optional correction with raw output preserved. |
| Use JSONL for training data | Simple, streamable, versionable, compatible with HF/custom datasets. | Less rigid than a database schema. | SQLite/Parquet only. | Keep JSONL as interchange; add schema validation. |
| Use public dataset prep as explicit command only | Avoid accidental large downloads and auth surprises. | User must run separate step. | Auto-download during training. | Keep explicit behavior. |
| Use HF token via env var/script arg | Avoid broken interactive login and avoid storing secrets in repo. | Token may remain in shell history if passed inline. | `hf auth login` only. | Prefer `$env:HF_TOKEN`; do not log token. |
| Select best checkpoint by validation CER | CER is most important for Vietnamese diacritics and character fidelity. | WER/line accuracy may tell different stories. | WER or loss. | Use CER primary, report all three. |
| Mixed precision by default | RTX 3060 12GB benefits from fp16 memory/speed. | Requires CUDA and compatible model ops. | fp32 only. | Keep fp16 default, allow disable. |
| Separate training from deployment | Training dependencies/GPU workflows differ from lightweight inference app. | More folders/configs. | Single monolithic app. | Keep separation. |
| Use Streamlit for demo | Fast local visualization of OCR stages. | Not a production review UI/API. | React/FastAPI. | Use Streamlit for presentation; roadmap production UI/API. |
| Add root `htr_training` shim | Allows `python -m htr_training.*` from repo root while code lives under `training/src`. | Slight packaging indirection. | Require `PYTHONPATH` always. | Keep for usability; document it. |

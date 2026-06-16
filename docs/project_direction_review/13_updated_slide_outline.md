# 13 Updated Slide Outline

## Slide 1. Project Overview / New Direction

Main message: The project is now a Vietnamese handwritten document OCR platform with a trainable line recognizer at its core.

- Full-page document OCR remains the final product.
- Line-level TrOCR fine-tuning is the new technical center.
- Dataset MLOps and evaluation are now first-class.

Suggested visual: desired architecture diagram.  
Supporting files/assets: `03_desired_architecture_mermaid.md`, `training/README_TRAINING.md`.  
Speaker note: Explain the shift from scaffold/demo to model-improvement pipeline.

## Slide 2. Problem Statement

Main message: Vietnamese handwritten OCR is hard because the system must solve both document layout and diacritic-sensitive recognition.

- Phone/scanner distortions.
- Blank/lined/grid paper.
- Handwriting variability.
- Vietnamese diacritics require character fidelity.

Suggested visual: synthetic input page and normalized output.  
Supporting assets: `assets/examples/synthetic_sample_page.png`, `assets/visuals/normalization_output.png`.  
Speaker note: Emphasize why generic OCR is insufficient.

## Slide 3. Input & Output Contract

Main message: The system has separate input contracts for full-page inference and line-level training.

- Full-page: image/PDF.
- Training: cropped line image + exact transcription.
- Output: TXT/JSON/JSONL plus debug artifacts.

Suggested visual: schema card.  
Supporting files: `04_final_output_schema.md`, `04_final_output_example.json`.  
Speaker note: Show how production outputs can be consumed downstream.

## Slide 4. Desired End-To-End Workflow

Main message: The workflow decomposes full-page OCR into deterministic page processing plus trainable line recognition.

- Validate and normalize pages.
- Detect and crop lines.
- Recognize with fine-tuned TrOCR.
- Reconstruct and export.

Suggested visual: workflow Mermaid diagram.  
Supporting file: `05_end_to_end_workflow_mermaid.md`.  
Speaker note: Distinguish deterministic and AI components.

## Slide 5. Current vs Desired Architecture

Main message: The current implementation has strong scaffolding but still lacks trained-model integration and production backend/review layers.

- Current: CLI, Streamlit, preprocessing, OpenCV line detector, training pipeline.
- Desired: API, trained recognizer, confidence, review UI, export schema.
- Gap: final checkpoint and integration.

Suggested visual: side-by-side architecture.  
Supporting files: `03_current_architecture_mermaid.md`, `03_desired_architecture_mermaid.md`.  
Speaker note: Be honest about what exists vs what is planned.

## Slide 6. Core Processing Logic

Main message: The full-page pipeline is auditable and saves debug artifacts at each stage.

- normalization,
- paper cleaning,
- line detection,
- crop saving.

Suggested visual: before/after and line boxes.  
Supporting assets: `normalization_input.png`, `paper_cleaned.png`, `line_detection_overlay.png`.  
Speaker note: Debug artifacts reduce OCR black-box risk.

## Slide 7. AI / Model / Rule Logic

Main message: TrOCR is the primary trainable recognizer; rules handle preprocessing, validation, and conservative text cleanup.

- Base model: `microsoft/trocr-base-handwritten`.
- Metrics: CER/WER/line accuracy.
- Rules: file validation, paper detection, text normalization.

Suggested visual: model card + rule stack.  
Supporting file: `09_ai_model_and_rule_logic.md`.  
Speaker note: Explain why CER is primary for Vietnamese diacritics.

## Slide 8. Dataset & Training Readiness

Main message: The primary public dataset is prepared and training has started on RTX 3060.

- 60,247 valid samples.
- 0 failed samples.
- Train/val/test: 48,198 / 6,025 / 6,024.
- GPU confirmed: RTX 3060 12GB.

Suggested visual: dataset stats cards.  
Supporting files: `training/data/public/metadata/viet_handwriting_ocr_v2_stats.json`, `train.log`.  
Speaker note: Show this is beyond a toy script.

## Slide 9. Structured Output / Final Result

Main message: The final deliverable should be a versioned OCR result with lines, boxes, text, confidence, review flags, and artifacts.

- page-level normalization metadata,
- line-level bbox/crop/text,
- document reconstruction,
- quality summary.

Suggested visual: JSON preview.  
Supporting files: `04_final_output_example.json`, `04_final_output_schema.md`.  
Speaker note: Output contract is what makes the system usable by downstream apps.

## Slide 10. Issues Encountered & Lessons Learned

Main message: Most blockers were environment/version/data-access issues, and each informed a more robust training pipeline.

- CUDA/Python version compatibility.
- HF gated dataset/auth.
- Transformers 5 API changes.
- DatasetDict handling.

Suggested visual: issue table.  
Supporting file: `07_issues_summary_for_slides.md`.  
Speaker note: Position issues as engineering hardening, not failure.

## Slide 11. Roadmap / Final Target

Main message: Next steps convert the current training progress into a deployable OCR product.

- complete stable TrOCR training,
- evaluate and export best checkpoint,
- integrate model into full-page pipeline,
- add review UI and confidence logic.

Suggested visual: roadmap swimlane.  
Supporting files: `06_current_implementation_status.md`, `PROJECT_DIRECTION_BRIEF.md`.  
Speaker note: Focus on production readiness.

## Slide 12. Feedback Request / Q&A

Main message: Ask reviewers to critique architecture, model strategy, dataset/evaluation plan, and production deployment path.

- Is TrOCR the right primary model?
- Should line detector become learned?
- What CER/WER target is acceptable?
- What review/export contract is required?

Suggested visual: four question cards.  
Supporting file: `14_presentation_narrative.md`.  
Speaker note: Invite specific technical feedback.

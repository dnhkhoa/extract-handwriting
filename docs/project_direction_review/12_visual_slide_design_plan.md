# 12 Visual Slide Design Plan

## Style Direction

Use a modern technical SaaS/product deck style:

- light background,
- blue/teal accent,
- minimal text,
- strong visual flow,
- rounded cards,
- clear module boundaries,
- concise evidence callouts,
- honest status labels.

## Visual Language

| Element | Style |
|---|---|
| Background | `#F8FAFC` or white |
| Primary text | dark slate `#0F172A` |
| Secondary text | gray slate `#475569` |
| Accent | teal `#0F766E` and blue `#2563EB` |
| Warning/issue | amber `#D97706` |
| Critical/blocker | red `#DC2626` |
| Success/done | green `#16A34A` |
| Cards | 8 px radius, thin gray border, subtle shadow |
| Diagrams | left-to-right flow, one accent color per major path |

## Recommended Slide Visuals

| Visual | Use |
|---|---|
| Full pipeline diagram | Project overview |
| Before/after normalization images | Show practical OCR challenges |
| Line detection overlay | Demonstrate decomposition into line recognition |
| Dataset stats cards | Show MLOps seriousness |
| Current vs desired architecture | Show changed direction |
| Error timeline | Show technical problem-solving |
| Final JSON schema preview | Show production output contract |
| Roadmap swimlane | Show next steps |

## Deck Tone

Professional and transparent:

- "The project shifted from a scaffolded full-page OCR demo to a trainable Vietnamese HTR system."
- "Line-level recognition is the core trainable component."
- "The full-page pipeline remains the deployment target."
- "Current status: dataset ready, GPU training started, compatibility issues fixed, final checkpoint pending."

## Slide Composition Rules

- One main message per slide.
- Maximum 3-5 bullets.
- Prefer visuals over text.
- Use status labels: `Implemented`, `In progress`, `Blocked`, `Next`.
- Avoid showing raw tokens, private paths beyond project-local paths, or public handwriting crops unless approved.

## Suggested Asset Mapping

| Slide | Asset |
|---|---|
| Overview | `03_desired_architecture_mermaid.md` |
| Problem | `assets/visuals/normalization_input.png` |
| Workflow | `05_end_to_end_workflow_mermaid.md` |
| Preprocessing | `normalization_input.png`, `normalization_output.png`, `paper_cleaned.png` |
| Segmentation | `line_detection_overlay.png`, `line_crop_example.png` |
| Dataset | `viet_handwriting_ocr_v2_stats.json` values |
| Issues | `07_issues_summary_for_slides.md` |
| Output contract | `04_final_output_example.json` |

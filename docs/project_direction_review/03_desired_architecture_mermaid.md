```mermaid
flowchart TD
    U["User / Reviewer"] --> UI["Web UI or API Client"]
    UI --> API["Backend OCR API / Job Manager"]
    API --> IN["Secure Input Validation"]
    IN --> NORM["Document Normalization"]
    NORM --> PAPER["Paper-Type Aware Preprocessing"]
    PAPER --> DET["Line Detector: OpenCV now, learned detector later"]
    DET --> CROP["Line Crop Manager + Quality Checks"]
    CROP --> OCR["Fine-tuned Vietnamese TrOCR Line Recognizer"]
    OCR --> POST["Conservative Vietnamese Post-processing"]
    POST --> RULES["Rule Validation + Confidence Aggregation"]
    RULES --> REVIEW{"Review Required?"}
    REVIEW -->|Yes| HITL["Human Correction UI"]
    REVIEW -->|No| SCHEMA["Versioned Result Schema"]
    HITL --> SCHEMA
    SCHEMA --> EXPORT["TXT / JSON / CSV / Reports"]
    SCHEMA --> STORE["Run Storage + Debug Artifacts"]
    HITL --> ACTIVE["Corrected Lines / Active Learning Queue"]
    ACTIVE --> DATA["Training Dataset JSONL"]
    DATA --> TRAIN["TrOCR Training Pipeline"]
    TRAIN --> EVAL["Evaluation + Error Analysis"]
    EVAL --> MODEL["Exported Model Package"]
    MODEL --> OCR
```

```mermaid
flowchart LR
    A["Input: Image/PDF or line dataset"] --> B["Validation"]
    B --> C{"Workflow Type"}
    C -->|Full-page OCR| D["Preprocess page: resize, perspective, deskew, illumination"]
    D --> E["Paper cleaning: blank/lined/grid"]
    E --> F["Line detection and crop saving"]
    F --> G["Line OCR recognizer"]
    G --> H["Vietnamese post-processing"]
    H --> I["Document reconstruction"]
    I --> J["Structured JSON/TXT + debug artifacts"]

    C -->|Training| K["HF/custom dataset loading"]
    K --> L["Infer image/text columns + validate"]
    L --> M["Save line images + normalized JSONL"]
    M --> N["Train/val/test split"]
    N --> O["TrOCR fine-tuning"]
    O --> P["CER/WER/line accuracy evaluation"]
    P --> Q["Error analysis reports"]
    O --> R["Best checkpoint"]
    R --> S["Export model"]
    S --> G
```

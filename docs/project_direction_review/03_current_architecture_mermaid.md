```mermaid
flowchart TD
    A["Image/PDF Input"] --> B["src.io: validation + PDF/image loading"]
    B --> C["src.preprocess: resize, perspective, illumination, deskew"]
    C --> D["src.preprocess.paper_cleaner: blank/lined/grid handling"]
    D --> E["src.segmentation: OpenCV line detection + sorting"]
    E --> F["Line crops saved to outputs"]
    F --> G{"Recognizer"}
    G --> G1["Dummy recognizer (default structure test)"]
    G --> G2["TrOCR adapter (optional HF model)"]
    G --> G3["VietOCR adapter (requires local config/weights)"]
    G --> G4["HTR-VT placeholder"]
    G1 --> H["Vietnamese postprocess"]
    G2 --> H
    G3 --> H
    G4 --> H
    H --> I["Document reconstruction"]
    I --> J["TXT / JSON / predictions.jsonl"]
    I --> K["Debug artifacts"]

    T0["training/data public/custom JSONL"] --> T1["Dataset validation/splitting"]
    T1 --> T2["TrOCR fine-tuning"]
    T2 --> T3["CER/WER/line accuracy"]
    T2 --> T4["checkpoints/trocr"]
    T4 --> T5["export_model.py"]
```

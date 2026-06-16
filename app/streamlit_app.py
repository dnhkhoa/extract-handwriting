from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import load_yaml_config, process_document  # noqa: E402


st.set_page_config(page_title="Vietnamese Handwritten OCR", layout="wide")
st.title("Vietnamese Handwritten Document OCR")

with st.sidebar:
    paper_type = st.selectbox("Paper type", ["auto", "blank", "lined", "grid"], index=0)
    recognizer = st.selectbox("Recognizer", ["dummy", "vietocr", "trocr", "htr_vt"], index=0)
    run_button = st.button("Run OCR", type="primary")

uploaded = st.file_uploader("Upload image or PDF", type=["jpg", "jpeg", "png", "webp", "pdf"])

if uploaded is None:
    st.info("Upload a full-page handwritten document image or PDF.")
    st.stop()

suffix = Path(uploaded.name).suffix.lower()
with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
    tmp.write(uploaded.getbuffer())
    input_path = Path(tmp.name)

if suffix != ".pdf":
    st.image(str(input_path), caption="Original input", use_container_width=True)
else:
    st.caption(f"Uploaded PDF: {uploaded.name}")

if run_button:
    config = load_yaml_config(ROOT / "configs" / "default.yaml")
    config.setdefault("recognition", {})["recognizer"] = recognizer
    output_dir = ROOT / "outputs" / "streamlit_runs" / input_path.stem

    try:
        with st.spinner("Processing document..."):
            result = process_document(
                input_path=input_path,
                output_dir=output_dir,
                paper_type=paper_type,
                config=config,
            )
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    for page in result.pages:
        st.subheader(page.page_id)
        cols = st.columns(2)
        with cols[0]:
            st.image(str(page.normalized_image_path), caption="Normalized page", use_container_width=True)
        with cols[1]:
            st.image(str(page.line_boxes_image_path), caption="Detected line boxes", use_container_width=True)

        with st.expander("Line crops and predictions", expanded=True):
            for line in page.lines:
                crop_path = line.get("crop_path")
                cols = st.columns([1, 2])
                with cols[0]:
                    if crop_path:
                        st.image(crop_path, use_container_width=True)
                with cols[1]:
                    st.write(
                        {
                            "line_id": line["line_id"],
                            "text": line["text"],
                            "confidence": line["confidence"],
                            "model_name": line["model_name"],
                        }
                    )

        st.text_area("Reconstructed text", page.text, height=220)

    json_data = result.json_path.read_text(encoding="utf-8")
    txt_data = result.text_path.read_text(encoding="utf-8")
    cols = st.columns(2)
    with cols[0]:
        st.download_button("Export JSON", data=json_data, file_name="ocr_result.json")
    with cols[1]:
        st.download_button("Export TXT", data=txt_data, file_name="ocr_result.txt")

    st.caption(f"Outputs written to: {result.output_dir}")

# PDF/Image Smart Assistant (English ↔ Telugu)

This repository contains a Streamlit application that:

- Extracts text from uploaded PDF and image files (hybrid text extraction using PyMuPDF + EasyOCR).
- Answers questions about the uploaded document using a multilingual QA model (XLM-RoBERTa based).
- Translates between English and Telugu using NLLB-based translation models.

The app is implemented in `app.py` and expects the model files and tokenizer either downloaded from the Hugging Face Hub or available locally.

## What’s in this repo

- `app.py` — Main Streamlit application.
- `requirements.txt` — Python dependencies for the app.
- `distilbert_local/` — (optional) local model artifacts (if you have offline models).
- `telugu_go_dataset.json`, `telugu_qa_model_training.ipynb`, `check_gpu.py` — auxiliary files used during development/training.

## Quick start (recommended)

1. Create and activate a Python virtual environment (Windows PowerShell):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

2. Upgrade pip and install dependencies:

```powershell
python -m pip install --upgrade pip; pip install -r requirements.txt
```

3. Run the Streamlit app:

```powershell
streamlit run app.py
```

Then open the URL shown by Streamlit in your browser (usually http://localhost:8501).

## Notes on models

- The app uses EasyOCR to read Telugu (`te`) and English (`en`) from images and PDFs.
- Question answering uses the `deepset/xlm-roberta-base-squad2` model via the Hugging Face `pipeline`.
- English→Telugu translation expects a fine-tuned NLLB model from the repo `VijayChandra/english-to-telugu-translator-nllb` in the subfolder `nllb_en_te_finetuned`.
- Telugu→English translation uses `facebook/nllb-200-distilled-600M`.

If you plan to run the app offline, make sure the models are available locally or adjust the code to point to local paths. Large models require significant disk space and RAM/VRAM.

## Hardware recommendations

- A machine with a modern CPU and at least 16GB RAM is recommended for CPU-only runs.
- For faster translation and model inference, a CUDA-capable GPU with recent NVIDIA drivers and compatible PyTorch build is strongly recommended.

## Troubleshooting

- If model downloads fail with `requests`/`huggingface_hub` errors, check your internet connection and Hugging Face access tokens (if the model is private).
- If you see memory or CUDA out-of-memory errors, reduce batch sizes or run on CPU by ensuring PyTorch is installed without CUDA support, or use a smaller model.
- EasyOCR may require additional system libraries on Windows. If you see errors installing `easyocr`, try installing the prebuilt wheels for `torch`/`torchvision` and `opencv-python` first.

## Security & Privacy

- Uploaded files are processed locally by the app; nothing is uploaded externally unless you modify the code to do so.

## Development notes

- The main logic for extraction and translation is in `app.py`. If you change model names or local paths, update the model-loading section in `load_models()` accordingly.
- Use `check_gpu.py` to verify CUDA/GPU availability before attempting GPU inference.

## License

Add a license file if you want to clarify reuse terms (e.g., MIT, Apache-2.0).

## Acknowledgements

- Built with Streamlit, EasyOCR, Hugging Face Transformers, and PyMuPDF.

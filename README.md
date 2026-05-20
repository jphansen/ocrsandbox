# PDF OCR Scanner

A Python tool that converts PDF pages to images and uses local Ollama vision models (qwen3.5, deepseek-ocr) to extract text, score OCR accuracy, and generate executive summaries.

## Features

- Converts PDF pages to high-resolution images (300 DPI)
- Automatic background removal and preprocessing (handles blue/colored backgrounds)
- Adaptive thresholding and binarization for clean OCR input
- OCR via local Ollama vision models
- Generates structured JSON output with:
  - Per-page extracted text
  - Full combined text
  - Confidence/accuracy score (0-100)
  - Executive summary of document content
- Saves individual JSON files per PDF + a combined results file

## Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) for dependency management
- [Ollama](https://ollama.com/) running locally with at least one vision model:
  - `qwen3.5` (default, recommended)
  - `deepseek-ocr`

## Setup

```bash
# Install dependencies
uv sync

# Ensure Ollama is running and has a vision model
ollama pull qwen3.5
```

## Usage

Place PDF files in the project directory and run:

```bash
uv run main.py
```

Output JSON files are saved to `ocr_output/`:
- `<filename>_ocr.json` — individual result per PDF
- `all_ocr_results.json` — combined results for all processed PDFs

## Configuration

Edit constants at the top of `main.py`:

| Setting | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `qwen3.5` | Ollama model for OCR |
| `DPI` | `300` | Image resolution for PDF rendering |
| `OUTPUT_DIR` | `ocr_output` | Output directory for JSON files |

## JSON Output Structure

```json
{
  "filename": "example.pdf",
  "file_path": "/absolute/path/example.pdf",
  "total_pages": 1,
  "processing_date": "2026-05-20T17:00:00",
  "ocr_model": "qwen3.5",
  "confidence_score": 85,
  "executive_summary": "A brief description of the document...",
  "pages": [
    {
      "page_number": 1,
      "text": "Extracted text from page 1..."
    }
  ],
  "full_text": "Complete text from all pages..."
}
```

## How It Works

1. **PDF → Image** — Each page is rendered to a PNG at configurable DPI
2. **Raw OCR** — The raw image is sent to the Ollama vision model first
3. **Fallback Preprocessing** — If raw OCR produces empty or very short text (<20 chars), the image is preprocessed and OCR is retried:
   - Colored background detection (e.g., blue thermal receipts)
   - Grayscale conversion with adaptive thresholding and binarization
   - Produces clean black-on-white output for difficult documents
4. **Summary** — The best result is used to generate a confidence score and executive summary

This two-pass approach ensures normal documents are processed quickly without degradation, while difficult documents with colored backgrounds still get full text extraction.

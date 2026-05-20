#!/usr/bin/env python3
"""
PDF OCR Scanner using Ollama Vision Models

Converts PDF pages to images and uses Ollama's vision-capable models
(deepseek-ocr or qwen3.5) to extract text, score accuracy, and generate
executive summaries.
"""

import json
import os
import sys
import base64
from datetime import datetime

import fitz
import ollama
from PIL import Image, ImageFilter, ImageEnhance
import numpy as np
import io


# Configuration
OLLAMA_MODEL = "qwen3.5"
DPI = 300
OUTPUT_DIR = "ocr_output"


def preprocess_image_for_ocr(image_bytes: bytes) -> bytes:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    arr = np.array(img, dtype=np.float32)
    r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    blue_dom = (b > r * 1.3) & (b > g * 1.3)
    is_blue_bg = blue_dom.mean() > 0.15
    gray = Image.open(io.BytesIO(image_bytes)).convert("L")
    gray_arr = np.array(gray)
    hist, _ = np.histogram(gray_arr.flatten(), bins=256, range=(0, 256))
    total = gray_arr.size
    cumulative = np.cumsum(hist)
    median = np.searchsorted(cumulative, total * 0.5)
    needs_invert = is_blue_bg and median > 128
    if needs_invert:
        gray = gray.point(lambda x: 255 - x)
        gray_arr = np.array(gray)
    block_size = max(11, (gray.width // 50) | 1)
    if block_size > 51:
        block_size = 51
    blurred = gray.filter(ImageFilter.GaussianBlur(radius=block_size / 3))
    blurred_arr = np.array(blurred).astype(np.float32)
    threshold = blurred_arr - 15
    binary = (np.array(gray_arr, dtype=np.float32) < threshold).astype(np.uint8) * 255
    result = Image.fromarray(binary, mode="L")
    result = result.resize(
        (result.width * 2, result.height * 2), Image.Resampling.LANCZOS
    )
    out = io.BytesIO()
    result.save(out, format="PNG", optimize=True)
    return out.getvalue()


def pdf_to_images(pdf_path: str, dpi: int = DPI) -> list:
    doc = fitz.open(pdf_path)
    images = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        zoom = dpi / 72
        matrix = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix)
        raw_bytes = pix.tobytes("png")
        images.append({
            "page": page_num + 1,
            "image_bytes": raw_bytes,
        })
    doc.close()
    return images


def clean_ocr_output(text: str) -> str:
    repetitive_patterns = [
        "Do not add or remove",
        "Do not modify",
        "Do not change",
        "Return ONLY",
    ]
    lines = text.split("\n")
    cleaned = []
    skip_mode = False
    for line in lines:
        stripped = line.strip()
        if any(p in stripped for p in repetitive_patterns):
            skip_mode = True
            continue
        if skip_mode and (len(stripped) < 30 or any(p in stripped for p in repetitive_patterns)):
            continue
        skip_mode = False
        cleaned.append(line)
    return "\n".join(cleaned) if cleaned else text


def ocr_image(image_bytes: bytes, model: str = OLLAMA_MODEL) -> dict:
    img_base64 = base64.b64encode(image_bytes).decode("utf-8")

    prompt = "Extract all text from this image. Return only the text content."

    response = ollama.chat(
        model=model,
        messages=[{
            "role": "user",
            "content": prompt,
            "images": [img_base64],
        }],
        options={
            "temperature": 0.1,
            "num_predict": 4096,
        },
    )

    raw_text = response["message"]["content"]
    cleaned_text = clean_ocr_output(raw_text)

    return {
        "text": cleaned_text,
        "model": model,
    }


def generate_summary(all_text: str, model: str = "qwen3.5") -> dict:
    prompt = (
        "Based on the following OCR-extracted text from a document, provide:\n"
        "1. A confidence_score (0-100) estimating the OCR accuracy based on "
        "text coherence, completeness, and likelihood of errors.\n"
        "2. An executive_summary: A concise 2-3 sentence description of what "
        "this document is about, its purpose, and key information it contains.\n\n"
        "Return ONLY a valid JSON object with these exact keys:\n"
        '{"confidence_score": <number 0-100>, "executive_summary": "<string>"}\n\n'
        f"OCR TEXT:\n{all_text[:8000]}"
    )

    response = ollama.chat(
        model=model,
        messages=[{
            "role": "user",
            "content": prompt,
        }],
        options={"temperature": 0.1},
        format="json",
    )

    try:
        return json.loads(response["message"]["content"])
    except json.JSONDecodeError:
        return {
            "confidence_score": 50,
            "executive_summary": response["message"]["content"][:500],
        }


def process_pdf(pdf_path: str) -> dict:
    filename = os.path.basename(pdf_path)
    print(f"Processing: {filename}")

    print(f"  Converting {filename} to images...")
    images = pdf_to_images(pdf_path)
    print(f"  Found {len(images)} page(s)")

    pages = []
    full_text = []
    for img_data in images:
        page_num = img_data["page"]
        print(f"  OCR on page {page_num}/{len(images)}...")
        try:
            result = ocr_image(img_data["image_bytes"])
            if len(result["text"].strip()) < 20:
                print(f"    Low text ({len(result['text'])} chars), trying with preprocessing...")
                processed_bytes = preprocess_image_for_ocr(img_data["image_bytes"])
                fallback = ocr_image(processed_bytes)
                if len(fallback["text"].strip()) > len(result["text"].strip()):
                    result = fallback
                    print(f"    Preprocessed result: {len(result['text'])} chars")
                else:
                    print(f"    Preprocessing did not help, keeping raw result")
            pages.append({
                "page_number": page_num,
                "text": result["text"],
                "model_used": result["model"],
            })
            full_text.append(result["text"])
        except Exception as e:
            print(f"  ERROR on page {page_num}: {e}")
            pages.append({
                "page_number": page_num,
                "text": f"[OCR FAILED: {e}]",
                "model_used": OLLAMA_MODEL,
                "error": str(e),
            })

    all_text = "\n\n--- PAGE BREAK ---\n\n".join(full_text)
    print("  Generating executive summary and confidence score...")
    try:
        summary_data = generate_summary(all_text)
    except Exception as e:
        print(f"  Summary generation failed: {e}")
        summary_data = {
            "confidence_score": 0,
            "executive_summary": f"Summary generation failed: {e}",
        }

    result = {
        "filename": filename,
        "file_path": os.path.abspath(pdf_path),
        "total_pages": len(images),
        "processing_date": datetime.now().isoformat(),
        "ocr_model": OLLAMA_MODEL,
        "confidence_score": summary_data.get("confidence_score", 0),
        "executive_summary": summary_data.get("executive_summary", ""),
        "pages": pages,
        "full_text": all_text,
    }

    return result


def main():
    pdf_files = [f for f in os.listdir(".") if f.lower().endswith(".pdf")]

    if not pdf_files:
        print("No PDF files found in current directory.")
        sys.exit(1)

    print(f"Found {len(pdf_files)} PDF file(s)")
    print(f"Using Ollama model: {OLLAMA_MODEL}")
    print("-" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results = []
    for pdf_file in sorted(pdf_files):
        try:
            result = process_pdf(pdf_file)
            results.append(result)

            json_name = os.path.splitext(pdf_file)[0] + "_ocr.json"
            json_path = os.path.join(OUTPUT_DIR, json_name)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"  Saved: {json_path}")
            print(f"  Confidence: {result['confidence_score']}%")
            print(f"  Summary: {result['executive_summary'][:100]}...")
            print("-" * 60)

        except Exception as e:
            print(f"ERROR processing {pdf_file}: {e}")
            results.append({
                "filename": pdf_file,
                "error": str(e),
                "confidence_score": 0,
                "executive_summary": f"Processing failed: {e}",
                "pages": [],
                "full_text": "",
            })

    combined_path = os.path.join(OUTPUT_DIR, "all_ocr_results.json")
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nCombined results saved to: {combined_path}")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for r in results:
        status = "OK" if "error" not in r else "FAILED"
        score = r.get("confidence_score", "N/A")
        print(f"  [{status}] {r['filename']} (confidence: {score}%)")


if __name__ == "__main__":
    main()

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import os
import io
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
from langchain_core.documents import Document

# ─────────────────────────────────────────
# TESSERACT AUTO-DETECT (Windows)
# ─────────────────────────────────────────
TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    r"C:\Users\{}\AppData\Local\Programs\Tesseract-OCR\tesseract.exe".format(
        os.environ.get("USERNAME", "")
    ),
]

TESSERACT_FOUND = False
for _path in TESSERACT_PATHS:
    if os.path.exists(_path):
        pytesseract.pytesseract.tesseract_cmd = _path
        TESSERACT_FOUND = True
        break

if not TESSERACT_FOUND:
    print("⚠️ Tesseract-OCR not found. OCR features will be disabled.")
    print("   Install: winget install -e --id UB-Mannheim.TesseractOCR")


# ─────────────────────────────────────────
# INTERNAL HELPER
# ─────────────────────────────────────────
def _page_to_image(page) -> Image.Image:
    """Convert PyMuPDF page to PIL Image at 2x resolution."""
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
    return Image.open(io.BytesIO(pix.tobytes("png")))


# ─────────────────────────────────────────
# 1. extract_text_with_ocr
# ─────────────────────────────────────────
def extract_text_with_ocr(file_path: str) -> str:
    """
    Render each PDF page to image via PyMuPDF,
    run Tesseract OCR, return full text string.
    No Poppler dependency.
    """
    if not TESSERACT_FOUND:
        return "⚠️ Tesseract not installed — OCR skipped."

    full_text = ""
    try:
        doc = fitz.open(file_path)
        for i in range(len(doc)):
            page = doc.load_page(i)
            img  = _page_to_image(page)
            text = pytesseract.image_to_string(img)
            full_text += f"\n--- Page {i+1} ---\n{text}"
        doc.close()
    except Exception as e:
        full_text = f"OCR Error: {e}"

    return full_text


# ─────────────────────────────────────────
# 2. pdf_with_ocr
# ─────────────────────────────────────────
def pdf_with_ocr(file_path: str) -> list:
    """
    OCR a PDF and return list of LangChain Documents
    (one per page). No Poppler.
    """
    if not TESSERACT_FOUND:
        print("⚠️ Tesseract not found — returning empty docs.")
        return []

    docs = []
    try:
        doc = fitz.open(file_path)
        for i in range(len(doc)):
            page = doc.load_page(i)
            img  = _page_to_image(page)
            text = pytesseract.image_to_string(img)
            if text.strip():
                docs.append(Document(
                    page_content=text,
                    metadata={"source": file_path, "page": i + 1}
                ))
        doc.close()
        print(f"✅ OCR: {len(docs)} pages from {file_path}")
    except Exception as e:
        print(f"⚠️ pdf_with_ocr error: {e}")

    return docs


# ─────────────────────────────────────────
# 3. image_to_documents
# ─────────────────────────────────────────
def image_to_documents(
    images: list,
    source_name: str = "image"
) -> list:
    """
    Accept list of PIL Images or file path strings.
    Run OCR on each and return LangChain Documents.
    """
    if not TESSERACT_FOUND:
        print("⚠️ Tesseract not found — returning empty docs.")
        return []

    docs = []
    for i, img_input in enumerate(images):
        try:
            img = (
                Image.open(img_input)
                if isinstance(img_input, str)
                else img_input
            )
            text = pytesseract.image_to_string(img)
            if text.strip():
                docs.append(Document(
                    page_content=text,
                    metadata={"source": source_name, "image_index": i + 1}
                ))
        except Exception as e:
            print(f"⚠️ image_to_documents error on image {i+1}: {e}")

    print(f"✅ image_to_documents: {len(docs)} docs from {len(images)} images")
    return docs
"""
utils/ocr.py
============
Extracts text from image files (JPG / PNG) using pytesseract + Pillow.

Requirements:
  pip install pytesseract pillow
  Tesseract-OCR must be installed on the system and be on PATH.
  Windows users: download from https://github.com/UB-Mannheim/tesseract/wiki
"""

import os
import logging
from PIL import Image, ImageEnhance, ImageFilter
import pytesseract  # type: ignore

logger = logging.getLogger(__name__)

# Uncomment and set this path if Tesseract is not on your system PATH (Windows):
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def extract_text_from_image(file_path: str) -> str:
    """
    Run OCR on an image file and return the recognised text.

    Parameters
    ----------
    file_path : str
        Absolute path to the image file (JPG / PNG / BMP / TIFF …).

    Returns
    -------
    str
        OCR-recognised text.

    Raises
    ------
    ValueError
        If the file does not exist, cannot be opened, or OCR returns nothing.
    """
    if not os.path.exists(file_path):
        raise ValueError(f"Image file not found: {file_path}")

    try:
        img = Image.open(file_path)
    except Exception as exc:
        raise ValueError(f"Cannot open image: {exc}") from exc

    # Pre-process image to improve OCR accuracy
    img = _preprocess_image(img)

    try:
        # Use LSTM OCR engine (OEM 3) with auto page segmentation (PSM 3)
        custom_config = r"--oem 3 --psm 3"
        text = pytesseract.image_to_string(img, config=custom_config)
    except pytesseract.TesseractNotFoundError:
        raise ValueError(
            "Tesseract OCR engine not found. "
            "Please install Tesseract and add it to your system PATH."
        )
    except Exception as exc:
        raise ValueError(f"OCR failed: {exc}") from exc

    text = text.strip()
    if not text:
        raise ValueError(
            "OCR could not extract any text from this image. "
            "Try a higher-resolution or less blurry image."
        )

    logger.info("OCR extracted %d characters from %s", len(text), file_path)
    return text


# ──────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────

def _preprocess_image(img: Image.Image) -> Image.Image:
    """
    Convert to greyscale, sharpen, and enhance contrast to improve OCR accuracy.
    """
    # Convert to RGB first (handles RGBA / palette / CMYK)
    img = img.convert("RGB")
    # Greyscale
    img = img.convert("L")
    # Sharpen
    img = img.filter(ImageFilter.SHARPEN)
    # Boost contrast
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(2.0)
    return img

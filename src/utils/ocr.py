import os
import logging
from PIL import Image, ImageEnhance, ImageFilter
import pytesseract

logger = logging.getLogger(__name__)


def extract_text_from_image(file_path: str) -> str:
    if not os.path.exists(file_path):
        raise ValueError(f"Image file not found: {file_path}")

    try:
        img = Image.open(file_path)
    except Exception as exc:
        raise ValueError(f"Cannot open image: {exc}") from exc

    img = _preprocess_image(img)

    try:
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


def _preprocess_image(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    img = img.convert("L")
    img = img.filter(ImageFilter.SHARPEN)
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(2.0)
    return img

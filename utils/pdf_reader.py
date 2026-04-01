"""
utils/pdf_reader.py
===================
Extracts plain text from PDF files.
Primary backend : pdfplumber  (better layout handling)
Fallback backend: PyPDF2      (widely available)
"""

import os
import logging

logger = logging.getLogger(__name__)


def extract_text_from_pdf(file_path: str) -> str:
    """
    Try pdfplumber first; fall back to PyPDF2 if unavailable or fails.

    Parameters
    ----------
    file_path : str
        Absolute path to the PDF file on disk.

    Returns
    -------
    str
        Extracted text, or empty string on failure.

    Raises
    ------
    ValueError
        If the file does not exist or has zero extractable text.
    """
    if not os.path.exists(file_path):
        raise ValueError(f"PDF not found: {file_path}")

    text = _try_pdfplumber(file_path)
    if text:
        return text

    text = _try_pypdf2(file_path)
    if text:
        return text

    raise ValueError(
        "Could not extract any text from the PDF. "
        "The file may be scanned/image-based — try uploading as an image instead."
    )


# ──────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────

def _try_pdfplumber(file_path: str) -> str:
    try:
        import pdfplumber  # type: ignore
        pages_text = []
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    pages_text.append(page_text)
        result = "\n".join(pages_text).strip()
        if result:
            logger.info("PDF extracted with pdfplumber (%d pages)", len(pages_text))
        return result
    except ImportError:
        logger.warning("pdfplumber not installed; trying PyPDF2 …")
        return ""
    except Exception as exc:
        logger.warning("pdfplumber failed: %s", exc)
        return ""


def _try_pypdf2(file_path: str) -> str:
    try:
        import PyPDF2  # type: ignore
        pages_text = []
        with open(file_path, "rb") as fh:
            reader = PyPDF2.PdfReader(fh)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    pages_text.append(page_text)
        result = "\n".join(pages_text).strip()
        if result:
            logger.info("PDF extracted with PyPDF2 (%d pages)", len(pages_text))
        return result
    except ImportError:
        logger.warning("PyPDF2 not installed.")
        return ""
    except Exception as exc:
        logger.warning("PyPDF2 failed: %s", exc)
        return ""

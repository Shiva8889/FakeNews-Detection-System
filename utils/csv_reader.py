"""
utils/csv_reader.py
===================
Reads a CSV file and extracts news text from it.

Supports:
  - Single-row and multi-row CSVs
  - Auto-detects text columns (title, text, content, article, combined, news)
  - Returns a list of dicts: [{"index": 1, "text": "…", "label": 0|1|None}, …]
"""

import os
import io
import logging
import pandas as pd

logger = logging.getLogger(__name__)

# Columns we try to read text from (priority order)
TEXT_COLUMNS   = ["title", "text", "content", "article", "combined", "news", "body", "headline"]
# Columns we try to read ground-truth labels from
LABEL_COLUMNS  = ["label", "class", "target", "fake", "real", "category"]

MAX_ROWS = 500   # safety limit — avoid huge uploads


def extract_rows_from_csv(file_path: str) -> list[dict]:
    """
    Parse a CSV file and return a list of row dicts.

    Each dict contains:
        index   : int  — 1-based row number
        text    : str  — concatenated text of detected text columns
        label   : int | None — ground truth if a label column exists (0/1), else None

    Raises
    ------
    ValueError  — file not found, no text column detected, or parse error.
    """
    if not os.path.exists(file_path):
        raise ValueError(f"CSV file not found: {file_path}")

    try:
        df = pd.read_csv(file_path, encoding="utf-8", nrows=MAX_ROWS)
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(file_path, encoding="latin-1", nrows=MAX_ROWS)
        except Exception as exc:
            raise ValueError(f"Could not read CSV: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Could not parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("The CSV file is empty.")

    # ── Detect text columns ───────────────────────
    cols_lower = {c.lower(): c for c in df.columns}
    found_text_cols = [cols_lower[t] for t in TEXT_COLUMNS if t in cols_lower]

    if not found_text_cols:
        # Fall back: use ALL string-like columns except label columns
        found_text_cols = [
            c for c in df.columns
            if df[c].dtype == object and c.lower() not in LABEL_COLUMNS
        ]

    if not found_text_cols:
        raise ValueError(
            "No usable text column found in the CSV. "
            f"Detected columns: {list(df.columns)}. "
            "Expected one of: title, text, content, article, combined, news."
        )

    logger.info("CSV text columns: %s", found_text_cols)

    # ── Detect label column ───────────────────────
    found_label_col = None
    for lc in LABEL_COLUMNS:
        if lc in cols_lower:
            found_label_col = cols_lower[lc]
            break

    # ── Build rows ────────────────────────────────
    rows = []
    for i, row in df.iterrows():
        text_parts = [str(row[c]) for c in found_text_cols if pd.notna(row[c])]
        combined   = " ".join(text_parts).strip()
        if not combined or combined.lower() == "nan":
            continue  # skip blank rows

        label = None
        if found_label_col:
            raw_label = row.get(found_label_col)
            if pd.notna(raw_label):
                try:
                    label = int(raw_label)
                except (ValueError, TypeError):
                    # could be "fake"/"real" strings
                    label = 1 if str(raw_label).strip().lower() in ("1", "real", "true") else 0

        rows.append({
            "index": len(rows) + 1,
            "text":  combined,
            "label": label,
        })

    if not rows:
        raise ValueError("CSV had no non-empty rows after parsing.")

    logger.info("CSV loaded: %d rows  (label column: %s)", len(rows), found_label_col)
    return rows

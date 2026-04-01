"""
utils/preprocess.py
===================
Shared text-cleaning utility used by both training (train_model.py)
and prediction (app.py).  Keeping one source of truth prevents any
train/serve mismatch.
"""

import re
import string


def clean_text(text: str) -> str:
    """
    Normalise raw text for TF-IDF vectorisation.
    Steps:
      1. Lowercase
      2. Strip URLs
      3. Strip HTML tags
      4. Remove punctuation
      5. Remove digits
      6. Collapse whitespace
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)   # URLs
    text = re.sub(r"<.*?>", " ", text)                    # HTML tags
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

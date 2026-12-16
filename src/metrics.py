"""Loading, cleaning and stratified splitting."""
import re

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import Config


def clean_text(text) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _read_csv(path: str) -> pd.DataFrame:
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path}")


def load_dataset(cfg: Config) -> pd.DataFrame:
    df = _read_csv(cfg.data_path)[[cfg.text_col, cfg.label_col]].dropna()
    df["text"] = df[cfg.text_col].map(clean_text)
    df["y"] = (df[cfg.label_col].astype(str).str.strip() == cfg.positive_label).astype(int)
    return df.reset_index(drop=True)


def make_splits(df: pd.DataFrame, cfg: Config):
    """Stratified train/validation/test split. Identical for every model."""
    holdout = round(cfg.val_size + cfg.test_size, 6)
    train, tmp = train_test_split(
        df, test_size=holdout, stratify=df["y"], random_state=cfg.seed)
    val, test = train_test_split(
        tmp, test_size=cfg.test_size / holdout, stratify=tmp["y"], random_state=cfg.seed)
    return (train.reset_index(drop=True),
            val.reset_index(drop=True),
            test.reset_index(drop=True))

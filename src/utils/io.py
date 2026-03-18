"""I/O helpers for reading/writing JSON and CSV files."""
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import ensure_dir


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: str | Path, indent: int = 2) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def read_csv(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs)


def write_csv(df: pd.DataFrame, path: str | Path, index: bool = False, **kwargs: Any) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    df.to_csv(p, index=index, **kwargs)

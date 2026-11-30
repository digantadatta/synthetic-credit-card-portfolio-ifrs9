"""Reading and writing portfolio tables (Parquet and/or CSV)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from ccportfolio.generator import TABLES, Portfolio

logger = logging.getLogger(__name__)

_DATE_COLUMNS = {
    "customers": ["onboarding_month"],
    "accounts": ["open_month", "chargeoff_month"],
    "monthly_statements": ["statement_month"],
    "transactions_summary": ["statement_month"],
    "macro": ["statement_month"],
}


def save_portfolio(portfolio: Portfolio, out_dir: str | Path, fmt: str = "parquet") -> list[Path]:
    """Write every table to ``out_dir``.

    Args:
        portfolio: Generated portfolio.
        out_dir: Destination directory (created if needed).
        fmt: ``"parquet"``, ``"csv"`` or ``"both"``.

    Returns:
        List of written file paths.
    """
    if fmt not in {"parquet", "csv", "both"}:
        raise ValueError(f"unsupported format: {fmt}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, df in portfolio.tables().items():
        if fmt in {"parquet", "both"}:
            path = out / f"{name}.parquet"
            df.to_parquet(path, index=False)
            written.append(path)
        if fmt in {"csv", "both"}:
            path = out / f"{name}.csv"
            df.to_csv(path, index=False)
            written.append(path)
    meta_path = out / "metadata.json"
    meta_path.write_text(json.dumps(portfolio.metadata, indent=2), encoding="utf-8")
    written.append(meta_path)
    logger.info("Wrote %d files to %s", len(written), out)
    return written


def load_portfolio(data_dir: str | Path) -> Portfolio:
    """Load a portfolio written by :func:`save_portfolio` (Parquet preferred over CSV)."""
    base = Path(data_dir)
    frames: dict[str, pd.DataFrame] = {}
    for name in TABLES:
        pq, csv = base / f"{name}.parquet", base / f"{name}.csv"
        if pq.exists():
            frames[name] = pd.read_parquet(pq)
        elif csv.exists():
            frames[name] = pd.read_csv(csv, parse_dates=_DATE_COLUMNS[name])
        else:
            raise FileNotFoundError(f"missing table '{name}' in {base}")
    meta_path = base / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return Portfolio(**frames, metadata=meta)

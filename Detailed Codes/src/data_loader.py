"""Data loading utilities."""
from pathlib import Path
import pandas as pd
from . import config


def resolve_data_paths(data_dir: str | Path | None = None) -> dict:
    """Return canonical input file paths."""
    root = Path(data_dir) if data_dir else config.DEFAULT_DATA_DIR
    return {
        'supply_chain': root / config.DATA_FILE,
        'description': root / config.DESCRIPTION_FILE,
        'access_logs': root / config.ACCESS_LOG_FILE,
    }


def load_raw_data(data_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load DataCo supply-chain records and tokenized access logs."""
    paths = resolve_data_paths(data_dir)
    missing = [str(p) for p in [paths['supply_chain'], paths['access_logs']] if not p.exists()]
    if missing:
        raise FileNotFoundError('Missing required input file(s): ' + ', '.join(missing))
    df = pd.read_csv(paths['supply_chain'], encoding='latin1')
    logs = pd.read_csv(paths['access_logs'], encoding='latin1')
    return df, logs


def export_data_dictionary(output_dir: str | Path, data_dir: str | Path | None = None) -> None:
    """Copy the provided data dictionary into the output package when available."""
    paths = resolve_data_paths(data_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if paths['description'].exists():
        pd.read_csv(paths['description'], encoding='latin1').to_csv(out / 'data_dictionary.csv', index=False)

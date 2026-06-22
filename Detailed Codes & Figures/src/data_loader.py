"""Data-loading utilities."""
from pathlib import Path
import pandas as pd
from . import config


def load_raw_data(data_dir: str | Path = config.DEFAULT_DATA_DIR):
    """Load DataCo supply-chain data, data description, and access logs."""
    data_dir = Path(data_dir)
    required = [config.DATA_FILE, config.DESCRIPTION_FILE, config.ACCESS_LOG_FILE]
    missing = [name for name in required if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required input file(s) in {data_dir}: {', '.join(missing)}"
        )
    raw = pd.read_csv(data_dir / config.DATA_FILE, encoding='latin1')
    desc = pd.read_csv(data_dir / config.DESCRIPTION_FILE, encoding='latin1')
    logs = pd.read_csv(data_dir / config.ACCESS_LOG_FILE, encoding='latin1')
    return raw, desc, logs

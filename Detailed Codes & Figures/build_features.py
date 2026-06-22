"""Build leakage-controlled modeling frame and save it for model-training scripts."""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse
import sys
import json
import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_ROOT))

from src import config
from src.data_loader import load_raw_data
from src.feedback_features import build_modeling_frame
from src.reporting import ensure_output_dirs


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', default=str(config.DEFAULT_DATA_DIR))
    p.add_argument('--output-dir', default=str(config.DEFAULT_OUTPUT_DIR))
    return p.parse_args()


def main(data_dir=config.DEFAULT_DATA_DIR, output_dir=config.DEFAULT_OUTPUT_DIR):
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir = ensure_output_dirs(output_dir)
    work_dir = output_dir / '_work'
    work_dir.mkdir(parents=True, exist_ok=True)
    print('Loading raw data...', flush=True)
    raw, desc, logs = load_raw_data(data_dir)
    print('Building enhanced leakage-controlled features...', flush=True)
    df = build_modeling_frame(raw, logs).replace([np.inf, -np.inf], np.nan)
    df.to_pickle(work_dir / 'modeling_frame.pkl')
    desc.to_csv(output_dir / 'data_description.csv', index=False)
    summary = {
        'n_rows': int(len(df)),
        'target_rate_all': float(df[config.TARGET_COL].mean()),
        'modeling_frame_pickle': str(work_dir / 'modeling_frame.pkl')
    }
    with open(work_dir / 'build_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    args = parse_args()
    main(data_dir=args.data_dir, output_dir=args.output_dir)

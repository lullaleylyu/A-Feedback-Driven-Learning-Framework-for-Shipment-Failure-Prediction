"""Reporting helpers for output files."""
from pathlib import Path
import json
import pandas as pd


def ensure_output_dirs(output_dir):
    output_dir = Path(output_dir)
    (output_dir / 'figures').mkdir(parents=True, exist_ok=True)
    return output_dir


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)


def write_data_dictionary(path):
    rows = [
        ('shipment_failure', 'Target; 1 indicates late delivery/shipment failure proxy.'),
        ('scheduled_days', 'Days for shipment scheduled by the fulfillment system.'),
        ('fb_*_late_rate', 'Leakage-controlled expanding historical late-delivery rate by group.'),
        ('roll_*_late_rate_*d', 'Shifted rolling daily late-rate signal using previous days only.'),
        ('ewma_*_late_rate', 'Shifted exponentially weighted memory of prior late-delivery outcomes.'),
        ('signal_persistence', 'Average repeated risk pressure across historical and rolling late-rate signals.'),
        ('signal_intensity', 'Magnitude of historical delay gap, log-transformed.'),
        ('signal_spread', 'Number of risk channels above the global prior late-rate.'),
        ('interaction_amplification', 'Persistence-intensity-spread interaction term.'),
        ('risk_accumulation_score', 'Composite framework risk score combining persistence, intensity, spread, amplification, and EWMA.'),
        ('*_interaction', 'Explicit interaction features used by the nonlinear feedback model.'),
        ('Total_Cost', 'Cost-sensitive operational loss: C_FN*FN + C_FP*FP.'),
        ('Precision_at_TopK', 'Precision among shipments assigned to the top-k highest risk scores.'),
        ('Lift_at_TopK', 'Improvement in top-k precision compared with the overall failure base rate.'),
    ]
    pd.DataFrame(rows, columns=['Field', 'Description']).to_csv(path, index=False)

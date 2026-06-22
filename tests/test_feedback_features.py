import sys
from pathlib import Path

import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "Detailed Codes & Figures"
sys.path.insert(0, str(PACKAGE_ROOT))

from src import config
from src.feedback_features import (
    add_escalation_and_risk_features,
    add_historical_feedback_features,
    add_rolling_feedback_features,
)


def _base_frame():
    return pd.DataFrame(
        {
            "shipment_failure": [0, 1, 1, 1],
            "_delay_gap_outcome": [0, 2, 4, 0],
            "order_dt": pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
            ),
            "Market": ["A", "A", "B", "B"],
            "Order Region": ["R1", "R1", "R2", "R2"],
            "Shipping Mode": ["M1", "M1", "M2", "M2"],
            "Category Name": ["C1", "C1", "C2", "C2"],
            "Order Country": ["US", "US", "CA", "CA"],
            "Order Status": ["COMPLETE", "COMPLETE", "PENDING", "PENDING"],
        }
    )


def test_historical_feedback_uses_fixed_cold_start_prior_not_full_sample_mean():
    out = add_historical_feedback_features(_base_frame())

    full_sample_mean = _base_frame()["shipment_failure"].mean()
    assert full_sample_mean != config.DEFAULT_PRIOR_RATE
    assert out.loc[0, "fb_market_late_rate"] == config.DEFAULT_PRIOR_RATE
    assert out.loc[2, "fb_market_late_rate"] == config.DEFAULT_PRIOR_RATE


def test_rolling_feedback_uses_fixed_prior_for_first_available_group_day():
    out = add_rolling_feedback_features(_base_frame())

    assert out.loc[0, "roll_shipmode_late_rate_7d"] == config.DEFAULT_PRIOR_RATE
    assert out.loc[2, "roll_shipmode_late_rate_7d"] == config.DEFAULT_PRIOR_RATE


def test_signal_spread_uses_rowwise_prior_threshold():
    out = add_historical_feedback_features(_base_frame())
    out = add_rolling_feedback_features(out)
    out = add_escalation_and_risk_features(out)

    assert "signal_spread" in out
    assert out["signal_spread"].between(0, 7).all()

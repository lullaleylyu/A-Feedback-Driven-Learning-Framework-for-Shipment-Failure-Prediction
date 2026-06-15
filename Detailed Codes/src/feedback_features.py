"""Feedback memory, escalation, and risk-accumulation feature engineering."""
import numpy as np
import pandas as pd


def add_expanding_mean_shifted(frame: pd.DataFrame, group_col: str, value_col: str, out_col: str) -> pd.DataFrame:
    """Add grouped expanding mean shifted by one row to avoid label leakage."""
    g = frame.groupby(group_col, sort=False)[value_col]
    csum = g.cumsum() - frame[value_col]
    ccnt = frame.groupby(group_col, sort=False).cumcount()
    frame[out_col] = csum / ccnt.replace(0, np.nan)
    return frame


def add_historical_feedback_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create shifted historical late-rate, delay-gap, and lane-volume signals."""
    out = df.copy()
    for grp, col in [
        ('Market', 'fb_market_late_rate'),
        ('Order Region', 'fb_region_late_rate'),
        ('Shipping Mode', 'fb_shipmode_late_rate'),
        ('Category Name', 'fb_category_late_rate'),
        ('Order Country', 'fb_country_late_rate'),
        ('Order Status', 'fb_orderstatus_late_rate'),
    ]:
        out = add_expanding_mean_shifted(out, grp, 'shipment_failure', col)

    for grp, col in [
        ('Market', 'fb_market_delay_gap'),
        ('Shipping Mode', 'fb_shipmode_delay_gap'),
        ('Order Region', 'fb_region_delay_gap'),
    ]:
        out = add_expanding_mean_shifted(out, grp, '_delay_gap_outcome', col)

    out['order_date'] = out['order_dt'].dt.floor('D')
    lane_daily = out.groupby(['Market', 'Order Region', 'order_date']).size().rename('daily_lane_orders').reset_index()
    lane_daily = lane_daily.sort_values(['Market', 'Order Region', 'order_date'])
    lane_daily['fb_lane_volume_7d'] = lane_daily.groupby(['Market', 'Order Region'])['daily_lane_orders'].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).sum()
    )
    out = out.merge(lane_daily[['Market', 'Order Region', 'order_date', 'fb_lane_volume_7d']], how='left', on=['Market', 'Order Region', 'order_date'])

    global_prior = out['shipment_failure'].expanding().mean().shift(1).fillna(out['shipment_failure'].mean())
    for col in [c for c in out.columns if c.startswith('fb_')]:
        if 'rate' in col:
            out[col] = out[col].fillna(global_prior)
        else:
            out[col] = out[col].fillna(0)
    return out


def add_escalation_and_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add framework equations: persistence, intensity, spread, amplification, risk score."""
    out = df.copy()
    prior = out['shipment_failure'].mean()
    out['signal_persistence'] = out[[
        'fb_market_late_rate', 'fb_region_late_rate', 'fb_shipmode_late_rate',
        'fb_category_late_rate', 'fb_country_late_rate'
    ]].mean(axis=1)
    out['signal_intensity'] = np.log1p(np.maximum(0, out[[
        'fb_market_delay_gap', 'fb_shipmode_delay_gap', 'fb_region_delay_gap'
    ]].mean(axis=1)))
    out['signal_spread'] = (out[[
        'fb_market_late_rate', 'fb_region_late_rate', 'fb_shipmode_late_rate',
        'fb_category_late_rate', 'fb_orderstatus_late_rate'
    ]] > prior).sum(axis=1)
    out['interaction_amplification'] = out['signal_persistence'] * (1 + out['signal_intensity']) * (1 + out['signal_spread'] / 5.0)
    out['risk_accumulation_score'] = (
        0.40 * out['signal_persistence']
        + 0.25 * out['signal_intensity']
        + 0.20 * (out['signal_spread'] / 5.0)
        + 0.15 * out['interaction_amplification']
    )
    return out


def build_modeling_frame(raw_df: pd.DataFrame, logs: pd.DataFrame) -> pd.DataFrame:
    """One-call feature builder used by all experiments."""
    from .preprocessing import prepare_base_frame, add_access_log_attention, add_basic_operational_features
    df = prepare_base_frame(raw_df)
    df = add_access_log_attention(df, logs)
    df = add_basic_operational_features(df)
    df = add_historical_feedback_features(df)
    df = add_escalation_and_risk_features(df)
    return df

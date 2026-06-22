"""Feedback memory, rolling weak signals, escalation, and risk-accumulation features."""
import numpy as np
import pandas as pd

from . import config


def add_expanding_mean_shifted(frame: pd.DataFrame, group_col: str, value_col: str, out_col: str) -> pd.DataFrame:
    """Add grouped expanding mean shifted by one row to avoid label leakage."""
    g = frame.groupby(group_col, sort=False)[value_col]
    csum = g.cumsum() - frame[value_col]
    ccnt = frame.groupby(group_col, sort=False).cumcount()
    frame[out_col] = csum / ccnt.replace(0, np.nan)
    return frame


def _prior_series(out: pd.DataFrame, value_col: str, default_prior: float = config.DEFAULT_PRIOR_RATE) -> pd.Series:
    """Prior value available before each row, with a fixed cold-start default.

    Do not initialize missing priors with the full-sample target mean; that would
    leak future labels into early or previously unseen groups.
    """
    return out[value_col].expanding().mean().shift(1).fillna(default_prior)


def _add_shifted_daily_rolling_rate(out: pd.DataFrame, group_cols, value_col: str, out_col: str, window_days: int):
    """Create a daily shifted rolling mean at group level and merge it back to rows.

    The feature for a given date uses only previous dates for the same group, which
    avoids using the current shipment outcome to predict itself.
    """
    group_cols = list(group_cols)
    daily = out.groupby(group_cols + ['order_date'])[value_col].mean().rename('_daily_value').reset_index()
    daily = daily.sort_values(group_cols + ['order_date'])
    daily[out_col] = daily.groupby(group_cols)['_daily_value'].transform(
        lambda s: s.shift(1).rolling(window_days, min_periods=1).mean()
    )
    return out.merge(daily[group_cols + ['order_date', out_col]], how='left', on=group_cols + ['order_date'])


def _add_ewma_shifted(out: pd.DataFrame, group_col: str, value_col: str, out_col: str, alpha: float = 0.20):
    """Add grouped shifted EWMA signal."""
    out[out_col] = out.groupby(group_col, sort=False)[value_col].transform(
        lambda s: s.shift(1).ewm(alpha=alpha, adjust=False).mean()
    )
    return out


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

    global_prior = _prior_series(out, 'shipment_failure')
    for col in [c for c in out.columns if c.startswith('fb_')]:
        if 'rate' in col:
            out[col] = out[col].fillna(global_prior)
        else:
            out[col] = out[col].fillna(0)
    return out


def add_rolling_feedback_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling-window and EWMA weak-signal features."""
    out = df.copy()
    out['order_date'] = out['order_dt'].dt.floor('D')

    for group, prefix in [
        (['Shipping Mode'], 'roll_shipmode_late_rate'),
        (['Order Region'], 'roll_region_late_rate'),
        (['Category Name'], 'roll_category_late_rate'),
    ]:
        for w in [7, 14, 30]:
            out = _add_shifted_daily_rolling_rate(out, group, 'shipment_failure', f'{prefix}_{w}d', w)

    out = _add_shifted_daily_rolling_rate(out, ['Shipping Mode', 'Order Region'], 'shipment_failure', 'roll_shipmode_region_late_rate_14d', 14)
    out = _add_shifted_daily_rolling_rate(out, ['Category Name', 'Market'], 'shipment_failure', 'roll_category_market_late_rate_14d', 14)

    for grp, col in [
        ('Shipping Mode', 'ewma_shipmode_late_rate'),
        ('Order Region', 'ewma_region_late_rate'),
        ('Category Name', 'ewma_category_late_rate'),
    ]:
        out = _add_ewma_shifted(out, grp, 'shipment_failure', col, alpha=0.20)

    prior = _prior_series(out, 'shipment_failure')
    for col in [c for c in out.columns if c.startswith('roll_') or c.startswith('ewma_')]:
        out[col] = out[col].fillna(prior)
    return out


def add_escalation_and_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add framework equations: persistence, intensity, spread, amplification, risk score."""
    out = df.copy()
    prior = _prior_series(out, 'shipment_failure')
    persistence_cols = [
        'fb_market_late_rate', 'fb_region_late_rate', 'fb_shipmode_late_rate',
        'fb_category_late_rate', 'fb_country_late_rate',
        'roll_shipmode_late_rate_14d', 'roll_region_late_rate_14d', 'roll_category_late_rate_14d'
    ]
    out['signal_persistence'] = out[persistence_cols].mean(axis=1)
    out['signal_intensity'] = np.log1p(np.maximum(0, out[[
        'fb_market_delay_gap', 'fb_shipmode_delay_gap', 'fb_region_delay_gap'
    ]].mean(axis=1)))
    spread_cols = [
        'fb_market_late_rate', 'fb_region_late_rate', 'fb_shipmode_late_rate',
        'fb_category_late_rate', 'fb_orderstatus_late_rate',
        'roll_shipmode_region_late_rate_14d', 'roll_category_market_late_rate_14d'
    ]
    out['signal_spread'] = out[spread_cols].gt(prior, axis=0).sum(axis=1)
    out['interaction_amplification'] = out['signal_persistence'] * (1 + out['signal_intensity']) * (1 + out['signal_spread'] / 7.0)
    out['risk_accumulation_score'] = (
        0.35 * out['signal_persistence']
        + 0.20 * out['signal_intensity']
        + 0.20 * (out['signal_spread'] / 7.0)
        + 0.15 * out['interaction_amplification']
        + 0.10 * out[['ewma_shipmode_late_rate', 'ewma_region_late_rate', 'ewma_category_late_rate']].mean(axis=1)
    )
    return out


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add explicit interaction terms aligned with the signal-amplification framework."""
    out = df.copy()
    out['risk_x_scheduled_days'] = out['risk_accumulation_score'] * out['scheduled_days']
    out['risk_x_order_quantity'] = out['risk_accumulation_score'] * out['Order Item Quantity']
    out['persistence_x_intensity'] = out['signal_persistence'] * out['signal_intensity']
    out['persistence_x_spread'] = out['signal_persistence'] * out['signal_spread']
    out['shipmode_region_interaction'] = out['fb_shipmode_late_rate'] * out['fb_region_late_rate']
    out['category_market_interaction'] = out['fb_category_late_rate'] * out['fb_market_late_rate']
    out['volume_pressure_x_persistence'] = np.log1p(out['fb_lane_volume_7d']) * out['signal_persistence']
    return out


def build_modeling_frame(raw_df: pd.DataFrame, logs: pd.DataFrame) -> pd.DataFrame:
    """One-call feature builder used by all experiments."""
    from .preprocessing import prepare_base_frame, add_access_log_attention, add_basic_operational_features
    df = prepare_base_frame(raw_df)
    df = add_access_log_attention(df, logs)
    df = add_basic_operational_features(df)
    df = add_historical_feedback_features(df)
    df = add_rolling_feedback_features(df)
    df = add_escalation_and_risk_features(df)
    df = add_interaction_features(df)
    return df

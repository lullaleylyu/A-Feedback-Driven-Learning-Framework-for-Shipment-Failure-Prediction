import numpy as np
import pandas as pd

ROLLING_WINDOWS_DAYS = [7, 14, 30]
ALPHA_EWMA = 0.30
RISK_WEIGHTS = {
    "persistence": 0.40,
    "intensity": 0.25,
    "spread": 0.20,
    "amplification": 0.15,
}


def add_lagged_rate(df: pd.DataFrame, group_col: str, target_col: str = "tardy_lot") -> pd.DataFrame:
    feature_name = f"hist_rate_{group_col}"
    cum_fail = df.groupby(group_col)[target_col].cumsum() - df[target_col]
    cum_count = df.groupby(group_col).cumcount()
    global_prior = df[target_col].expanding().mean().shift(1).fillna(df[target_col].mean())
    df[feature_name] = (cum_fail / cum_count.replace(0, np.nan)).fillna(global_prior)
    return df


def add_rolling_rate(df: pd.DataFrame, group_col: str, window_days: int, target_col: str = "tardy_lot") -> pd.DataFrame:
    feature_name = f"roll_{window_days}d_rate_{group_col}"
    values = pd.Series(index=df.index, dtype=float)
    # group-wise time rolling; closed='left' prevents same-lot outcome leakage
    for _, sub in df.groupby(group_col, sort=False):
        sub = sub.sort_values(["STARTDATE", "LOT"])
        s = pd.Series(sub[target_col].values, index=pd.DatetimeIndex(sub["STARTDATE"]))
        rr = s.rolling(f"{window_days}D", closed="left").mean()
        values.loc[sub.index] = rr.values
    fallback = f"hist_rate_{group_col}"
    df[feature_name] = values.fillna(df[fallback])
    return df


def add_ewma_rate(df: pd.DataFrame, group_col: str, alpha: float = ALPHA_EWMA, target_col: str = "tardy_lot") -> pd.DataFrame:
    feature_name = f"ewma_{group_col}"
    df[feature_name] = np.nan
    global_prior = df[target_col].mean()
    for _, indices in df.groupby(group_col, sort=False).groups.items():
        ewma = global_prior
        for i in indices:
            df.at[i, feature_name] = ewma
            ewma = alpha * df.at[i, target_col] + (1.0 - alpha) * ewma
    return df


def add_prior_cycle_memory(df: pd.DataFrame, group_col: str = "PART") -> pd.DataFrame:
    feature_name = f"prior_cycle_mean_{group_col}"
    cum_cycle = df.groupby(group_col)["cycle_time_min"].cumsum() - df["cycle_time_min"]
    cum_count = df.groupby(group_col).cumcount()
    global_median = df["cycle_time_min"].median()
    df[feature_name] = (cum_cycle / cum_count.replace(0, np.nan)).fillna(global_median)
    return df


def add_feedback_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["STARTDATE", "LOT"]).reset_index(drop=True).copy()
    group_channels = ["PART", "route_id", "lot_type", "priority_class", "first_area"]

    for channel in group_channels:
        df = add_lagged_rate(df, channel)
        for window in ROLLING_WINDOWS_DAYS:
            df = add_rolling_rate(df, channel, window)
        df = add_ewma_rate(df, channel)

    df = add_prior_cycle_memory(df, "PART")

    hist_cols = [f"hist_rate_{g}" for g in group_channels]
    roll_cols = [f"roll_{w}d_rate_{g}" for g in group_channels for w in ROLLING_WINDOWS_DAYS]
    ewma_cols = [f"ewma_{g}" for g in group_channels]
    feedback_cols = hist_cols + roll_cols + ewma_cols

    df["Persistence"] = df[hist_cols].mean(axis=1)

    # Intensity is a prediction-time slack pressure proxy:
    # prior mean cycle time minus available due-date slack. Positive values indicate pressure.
    df["historical_delay_gap"] = df["prior_cycle_mean_PART"] - df["due_slack_min"]
    df["Intensity"] = np.log1p(np.maximum(0, df["historical_delay_gap"].fillna(0)))

    thresholds = df[feedback_cols].mean(axis=0)
    K = len(feedback_cols)
    df["Spread"] = df[feedback_cols].gt(thresholds, axis=1).sum(axis=1)
    df["Amplification"] = df["Persistence"] * (1 + df["Intensity"]) * (1 + df["Spread"] / K)

    df["RiskScore"] = (
        RISK_WEIGHTS["persistence"] * df["Persistence"]
        + RISK_WEIGHTS["intensity"] * df["Intensity"]
        + RISK_WEIGHTS["spread"] * (df["Spread"] / K)
        + RISK_WEIGHTS["amplification"] * df["Amplification"]
    )

    df["RiskScore_x_slack"] = df["RiskScore"] * df["due_slack_days"]
    df["Persistence_x_Intensity"] = df["Persistence"] * df["Intensity"]
    return df

"""Feature-building functions for outcome-availability-safe feedback memory.

This module contains the central logic used in the revised experiments. It is kept
separate from `run_all.py` so reviewers can inspect the leakage-control rule directly.
"""
import numpy as np
import pandas as pd

def define_dataco_time_columns(df):
    out = df.copy()
    out["order_dt"] = pd.to_datetime(out["order date (DateOrders)"], errors="coerce")
    out["ship_dt"] = pd.to_datetime(out["shipping date (DateOrders)"], errors="coerce")
    out["prediction_dt"] = out["order_dt"]
    out["outcome_available_dt"] = out["ship_dt"]
    out["shipment_failure"] = out["Late_delivery_risk"].astype(int)
    return out.dropna(subset=["prediction_dt", "outcome_available_dt"])

def define_smt_time_columns(df):
    out = df.copy()
    out["prediction_dt"] = pd.to_datetime(out["STARTDATE"])
    out["outcome_available_dt"] = pd.to_datetime(out["COMPDATE"])
    out["tardy_lot"] = (pd.to_datetime(out["COMPDATE"]) > pd.to_datetime(out["DUEDATE"])).astype(int)
    return out.dropna(subset=["prediction_dt", "outcome_available_dt"])

def keep_order_id_together(df, train_ratio=0.70, val_ratio=0.15):
    entities = df.groupby("Order Id")["order_dt"].min().sort_values().reset_index()
    n = len(entities); train_end = int(train_ratio*n); val_end = int((train_ratio+val_ratio)*n)
    part = {oid:"train" for oid in entities.iloc[:train_end]["Order Id"]}
    part.update({oid:"validation" for oid in entities.iloc[train_end:val_end]["Order Id"]})
    part.update({oid:"test" for oid in entities.iloc[val_end:]["Order Id"]})
    out = df.copy(); out["partition"] = out["Order Id"].map(part); return out

def strict_asof_eligibility(focal_prediction_time, prior_outcome_available_time):
    """True only when the historical label is observable before focal prediction."""
    return prior_outcome_available_time < focal_prediction_time

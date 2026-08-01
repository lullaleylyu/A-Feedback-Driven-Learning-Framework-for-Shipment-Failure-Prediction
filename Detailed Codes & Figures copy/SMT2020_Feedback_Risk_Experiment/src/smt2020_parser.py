import csv
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def extract_smt2020_zip(zip_path: str, work_dir: str) -> Path:
    zip_path = Path(zip_path)
    work_dir = Path(work_dir)
    extract_dir = work_dir / "smt2020_extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    marker = extract_dir / ".extracted"
    if not marker.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        marker.write_text("ok", encoding="utf-8")
    return extract_dir


def read_utf16_tsv(path: str) -> pd.DataFrame:
    with open(path, "r", encoding="utf-16") as f:
        lines = [line.rstrip("\n\r") for line in f if line.strip() and not line.startswith("~Report time")]
    if not lines:
        return pd.DataFrame()
    return pd.DataFrame(list(csv.DictReader(lines, delimiter="\t")))


def find_autosched_model_dir(extract_dir: str, dataset: int) -> Path:
    extract_dir = Path(extract_dir)
    candidates = list(extract_dir.glob(f"**/AutoSched/dataset {dataset}/*_Model"))
    if not candidates:
        raise FileNotFoundError(f"Could not find AutoSched model directory for dataset {dataset} under {extract_dir}")
    return candidates[0]


def infer_lot_type(lot_name: str) -> str:
    lot_name = str(lot_name)
    if "SuperHotLot" in lot_name:
        return "superhot"
    if "HotLot" in lot_name:
        return "hot"
    if "Eng" in lot_name or "E_Lot" in lot_name or "Engineering" in lot_name:
        return "engineering"
    return "regular"


def parse_lot_report(model_dir: str, exclude_initial_wip: bool = True) -> pd.DataFrame:
    model_dir = Path(model_dir)
    lot_path = model_dir / "lot.rep"
    if not lot_path.exists():
        raise FileNotFoundError(f"lot.rep not found at {lot_path}")

    df = read_utf16_tsv(str(lot_path))
    required = ["PART", "LOT", "STARTDATE", "COMPDATE", "DUEDATE"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in lot.rep: {missing}")

    for col in ["STARTDATE", "COMPDATE", "DUEDATE"]:
        df[col] = pd.to_datetime(df[col], format="%m/%d/%Y %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["STARTDATE", "COMPDATE", "DUEDATE", "PART", "LOT"]).copy()
    df["is_initial_wip"] = df["LOT"].astype(str).str.startswith("Init_").astype(int)
    if exclude_initial_wip:
        df = df[df["is_initial_wip"] == 0].copy()

    df["tardy_lot"] = (df["COMPDATE"] > df["DUEDATE"]).astype(int)
    df["cycle_time_min"] = (df["COMPDATE"] - df["STARTDATE"]).dt.total_seconds() / 60.0
    df["due_slack_min"] = (df["DUEDATE"] - df["STARTDATE"]).dt.total_seconds() / 60.0
    df["due_slack_days"] = df["due_slack_min"] / 1440.0
    df["start_day_index"] = (df["STARTDATE"] - df["STARTDATE"].min()).dt.total_seconds() / 86400.0
    df["start_week"] = np.floor(df["start_day_index"] / 7).astype(int)
    df["start_month"] = df["STARTDATE"].dt.month.astype(int)
    df["lot_type"] = df["LOT"].map(infer_lot_type)
    df["priority_class"] = df["lot_type"].map({"regular": 10, "engineering": 15, "hot": 20, "superhot": 30}).fillna(10).astype(int)
    return df.sort_values(["STARTDATE", "LOT"]).reset_index(drop=True)


def parse_part_file(model_dir: str) -> pd.DataFrame:
    model_dir = Path(model_dir)
    asd_dirs = list(model_dir.glob("*.asd"))
    if not asd_dirs:
        raise FileNotFoundError(f"No .asd directory found under {model_dir}")
    part_file = asd_dirs[0] / "part.txt"
    if not part_file.exists():
        raise FileNotFoundError(f"part.txt not found at {part_file}")
    df = read_utf16_tsv(str(part_file))
    df.columns = [c.strip() for c in df.columns]
    rename = {"ROUTE": "route_id", "ROUTEFILE": "route_file", "PARTFAM": "product_family", "PARTGRP": "part_group"}
    return df.rename(columns=rename)


def parse_route_file(path: str) -> dict:
    df = read_utf16_tsv(path)
    if df.empty:
        return {}
    for col in ["PTIME", "PTIME2"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "PTIME" in df.columns:
        ptime = df["PTIME"].fillna(0)
    else:
        ptime = pd.Series([0] * len(df))
    area = df["IGNORE"] if "IGNORE" in df.columns else df.get("DESC", pd.Series(["unknown"] * len(df)))
    return {
        "route_steps": len(df),
        "route_planned_proc_min": float(ptime.sum()),
        "route_unique_stnfam": int(df["STNFAM"].nunique()) if "STNFAM" in df.columns else np.nan,
        "route_unique_area": int(area.nunique()),
        "route_batch_steps": int((df.get("PTPER", pd.Series(dtype=str)) == "per_batch").sum()) if "PTPER" in df.columns else 0,
        "route_cqt_steps": int(pd.to_numeric(df.get("CQT", pd.Series(dtype=float)), errors="coerce").notna().sum()) if "CQT" in df.columns else 0,
        "first_stnfam": str(df["STNFAM"].iloc[0]) if "STNFAM" in df.columns and len(df) > 0 else "unknown",
        "first_area": str(area.iloc[0]) if len(df) > 0 else "unknown",
    }


def add_route_features(df: pd.DataFrame, model_dir: str) -> pd.DataFrame:
    model_dir = Path(model_dir)
    asd_dir = list(model_dir.glob("*.asd"))[0]
    part_df = parse_part_file(str(model_dir))
    rows = []
    for _, row in part_df.iterrows():
        route_file = row.get("route_file")
        path = asd_dir / str(route_file)
        feat = parse_route_file(str(path)) if path.exists() else {}
        feat.update({
            "PART": row.get("PART"),
            "route_id": row.get("route_id"),
            "product_family": row.get("product_family"),
            "part_group": row.get("part_group"),
        })
        rows.append(feat)
    route_df = pd.DataFrame(rows)
    out = df.merge(route_df, on="PART", how="left")
    out["start_date_only"] = out["STARTDATE"].dt.date.astype(str)
    daily = out.groupby(["start_date_only", "PART"]).size().rename("planned_daily_part_releases").reset_index()
    out = out.merge(daily, on=["start_date_only", "PART"], how="left")
    return out

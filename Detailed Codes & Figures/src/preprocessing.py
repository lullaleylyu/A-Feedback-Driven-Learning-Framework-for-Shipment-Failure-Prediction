"""Basic preprocessing and leakage-aware target creation."""
import numpy as np
import pandas as pd


def prepare_base_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Create chronological frame and shipment-failure target.

    Leakage control: `Delivery Status` and real shipping time are not used as ordinary
    predictors. Real shipping time is used only to construct shifted historical signals.
    """
    out = df.copy()
    out['order_dt'] = pd.to_datetime(out['order date (DateOrders)'], errors='coerce')
    out['ship_dt'] = pd.to_datetime(out['shipping date (DateOrders)'], errors='coerce')
    out['shipment_failure'] = out['Late_delivery_risk'].astype(int)
    out = out.dropna(subset=['order_dt']).sort_values('order_dt').reset_index(drop=True)
    return out


def add_access_log_attention(df: pd.DataFrame, logs: pd.DataFrame) -> pd.DataFrame:
    """Add product/category attention proxies from tokenized access logs.

    The public tokenized log file does not provide event timestamps aligned to the
    shipment records. These are therefore static catalog-level proxies, not
    leakage-controlled behavioral time-series features.
    """
    out = df.copy()
    log_df = logs.copy()
    log_df['Product_norm'] = log_df['Product'].astype(str).str.strip().str.lower()
    log_df['Category_norm'] = log_df['Category'].astype(str).str.strip().str.lower()
    prod_log = log_df.groupby('Product_norm').size().rename('product_access_count').reset_index()
    cat_log = log_df.groupby('Category_norm').size().rename('category_access_count').reset_index()
    out['Product_norm'] = out['Product Name'].astype(str).str.strip().str.lower()
    out['Category_norm'] = out['Category Name'].astype(str).str.strip().str.lower()
    out = out.merge(prod_log, how='left', on='Product_norm')
    out = out.merge(cat_log, how='left', on='Category_norm')
    out[['product_access_count', 'category_access_count']] = out[['product_access_count', 'category_access_count']].fillna(0)
    out['log_product_attention'] = np.log1p(out['product_access_count'])
    out['log_category_attention'] = np.log1p(out['category_access_count'])
    return out


def add_basic_operational_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add ordinary operational and temporal predictors."""
    out = df.copy()
    out['scheduled_days'] = out['Days for shipment (scheduled)']
    out['order_month'] = out['order_dt'].dt.month
    out['order_dow'] = out['order_dt'].dt.dayofweek
    out['order_hour'] = out['order_dt'].dt.hour
    out['is_weekend_order'] = out['order_dow'].isin([5, 6]).astype(int)
    out['discount_to_price'] = out['Order Item Discount'] / out['Order Item Product Price'].replace(0, np.nan)
    out['discount_to_price'] = out['discount_to_price'].replace([np.inf, -np.inf], np.nan).fillna(0)
    out['log_sales'] = np.log1p(np.maximum(out['Sales'], 0))
    out['log_order_total'] = np.log1p(np.maximum(out['Order Item Total'], 0))
    out['_delay_gap_outcome'] = out['Days for shipping (real)'] - out['Days for shipment (scheduled)']
    return out


def chronological_split_indices(n: int, train_ratio: float = 0.70, validation_ratio: float = 0.15):
    """Return train/validation/test row indices for chronological evaluation."""
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + validation_ratio))
    return np.arange(0, train_end), np.arange(train_end, val_end), np.arange(val_end, n)

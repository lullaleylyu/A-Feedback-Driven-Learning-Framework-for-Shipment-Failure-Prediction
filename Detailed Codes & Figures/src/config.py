"""Project configuration for enhanced feedback-driven supply-chain reliability experiments."""
from pathlib import Path

RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = Path('/mnt/data')
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / 'outputs'
DEFAULT_PRIOR_RATE = 0.5

DATA_FILE = 'DataCoSupplyChainDataset(1).csv'
DESCRIPTION_FILE = 'DescriptionDataCoSupplyChain(2).csv'
ACCESS_LOG_FILE = 'tokenized_access_logs(1).csv'

TARGET_COL = 'shipment_failure'
DATE_COL = 'order_dt'

BASE_NUMERIC_FEATURES = [
    'scheduled_days', 'Benefit per order', 'Sales per customer',
    'Order Item Discount', 'Order Item Discount Rate',
    'Order Item Product Price', 'Order Item Profit Ratio',
    'Order Item Quantity', 'Sales', 'Order Item Total',
    'Order Profit Per Order', 'order_month', 'order_dow', 'order_hour',
    'is_weekend_order', 'discount_to_price', 'log_sales', 'log_order_total',
    'log_product_attention', 'log_category_attention'
]

CATEGORICAL_FEATURES = [
    'Type', 'Category Name', 'Customer Segment', 'Department Name',
    'Market', 'Order Country', 'Order Region', 'Order State',
    'Order Status', 'Shipping Mode'
]

HISTORICAL_FEEDBACK_FEATURES = [
    'fb_market_late_rate', 'fb_region_late_rate', 'fb_shipmode_late_rate',
    'fb_category_late_rate', 'fb_country_late_rate', 'fb_orderstatus_late_rate',
    'fb_market_delay_gap', 'fb_shipmode_delay_gap', 'fb_region_delay_gap',
    'fb_lane_volume_7d'
]

ROLLING_FEEDBACK_FEATURES = [
    'roll_shipmode_late_rate_7d', 'roll_shipmode_late_rate_14d', 'roll_shipmode_late_rate_30d',
    'roll_region_late_rate_7d', 'roll_region_late_rate_14d', 'roll_region_late_rate_30d',
    'roll_category_late_rate_7d', 'roll_category_late_rate_14d', 'roll_category_late_rate_30d',
    'roll_shipmode_region_late_rate_14d', 'roll_category_market_late_rate_14d',
    'ewma_shipmode_late_rate', 'ewma_region_late_rate', 'ewma_category_late_rate'
]

ESCALATION_FEATURES = [
    'signal_persistence', 'signal_intensity', 'signal_spread',
    'interaction_amplification', 'risk_accumulation_score'
]

INTERACTION_FEATURES = [
    'risk_x_scheduled_days', 'risk_x_order_quantity',
    'persistence_x_intensity', 'persistence_x_spread',
    'shipmode_region_interaction', 'category_market_interaction',
    'volume_pressure_x_persistence'
]

FEEDBACK_NUMERIC_FEATURES = (
    BASE_NUMERIC_FEATURES
    + HISTORICAL_FEEDBACK_FEATURES
    + ROLLING_FEEDBACK_FEATURES
    + ESCALATION_FEATURES
    + INTERACTION_FEATURES
)

FEATURE_SETS = {
    'Linear_Baseline': BASE_NUMERIC_FEATURES,
    'Linear_Feedback': FEEDBACK_NUMERIC_FEATURES,
    'GB_Baseline': BASE_NUMERIC_FEATURES,
    'GB_Feedback': FEEDBACK_NUMERIC_FEATURES,
}

ABLATION_FEATURE_SETS = {
    'A1_Baseline_Operational': BASE_NUMERIC_FEATURES,
    'A2_Plus_Historical_Feedback': BASE_NUMERIC_FEATURES + HISTORICAL_FEEDBACK_FEATURES,
    'A3_Plus_Rolling_Feedback': BASE_NUMERIC_FEATURES + HISTORICAL_FEEDBACK_FEATURES + ROLLING_FEEDBACK_FEATURES,
    'A4_Plus_Escalation': BASE_NUMERIC_FEATURES + HISTORICAL_FEEDBACK_FEATURES + ROLLING_FEEDBACK_FEATURES + ESCALATION_FEATURES,
    'A5_Full_Feedback_Interactions': FEEDBACK_NUMERIC_FEATURES,
}

COST_FN_VALUES = [3, 5, 10]
COST_FP = 1
TOP_K_RATES = [0.05, 0.10, 0.20]

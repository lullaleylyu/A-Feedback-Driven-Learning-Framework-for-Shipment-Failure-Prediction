"""Project configuration for the feedback-driven supply-chain reliability experiments."""
from pathlib import Path

RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

DEFAULT_DATA_DIR = Path('/mnt/data')
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'outputs'

DATA_FILE = 'DataCoSupplyChainDataset(1).csv'
DESCRIPTION_FILE = 'DescriptionDataCoSupplyChain(2).csv'
ACCESS_LOG_FILE = 'tokenized_access_logs(1).csv'

BASE_NUMERIC_FEATURES = [
    'scheduled_days', 'Benefit per order', 'Sales per customer',
    'Order Item Discount', 'Order Item Discount Rate',
    'Order Item Product Price', 'Order Item Profit Ratio',
    'Order Item Quantity', 'Sales', 'Order Item Total',
    'Order Profit Per Order', 'order_month', 'order_dow', 'order_hour',
    'is_weekend_order', 'discount_to_price',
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

ESCALATION_FEATURES = [
    'signal_persistence', 'signal_intensity', 'signal_spread',
    'interaction_amplification', 'risk_accumulation_score'
]

FEEDBACK_NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + HISTORICAL_FEEDBACK_FEATURES + ESCALATION_FEATURES

FEATURE_SETS = {
    'M1_Baseline_Operational': BASE_NUMERIC_FEATURES,
    'M2_Baseline_plus_Historical_Feedback': BASE_NUMERIC_FEATURES + HISTORICAL_FEEDBACK_FEATURES,
    'M3_Baseline_plus_Escalation': BASE_NUMERIC_FEATURES + ESCALATION_FEATURES,
    'M4_Full_Feedback_Framework': FEEDBACK_NUMERIC_FEATURES,
}

COST_FN_VALUES = [3, 5, 10]
COST_FP = 1

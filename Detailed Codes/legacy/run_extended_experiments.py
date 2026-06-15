import os, json, warnings, zipfile, shutil
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score, f1_score, brier_score_loss, confusion_matrix
import matplotlib.pyplot as plt

DATA = '/mnt/data/DataCoSupplyChainDataset(1).csv'
LOGS = '/mnt/data/tokenized_access_logs(1).csv'
OUT = '/mnt/data/semiconductor_framework_package'
os.makedirs(OUT, exist_ok=True)
np.random.seed(42)

# ---------- Load ----------
df = pd.read_csv(DATA, encoding='latin1')
logs = pd.read_csv(LOGS, encoding='latin1')
df['order_dt'] = pd.to_datetime(df['order date (DateOrders)'], errors='coerce')
df['ship_dt'] = pd.to_datetime(df['shipping date (DateOrders)'], errors='coerce')
df['shipment_failure'] = df['Late_delivery_risk'].astype(int)
df = df.dropna(subset=['order_dt']).sort_values('order_dt').reset_index(drop=True)

# ---------- Access log attention proxies ----------
logs['Product_norm'] = logs['Product'].astype(str).str.strip().str.lower()
logs['Category_norm'] = logs['Category'].astype(str).str.strip().str.lower()
prod_log = logs.groupby('Product_norm').size().rename('product_access_count').reset_index()
cat_log = logs.groupby('Category_norm').size().rename('category_access_count').reset_index()
df['Product_norm'] = df['Product Name'].astype(str).str.strip().str.lower()
df['Category_norm'] = df['Category Name'].astype(str).str.strip().str.lower()
df = df.merge(prod_log, how='left', on='Product_norm')
df = df.merge(cat_log, how='left', on='Category_norm')
df[['product_access_count','category_access_count']] = df[['product_access_count','category_access_count']].fillna(0)
df['log_product_attention'] = np.log1p(df['product_access_count'])
df['log_category_attention'] = np.log1p(df['category_access_count'])

# ---------- Base and feedback features ----------
df['scheduled_days'] = df['Days for shipment (scheduled)']
df['order_month'] = df['order_dt'].dt.month
df['order_dow'] = df['order_dt'].dt.dayofweek
df['order_hour'] = df['order_dt'].dt.hour
df['is_weekend_order'] = df['order_dow'].isin([5,6]).astype(int)
df['discount_to_price'] = df['Order Item Discount'] / df['Order Item Product Price'].replace(0, np.nan)
df['discount_to_price'] = df['discount_to_price'].replace([np.inf,-np.inf], np.nan).fillna(0)
df['_delay_gap_outcome'] = df['Days for shipping (real)'] - df['Days for shipment (scheduled)']

def add_expanding_mean_shifted(frame, group_col, value_col, out_col):
    g = frame.groupby(group_col, sort=False)[value_col]
    csum = g.cumsum() - frame[value_col]
    ccnt = frame.groupby(group_col, sort=False).cumcount()
    frame[out_col] = csum / ccnt.replace(0, np.nan)
    return frame

for grp, out in [
    ('Market','fb_market_late_rate'),
    ('Order Region','fb_region_late_rate'),
    ('Shipping Mode','fb_shipmode_late_rate'),
    ('Category Name','fb_category_late_rate'),
    ('Order Country','fb_country_late_rate'),
    ('Order Status','fb_orderstatus_late_rate')]:
    df = add_expanding_mean_shifted(df, grp, 'shipment_failure', out)
for grp, out in [
    ('Market','fb_market_delay_gap'),
    ('Shipping Mode','fb_shipmode_delay_gap'),
    ('Order Region','fb_region_delay_gap')]:
    df = add_expanding_mean_shifted(df, grp, '_delay_gap_outcome', out)

df['order_date'] = df['order_dt'].dt.floor('D')
lane_daily = df.groupby(['Market','Order Region','order_date']).size().rename('daily_lane_orders').reset_index()
lane_daily = lane_daily.sort_values(['Market','Order Region','order_date'])
lane_daily['fb_lane_volume_7d'] = lane_daily.groupby(['Market','Order Region'])['daily_lane_orders'].transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())
df = df.merge(lane_daily[['Market','Order Region','order_date','fb_lane_volume_7d']], how='left', on=['Market','Order Region','order_date'])

global_prior = df['shipment_failure'].expanding().mean().shift(1).fillna(df['shipment_failure'].mean())
for c in [c for c in df.columns if c.startswith('fb_')]:
    if 'rate' in c:
        df[c] = df[c].fillna(global_prior)
    else:
        df[c] = df[c].fillna(0)

prior = df['shipment_failure'].mean()
df['signal_persistence'] = df[['fb_market_late_rate','fb_region_late_rate','fb_shipmode_late_rate','fb_category_late_rate','fb_country_late_rate']].mean(axis=1)
df['signal_intensity'] = np.log1p(np.maximum(0, df[['fb_market_delay_gap','fb_shipmode_delay_gap','fb_region_delay_gap']].mean(axis=1)))
df['signal_spread'] = (df[['fb_market_late_rate','fb_region_late_rate','fb_shipmode_late_rate','fb_category_late_rate','fb_orderstatus_late_rate']] > prior).sum(axis=1)
df['interaction_amplification'] = df['signal_persistence'] * (1 + df['signal_intensity']) * (1 + df['signal_spread']/5.0)
df['risk_accumulation_score'] = 0.40*df['signal_persistence'] + 0.25*df['signal_intensity'] + 0.20*(df['signal_spread']/5.0) + 0.15*df['interaction_amplification']

base_num = ['scheduled_days','Benefit per order','Sales per customer','Order Item Discount','Order Item Discount Rate',
            'Order Item Product Price','Order Item Profit Ratio','Order Item Quantity','Sales','Order Item Total',
            'Order Profit Per Order','order_month','order_dow','order_hour','is_weekend_order','discount_to_price',
            'log_product_attention','log_category_attention']
base_cat = ['Type','Category Name','Customer Segment','Department Name','Market','Order Country','Order Region',
            'Order State','Order Status','Shipping Mode']
hist_feedback = ['fb_market_late_rate','fb_region_late_rate','fb_shipmode_late_rate','fb_category_late_rate',
                 'fb_country_late_rate','fb_orderstatus_late_rate','fb_market_delay_gap','fb_shipmode_delay_gap',
                 'fb_region_delay_gap','fb_lane_volume_7d']
escalation = ['signal_persistence','signal_intensity','signal_spread','interaction_amplification','risk_accumulation_score']
feature_sets = {
    'M1_Baseline_Operational': base_num,
    'M2_Baseline_plus_Historical_Feedback': base_num + hist_feedback,
    'M3_Baseline_plus_Escalation': base_num + escalation,
    'M4_Full_Feedback_Framework': base_num + hist_feedback + escalation,
}

n = len(df)
train_end, val_end = int(n*0.70), int(n*0.85)
train_idx, val_idx, test_idx = np.arange(0, train_end), np.arange(train_end, val_end), np.arange(val_end, n)
Xtrain, Xval, Xtest = df.iloc[train_idx], df.iloc[val_idx], df.iloc[test_idx]
y = df['shipment_failure']
ytrain, yval, ytest = y.iloc[train_idx], y.iloc[val_idx], y.iloc[test_idx]

num_pipe = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler(with_mean=False))])
cat_pipe = Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore', min_frequency=50))])

def metrics(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        'ROC_AUC': roc_auc_score(y_true, prob),
        'PR_AUC': average_precision_score(y_true, prob),
        'Accuracy': accuracy_score(y_true, pred),
        'Precision': precision_score(y_true, pred, zero_division=0),
        'Recall': recall_score(y_true, pred, zero_division=0),
        'F1': f1_score(y_true, pred, zero_division=0),
        'Brier': brier_score_loss(y_true, np.clip(prob,0,1)),
        'Threshold': threshold,
        'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp)
    }

def select_threshold_f1(y_val, prob_val):
    best_t, best_f = 0.5, -1
    for t in np.linspace(0.02, 0.98, 97):
        f = f1_score(y_val, (prob_val >= t).astype(int), zero_division=0)
        if f > best_f:
            best_t, best_f = t, f
    return float(best_t)

def select_threshold_cost(y_val, prob_val, c_fn=5, c_fp=1):
    best_t, best_cost = 0.5, float('inf')
    for t in np.linspace(0.02, 0.98, 97):
        tn, fp, fn, tp = confusion_matrix(y_val, (prob_val >= t).astype(int)).ravel()
        cost = c_fn * fn + c_fp * fp
        if cost < best_cost:
            best_t, best_cost = t, cost
    return float(best_t)

ablation_rows = []
cost_rows = []
fitted = {}
for model_name, nums in feature_sets.items():
    print('Training', model_name, flush=True)
    pre = ColumnTransformer([('num', num_pipe, nums), ('cat', cat_pipe, base_cat)], sparse_threshold=0.3)
    pipe = Pipeline([('prep', pre), ('clf', SGDClassifier(loss='log_loss', max_iter=80, tol=1e-2, class_weight='balanced', random_state=42))])
    pipe.fit(Xtrain, ytrain)
    val_prob = pipe.predict_proba(Xval)[:,1]
    test_prob = pipe.predict_proba(Xtest)[:,1]
    t_f1 = select_threshold_f1(yval, val_prob)
    row = metrics(ytest, test_prob, t_f1)
    row['Model'] = model_name
    row['ThresholdPolicy'] = 'Validation_F1_Max'
    ablation_rows.append(row)
    # Cost-sensitive thresholds, for two relevant FN-cost settings
    for cfn in [3,5,10]:
        t_cost = select_threshold_cost(yval, val_prob, c_fn=cfn, c_fp=1)
        crow = metrics(ytest, test_prob, t_cost)
        crow['Model'] = model_name
        crow['Cost_Setting'] = f'FN={cfn}, FP=1'
        crow['Total_Cost'] = cfn*crow['FN'] + crow['FP']
        crow['Cost_per_1000_shipments'] = 1000 * crow['Total_Cost'] / len(ytest)
        crow['ThresholdPolicy'] = 'Validation_Cost_Min'
        cost_rows.append(crow)
    fitted[model_name] = pipe

ablation = pd.DataFrame(ablation_rows)
ablation = ablation[['Model','ThresholdPolicy','ROC_AUC','PR_AUC','Accuracy','Precision','Recall','F1','Brier','Threshold','TN','FP','FN','TP']]
ablation.to_csv(os.path.join(OUT,'ablation_study_results.csv'), index=False)

cost_df = pd.DataFrame(cost_rows)
cost_df = cost_df[['Model','Cost_Setting','ThresholdPolicy','Total_Cost','Cost_per_1000_shipments','ROC_AUC','PR_AUC','Accuracy','Precision','Recall','F1','Threshold','TN','FP','FN','TP']]
cost_df.to_csv(os.path.join(OUT,'cost_sensitive_results.csv'), index=False)

# Summary charts
plt.figure(figsize=(9,5))
plot = ablation.sort_values('F1')
plt.barh(plot['Model'], plot['F1'])
plt.xlabel('F1 on chronological test set')
plt.title('Ablation Study: F1')
plt.tight_layout()
plt.savefig(os.path.join(OUT,'ablation_f1_comparison.png'), dpi=160)
plt.close()

plt.figure(figsize=(9,5))
plot = ablation.sort_values('Recall')
plt.barh(plot['Model'], plot['Recall'])
plt.xlabel('Recall on chronological test set')
plt.title('Ablation Study: Failure Capture')
plt.tight_layout()
plt.savefig(os.path.join(OUT,'ablation_recall_comparison.png'), dpi=160)
plt.close()

# Cost chart for FN=5,FP=1
plt.figure(figsize=(9,5))
plot = cost_df[cost_df['Cost_Setting']=='FN=5, FP=1'].sort_values('Total_Cost', ascending=False)
plt.barh(plot['Model'], plot['Cost_per_1000_shipments'])
plt.xlabel('Cost per 1,000 shipments; FN=5, FP=1')
plt.title('Cost-Sensitive Evaluation')
plt.tight_layout()
plt.savefig(os.path.join(OUT,'cost_sensitive_fn5_comparison.png'), dpi=160)
plt.close()

# Extended README section
readme_path = os.path.join(OUT,'README.md')
with open(readme_path, 'a', encoding='utf-8') as f:
    f.write('\n\n## Additional experiments added\n')
    f.write('- ablation_study_results.csv: M1 baseline, M2 historical feedback, M3 escalation-only, M4 full framework.\n')
    f.write('- cost_sensitive_results.csv: threshold selection using cost = C_FN * FN + C_FP * FP for FN costs of 3, 5, and 10.\n')
    f.write('- ablation_f1_comparison.png, ablation_recall_comparison.png, cost_sensitive_fn5_comparison.png.\n')

summary = {
    'rows': int(len(df)),
    'test_rows': int(len(ytest)),
    'ablation_results': json.loads(ablation.to_json(orient='records')),
    'cost_sensitive_results': json.loads(cost_df.to_json(orient='records'))
}
with open(os.path.join(OUT,'extended_experiment_summary.json'),'w',encoding='utf-8') as f:
    json.dump(summary, f, indent=2)

zip_path = '/mnt/data/semiconductor_framework_package.zip'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(OUT):
        for file in files:
            full = os.path.join(root,file)
            z.write(full, os.path.relpath(full, OUT))

print('\nABLATION')
print(ablation.to_string(index=False))
print('\nCOST SENSITIVE')
print(cost_df.to_string(index=False))
print('Package:', zip_path)

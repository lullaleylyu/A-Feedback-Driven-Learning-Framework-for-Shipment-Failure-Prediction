"""Outcome-availability-safe rerun script for the IEOM feedback-risk manuscript.

The core correction is that historical labels are not eligible merely because their
records started earlier. A prior record contributes outcome-based memory only after
its final outcome is observable at the focal prediction time.

DataCo rule:    outcome_available_dt (ship_dt) < focal prediction_dt (order_dt)
SMT2020 rule:   COMPDATE < focal STARTDATE
"""
from __future__ import annotations
import argparse, math, csv, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, precision_score, recall_score, f1_score, fbeta_score, accuracy_score, brier_score_loss
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import SGDClassifier
from xgboost import XGBClassifier

RANDOM_SEED = 42

# ---------------- evaluation ----------------
def select_threshold(y, p, policy="f1", c_fn=5, c_fp=1):
    grid = np.round(np.linspace(0.01, 0.99, 99), 3)
    best_t, best_score = 0.5, -1 if policy in {"f1", "f2"} else float("inf")
    for t in grid:
        pred = (p >= t).astype(int)
        if policy == "f1": score = f1_score(y, pred, zero_division=0); better = score > best_score
        elif policy == "f2": score = fbeta_score(y, pred, beta=2, zero_division=0); better = score > best_score
        else:
            tn, fp, fn, tp = confusion_matrix(y, pred).ravel(); score = c_fn * fn + c_fp * fp; better = score < best_score
        if better: best_t, best_score = float(t), score
    return best_t

def evaluate(y, p, t, c_fn=5, c_fp=1):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(ROC_AUC=roc_auc_score(y,p), PR_AUC=average_precision_score(y,p), Accuracy=accuracy_score(y,pred),
                Precision=precision_score(y,pred,zero_division=0), Recall=recall_score(y,pred,zero_division=0),
                F1=f1_score(y,pred,zero_division=0), F2=fbeta_score(y,pred,beta=2,zero_division=0),
                Brier=brier_score_loss(y,np.clip(p,0,1)), Threshold=float(t), TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp), Cost=int(c_fn*fn+c_fp*fp))

def ranking(y, p, capacities=(0.05,0.10,0.20,0.30)):
    y=np.asarray(y); p=np.asarray(p); order=np.argsort(-p); total=y.sum(); base=y.mean(); rows=[]
    for cap in capacities:
        k=int(math.ceil(cap*len(y))); sel=order[:k]; cap_events=int(y[sel].sum()); prec=cap_events/k
        rows.append(dict(ReviewCapacity=cap, TopN=k, EventsCaptured=cap_events, EventCapture=cap_events/total, Precision=prec, Lift=prec/base))
    return pd.DataFrame(rows)

# ---------------- as-of feature utilities ----------------
def ns(s): return pd.to_datetime(s).astype("int64").to_numpy()

def global_asof(pred_time, outcome_time, values, default):
    order=np.argsort(outcome_time); ht=outcome_time[order]; hv=np.asarray(values)[order]
    csum=np.cumsum(hv); cnt=np.arange(1,len(hv)+1); loc=np.searchsorted(ht, pred_time, side="left")
    out=np.full(len(pred_time), default, float); m=loc>0; out[m]=csum[loc[m]-1]/cnt[loc[m]-1]
    return out

def asof_group_mean(df, group, value, out, pred="prediction_dt", outcome="outcome_available_dt"):
    res=np.full(len(df), np.nan, float); pred_ns=ns(df[pred]); groups=df[group].astype(str).fillna("UNKNOWN").to_numpy()
    hist=df[[group,outcome,value]].dropna().copy(); hist[group]=hist[group].astype(str).fillna("UNKNOWN")
    for g, sub in hist.groupby(group, sort=False):
        idx=np.where(groups==g)[0];
        if len(idx)==0: continue
        times=ns(sub[outcome]); vals=sub[value].astype(float).to_numpy(); o=np.argsort(times); times=times[o]; vals=vals[o]
        csum=np.cumsum(vals); cnt=np.arange(1,len(vals)+1); loc=np.searchsorted(times, pred_ns[idx], side="left")
        m=loc>0; tmp=np.full(len(idx), np.nan); tmp[m]=csum[loc[m]-1]/cnt[loc[m]-1]; res[idx]=tmp
    df[out]=res; return df

def asof_group_rolling(df, group, value, out, days, pred="prediction_dt", outcome="outcome_available_dt"):
    res=np.full(len(df), np.nan, float); pred_ns=ns(df[pred]); win=int(pd.Timedelta(days=days).value); groups=df[group].astype(str).fillna("UNKNOWN").to_numpy()
    hist=df[[group,outcome,value]].dropna().copy(); hist[group]=hist[group].astype(str).fillna("UNKNOWN")
    for g, sub in hist.groupby(group, sort=False):
        idx=np.where(groups==g)[0];
        if len(idx)==0: continue
        times=ns(sub[outcome]); vals=sub[value].astype(float).to_numpy(); o=np.argsort(times); times=times[o]; vals=vals[o]
        cs=np.r_[0, np.cumsum(vals)]; right=np.searchsorted(times,pred_ns[idx],side="left"); left=np.searchsorted(times,pred_ns[idx]-win,side="left")
        cnt=right-left; tmp=np.full(len(idx), np.nan); m=cnt>0; tmp[m]=(cs[right[m]]-cs[left[m]])/cnt[m]; res[idx]=tmp
    df[out]=res; return df

# ---------------- modeling helpers ----------------
def encode(train, val, test, numeric, categorical):
    imp=SimpleImputer(strategy="median"); Xtr_num=imp.fit_transform(train[numeric]); Xv_num=imp.transform(val[numeric]); Xt_num=imp.transform(test[numeric])
    outs=[]
    for frame in (train,val,test):
        arr=[]
        for c in categorical:
            mapping={v:i for i,v in enumerate(train[c].astype(str).fillna("UNKNOWN").unique())}
            arr.append(frame[c].astype(str).fillna("UNKNOWN").map(mapping).fillna(-1).to_numpy())
        outs.append(np.vstack(arr).T if arr else np.empty((len(frame),0)))
    return np.hstack([Xtr_num,outs[0]]), np.hstack([Xv_num,outs[1]]), np.hstack([Xt_num,outs[2]])

def fit_linear(Xtr,ytr,Xv,Xt):
    model=Pipeline([("scale",StandardScaler(with_mean=False)),("clf",SGDClassifier(loss="log_loss",max_iter=700,tol=1e-3,class_weight="balanced",random_state=RANDOM_SEED))])
    model.fit(Xtr,ytr); return model.predict_proba(Xv)[:,1], model.predict_proba(Xt)[:,1]

def fit_gb(Xtr,ytr,Xv,Xt):
    neg=max(1,(ytr==0).sum()); pos=max(1,(ytr==1).sum())
    model=XGBClassifier(n_estimators=80,max_depth=4,learning_rate=0.08,subsample=0.95,colsample_bytree=0.95,tree_method="hist",eval_metric="logloss",scale_pos_weight=neg/pos,random_state=RANDOM_SEED,n_jobs=2)
    model.fit(Xtr,ytr); return model.predict_proba(Xv)[:,1], model.predict_proba(Xt)[:,1]

# Full DataCo/SMT feature builders are provided in `src/revised_feature_builders.py` in the package.
def main():
    print("This package includes regenerated outputs and the feature-building functions in src/revised_feature_builders.py.")
    print("Use those functions to rebuild as-of features, then apply the modeling helpers in this script.")

if __name__ == "__main__": main()

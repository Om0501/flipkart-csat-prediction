"""Train the final model and save it for the Streamlit app.

Usage:  python train_model.py Customer_support_data.csv
Creates: flipkart_csat_model.joblib  and  options.json
"""
import json
import sys

import joblib
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from csat_utils import CAT_FEATURES, build_pipeline, prepare_data

csv_path = sys.argv[1] if len(sys.argv) > 1 else 'Customer_support_data.csv'
X, y, df = prepare_data(csv_path)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
pipe = build_pipeline().fit(X_train, y_train)

proba = pipe.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)
scores = {'precision': precision_score(y_test, pred), 'recall': recall_score(y_test, pred),
          'f1': f1_score(y_test, pred), 'roc_auc': roc_auc_score(y_test, proba),
          'pr_auc': average_precision_score(y_test, proba)}
print({k: round(v, 3) for k, v in scores.items()})

joblib.dump(pipe, 'flipkart_csat_model.joblib')

# Dropdown choices for the app, plus the scores and the overall dissatisfaction rate
options = {c: sorted(df[c].dropna().unique().tolist()) for c in CAT_FEATURES}
options['Product_category'] = [p for p in options['Product_category'] if p != 'Unknown']
options['scores'] = {k: round(v, 3) for k, v in scores.items()}
options['base_rate'] = round(float(y.mean()), 4)
with open('options.json', 'w') as f:
    json.dump(options, f, indent=2)
print('Saved flipkart_csat_model.joblib and options.json')

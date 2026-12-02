"""Shared code for the Flipkart CSAT project: data preparation and the model pipeline."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CAT_FEATURES = ['channel_name', 'Sub-category', 'Tenure Bucket', 'Agent Shift',
                'Supervisor', 'report_weekday', 'Product_category']
SKEWED_FEATURES = ['response_time_min', 'Item_price', 'days_since_order']
OTHER_NUMERIC = ['report_hour', 'has_order_info']
FEATURES = CAT_FEATURES + SKEWED_FEATURES + OTHER_NUMERIC


class PercentileCapper(BaseEstimator, TransformerMixin):
    """Caps each column at the 1st and 99th percentile learned from the training data."""
    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features)


def prepare_data(csv_path):
    """Same cleaning steps as the notebook. Returns X (features) and y (1 = dissatisfied)."""
    df = pd.read_csv(csv_path)
    df['Issue_reported at'] = pd.to_datetime(df['Issue_reported at'], format='%d/%m/%Y %H:%M', errors='coerce')
    df['issue_responded'] = pd.to_datetime(df['issue_responded'], format='%d/%m/%Y %H:%M', errors='coerce')
    df['order_date_time'] = pd.to_datetime(df['order_date_time'], format='%d/%m/%Y %H:%M', errors='coerce')

    df['response_time_min'] = (df['issue_responded'] - df['Issue_reported at']).dt.total_seconds() / 60
    df.loc[df['response_time_min'] < 0, 'response_time_min'] = np.nan
    df['report_hour'] = df['Issue_reported at'].dt.hour
    df['report_weekday'] = df['Issue_reported at'].dt.day_name()
    df['days_since_order'] = ((df['Issue_reported at'] - df['order_date_time']).dt.total_seconds() / 86400).clip(lower=0)
    df['has_order_info'] = df['Item_price'].notna().astype(int)
    df['Product_category'] = df['Product_category'].fillna('Unknown')
    df['dissatisfied'] = (df['CSAT Score'] <= 3).astype(int)
    return df[FEATURES], df['dissatisfied'], df


def build_pipeline():
    """Pre-processing + tuned Gradient Boosting (best settings from the notebook)."""
    skewed = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('cap', PercentileCapper(0.01, 0.99)),
        ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
        ('scale', StandardScaler()),
    ])
    other = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    prep = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=30, sparse_output=False), CAT_FEATURES),
        ('num_skewed', skewed, SKEWED_FEATURES),
        ('num_other', other, OTHER_NUMERIC),
    ])
    model = HistGradientBoostingClassifier(
        class_weight='balanced', learning_rate=0.1, max_depth=8, max_leaf_nodes=31,
        min_samples_leaf=50, l2_regularization=10.0, random_state=42)
    return Pipeline([('prep', prep), ('model', model)])

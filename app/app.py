"""Streamlit demo: predict the risk of a dissatisfied customer for a Flipkart support interaction."""
import json
import sys
from pathlib import Path

import joblib
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import csat_utils
from csat_utils import FEATURES, PercentileCapper

# If the model was saved straight from the Colab notebook, the custom class was defined in __main__.
sys.modules['__main__'].PercentileCapper = PercentileCapper

HERE = Path(__file__).parent
st.set_page_config(page_title='Flipkart CSAT Risk Predictor', page_icon=':telephone_receiver:', layout='wide')


@st.cache_resource
def load_model():
    return joblib.load(HERE / 'flipkart_csat_model.joblib')


@st.cache_data
def load_options():
    with open(HERE / 'options.json') as f:
        return json.load(f)


def risk_score(model, row):
    """Model score (0-100) for one interaction. Higher = more likely to end with a dissatisfied customer."""
    return float(model.predict_proba(pd.DataFrame([row], columns=FEATURES))[0, 1]) * 100


def ordered_bar(labels, values, horizontal=False):
    """Bar chart that keeps the labels in the order given (st.bar_chart sorts them alphabetically)."""
    data = pd.DataFrame({'label': labels, 'pct': values})
    cat, num = ('label', 'pct')
    if horizontal:
        chart = alt.Chart(data).mark_bar(color='#4c72b0').encode(
            y=alt.Y('label:N', sort=labels, title=None), x=alt.X('pct:Q', title='% dissatisfied'),
            tooltip=['label', 'pct'])
    else:
        chart = alt.Chart(data).mark_bar(color='#4c72b0').encode(
            x=alt.X('label:N', sort=labels, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y('pct:Q', title='% dissatisfied'), tooltip=['label', 'pct'])
    return chart.properties(height=280)


if not (HERE / 'flipkart_csat_model.joblib').exists():
    st.error('Model file not found. Run `python train_model.py Customer_support_data.csv` first.')
    st.stop()

model = load_model()
opt = load_options()

st.title('Flipkart Customer Support: Dissatisfaction Risk Predictor')
st.caption('Project demo by Om Bamhane. Based on 85,907 support interactions (28 Jul to 31 Aug 2023). '
           'A Gradient Boosting classifier flags interactions likely to end with a dissatisfied customer (CSAT 1-3).')

tab_predict, tab_about = st.tabs(['Predict', 'About the model'])

# ------------------------------------------------------------------ Predict
with tab_predict:
    left, mid, right = st.columns([1, 1, 1.1], gap='large')

    with left:
        st.subheader('The interaction')
        channel = st.selectbox('Channel', opt['channel_name'], index=opt['channel_name'].index('Inbound'))
        default_sub = opt['Sub-category'].index('Delayed') if 'Delayed' in opt['Sub-category'] else 0
        sub = st.selectbox('Issue sub-category', opt['Sub-category'], index=default_sub)
        response = st.number_input('Response time (minutes)', min_value=0, max_value=6000, value=45, step=5,
                                   help='Minutes between the customer reporting the issue and getting a reply.')
        hour = st.slider('Hour the issue was reported', 0, 23, 14)
        weekday = st.selectbox('Day of the week',
                               ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'], index=2)

    with mid:
        st.subheader('The agent')
        tenure = st.selectbox('Agent tenure', ['On Job Training', '0-30', '31-60', '61-90', '>90'], index=4)
        shift = st.selectbox('Agent shift', opt['Agent Shift'], index=opt['Agent Shift'].index('Morning'))
        supervisor = st.selectbox('Supervisor', opt['Supervisor'])

        st.subheader('Order details')
        has_order = st.checkbox('Order details are recorded', value=False,
                                help='Only about 20% of interactions in the data have order details.')
        if has_order:
            product = st.selectbox('Product category', opt['Product_category'])
            price = st.number_input('Item price (INR)', min_value=0, max_value=100000, value=2000, step=100)
            days = st.number_input('Days since the order was placed', min_value=0, max_value=300, value=9)
        else:
            product, price, days = 'Unknown', np.nan, np.nan

    row = {'channel_name': channel, 'Sub-category': sub, 'Tenure Bucket': tenure, 'Agent Shift': shift,
           'Supervisor': supervisor, 'report_weekday': weekday, 'Product_category': product,
           'response_time_min': float(response), 'Item_price': price, 'days_since_order': days,
           'report_hour': hour, 'has_order_info': int(has_order)}

    score = risk_score(model, row)
    fast_score = risk_score(model, {**row, 'response_time_min': 5.0})

    with right:
        st.subheader('Prediction')
        st.metric('Dissatisfaction risk score', f'{score:.0f} / 100')
        st.progress(min(int(round(score)), 100))
        if score >= 50:
            st.error('**High risk.** The model flags this interaction as likely to end with a dissatisfied customer.')
        else:
            st.success('**Lower risk.** The model does not flag this interaction.')

        st.markdown('**What if the reply came within 5 minutes?**')
        st.metric('Risk score with a 5-minute reply', f'{fast_score:.0f} / 100',
                  delta=f'{fast_score - score:+.0f} points', delta_color='inverse')

        with st.expander('How to read this score'):
            st.write(
                'The score is a ranking signal, not an exact probability. The model was trained with class '
                'weights because only 17.5% of customers are dissatisfied, so scores are pushed upward. '
                'A score of 50 or more is the cut-off used when the model was tested: at that cut-off it '
                'catches about 63% of unhappy customers, and about 29% of the interactions it flags are '
                'truly unhappy (1.7 times better than picking at random).')

# ------------------------------------------------------------------ About
with tab_about:
    st.subheader('Model performance on unseen test data')
    s = opt['scores']
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric('Recall', f"{s['recall']:.2f}")
    c2.metric('Precision', f"{s['precision']:.2f}")
    c3.metric('F1', f"{s['f1']:.2f}")
    c4.metric('ROC-AUC', f"{s['roc_auc']:.2f}")
    c5.metric('PR-AUC', f"{s['pr_auc']:.2f}")
    st.caption('Positive class = dissatisfied customer. Accuracy is not shown because a model that always says '
               '"satisfied" is already 82.5% accurate while finding no unhappy customer.')

    st.subheader('What drives dissatisfaction (from the EDA)')
    g1, g2 = st.columns(2)
    with g1:
        st.markdown('**Dissatisfaction rate by response time**')
        st.altair_chart(ordered_bar(['0-5 min', '5-30 min', '30-120 min', 'Over 120 min'], [11.1, 18.1, 24.9, 30.6]),
                        width='stretch')
    with g2:
        st.markdown('**Worst and best issue types (% dissatisfied)**')
        st.altair_chart(ordered_bar(['Seller Cancelled Order', 'Installation/demo', 'Not Needed', 'Delayed', 'Return request'],
                                    [34.6, 27.7, 25.8, 23.3, 7.3], horizontal=True), width='stretch')

    st.subheader('How the model was built')
    st.markdown(
        '- **Data:** 85,907 Flipkart support interactions; handling time (99.7% empty) was dropped.\n'
        '- **Target:** dissatisfied = CSAT 1-3 (17.5% of interactions), satisfied = CSAT 4-5.\n'
        '- **Pre-processing:** median imputation, capping at the 1st/99th percentile, log transform, scaling, '
        'one-hot encoding. Everything is fitted on training data only.\n'
        '- **Left out on purpose:** customer remarks and survey date (only exist after the customer answers, '
        'so they would leak the answer), agent name and city (too many values).\n'
        '- **Model:** tuned Gradient Boosting with class weights, chosen over Logistic Regression and Random '
        'Forest (all three scored within about 0.01 F1).\n'
        '- **Most important features:** response time, then issue sub-category, then agent tenure and supervisor.')

    st.subheader('Limitations')
    st.markdown(
        '- Only five weeks of data, so seasonality is unknown.\n'
        '- Order details exist for only about 20% of rows.\n'
        '- The model finds patterns, not causes. It is an early-warning tool, not a verdict on any customer or agent.\n'
        '- Predictive power is modest (ROC-AUC 0.71): the available columns hold limited information about satisfaction.')

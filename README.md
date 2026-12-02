# Flipkart Customer Support: Predicting Customer Dissatisfaction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Om0501/flipkart-csat-prediction/blob/main/Flipkart_CSAT_Prediction.ipynb)

A machine learning classification project on 85,907 Flipkart customer support interactions. It finds what drives
unhappy customers and predicts which interactions are likely to end with a dissatisfied customer (CSAT 1-3), so
support managers can step in earlier.

![Streamlit app](images/streamlit_app.png)

## Results at a glance

- **Strongest driver: response time.** Dissatisfaction rises from **11%** when the reply comes within 5 minutes
  to **31%** when it takes more than 2 hours.
- **Second driver: issue type.** Seller-cancelled orders (35%), installation/demo (28%) and delayed orders (23%)
  are the worst. Return requests are the best (7%).
- **Final model: tuned Gradient Boosting.** It catches about **63%** of unhappy customers (recall 0.63), and about
  **29%** of the interactions it flags are truly unhappy (precision 0.29). That is about 1.7 times better than
  picking at random. F1 = 0.40, ROC-AUC = 0.71, PR-AUC = 0.35.
- **Honest caveat:** predictive power is modest. All three algorithms scored within about 0.01 F1 of each other,
  so the limit is the information in the data, not the algorithm.

## Business problem

Flipkart's support teams handle thousands of interactions through Inbound calls, Outcalls and Email. After each one
the customer rates satisfaction (CSAT) from 1 to 5. The goal is to (1) understand which channels, issue types, agents
and teams drive unhappy customers, and (2) build a model that flags risky interactions early.

The 1-5 score is grouped into **dissatisfied (1-3, 17.5% of interactions)** and **satisfied (4-5, 82.5%)**.
Because the data is imbalanced, accuracy is misleading: a model that always says "satisfied" is 82.5% accurate and
finds no unhappy customer. Models are judged on recall, precision, F1 and PR-AUC for the dissatisfied class.

## Data

85,907 interactions from 28 July to 31 August 2023, with 20 columns (channel, category, sub-category, order details,
timestamps, agent, supervisor, manager, tenure, shift, CSAT score). The CSV is not included in this repository; see
[`data/README.md`](data/README.md).

Data quality issues found and handled:

| Issue | What I did |
|---|---|
| Handling time is 99.7% empty | Dropped it |
| Order details (price, city, product) missing in about 80% of rows | Kept them, added a "has order info" flag, and state that product and price findings cover only about 20% of the data |
| About 3,100 rows (3.6%) have a reply before the report time | Treated as errors (set to missing) |
| Customer remarks missing in 66% of rows | Not used in the model (see leakage below) |

## Key findings from the analysis

The notebook has 15 charts and 3 hypothesis tests. A few highlights:

**Longer waits mean more unhappy customers**

![Response time](images/response_time.png)

**Some issue types are much worse than others**

![Sub-categories](images/subcategory.png)

**Email is worse even when replies are fast**, so email's problem is not only speed:

![Channel and response time](images/channel_heatmap.png)

Other findings: agents in On Job Training have 20.0% dissatisfaction versus 16.5% for other agents (and handle about
30% of interactions); big-ticket items such as furniture, mobiles and home appliances show about a third dissatisfied.
All three hypothesis tests (channel, response time, trainee agents) were statistically significant, but the effect
sizes for channel and tenure are small, so the notebook reports effect sizes and not only p-values.

## Approach

1. **Wrangling:** parsed dates, built response time, days since order, hour and weekday, and the target.
2. **Leakage control:** customer remarks, the remarks flag and the survey date are left out on purpose, because they
   only exist after the customer answers the survey. Agent name (1,371 values) and city (1,783 values) are left out
   because they would make the model memorise individuals.
3. **Pre-processing in one scikit-learn pipeline, fitted on training data only:** median imputation, capping at the
   1st and 99th percentile, log transform for skewed columns, standard scaling, and one-hot encoding with rare
   categories grouped.
4. **Split:** 80/20, stratified, so both parts keep the 17.5% dissatisfied share.
5. **Imbalance:** class weights, not SMOTE (most features are categories, so synthetic rows would be unrealistic).
6. **Models:** Logistic Regression, Random Forest and Gradient Boosting, each tuned with RandomizedSearchCV
   (3-fold stratified cross-validation, scored on F1 for the dissatisfied class).
7. **Explainability:** permutation importance.

## Model results (test set, dissatisfied = positive class)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.662 | 0.287 | 0.621 | 0.392 | 0.698 | 0.336 |
| Logistic Regression (tuned) | 0.662 | 0.286 | 0.620 | 0.392 | 0.698 | 0.337 |
| Random Forest | 0.815 | 0.374 | 0.078 | 0.129 | 0.672 | 0.290 |
| Random Forest (tuned) | 0.681 | 0.298 | 0.604 | 0.399 | 0.705 | 0.346 |
| Gradient Boosting | 0.670 | 0.293 | 0.625 | 0.399 | 0.705 | 0.352 |
| **Gradient Boosting (tuned)** | 0.670 | 0.293 | 0.627 | **0.400** | **0.706** | **0.354** |

The default Random Forest has high accuracy but almost zero recall: its deep trees memorised the training data and
rarely flag anyone. This is why accuracy is not used to choose a model here.

**What matters most to the model** (permutation importance):

![Feature importance](images/feature_importance.png)

Response time is by far the most important feature, then issue sub-category, then agent tenure and supervisor.

## Interactive demo and web app

- **In the notebook:** an interactive section (dropdowns and sliders) shows the risk score for any interaction.
  It also shows what the score would be with a 5-minute reply.
- **Streamlit app (`app/`):** a Predict tab and an About tab. The notebook also has cells that start the app from Colab
  and print a temporary public link (it works only while the Colab session is open).

The score is a ranking signal, not an exact probability, because the model uses class weights. A score of 50 or more
is the cut-off used in testing.

## Repository structure

| Path | Purpose |
|---|---|
| `Flipkart_CSAT_Prediction.ipynb` | Full project notebook: EDA, hypothesis tests, preprocessing, three models, explainability, demo |
| `app/app.py` | Streamlit web app |
| `app/csat_utils.py` | Data preparation and the model pipeline, shared by the app and the training script |
| `app/train_model.py` | Trains the final model and saves it |
| `app/flipkart_csat_model.joblib` | Trained model (the whole pipeline) |
| `app/options.json` | Dropdown choices and model scores used by the app |
| `app/requirements.txt` | Python packages for the app |
| `images/` | Charts used in this README |
| `data/` | Place the CSV here (not included) |

## How to run

**Notebook (easiest):** click the Colab badge at the top, upload `Customer_support_data.csv` when asked, and run all cells.

**Streamlit app on your computer:**
```
cd app
pip install -r requirements.txt
streamlit run app.py
```

**Retrain the model** (put the CSV in `data/` first):
```
cd app
python train_model.py ../data/Customer_support_data.csv
```
If you see a scikit-learn version warning, retraining rebuilds the model with your installed version.

**Deploy for free:** on share.streamlit.io choose this repository and set the main file to `app/app.py`.

## Limitations

- Only five weeks of data, so seasonality is unknown.
- Order details exist for only about 20% of rows.
- The analysis shows association, not proven cause. For example, some slow replies may be on harder issues.
- Predictive power is modest (ROC-AUC 0.71). The model is an early-warning tool, not a verdict on any customer or agent.

## Future work

Add richer features (resolution details, issue severity, agent workload, customer history), more months of data,
XGBoost or LightGBM, threshold tuning based on the real cost of a false alarm, SHAP explanations, a separate
sentiment study of customer remarks, and deployment as a managed endpoint (for example Azure Machine Learning)
with drift monitoring.

## Author

**Om Bamhane** | [GitHub](https://github.com/Om0501) | [LinkedIn](https://www.linkedin.com/in/om-bamhane-223860207/)

<!-- Add your video walkthrough link and your Streamlit app link here once you have them. -->

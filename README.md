# Bank-Credit-Risk-Prediction-Sysytem
Credit risk prediction for bank customers using SQL, feature engineering across three relational tables, and XGBoost with threshold tuning on a heavily imbalanced dataset.
# Bank GoodCredit – Credit Risk Prediction

A machine learning project that predicts which bank customers are likely to be
high-risk (`Bad_label = 1`), using demographic data, credit account history and
credit enquiry records. The goal is to support data-driven lending decisions and
reduce losses from non-performing accounts.

## Problem Statement
Financial institutions need to judge a customer's creditworthiness before
approving credit. This project builds a classification model that flags
high-risk customers from their demographics, account details, payment history
and enquiry behaviour.

## Dataset
Data was pulled from a MySQL database (`project_banking`) with three tables:

| Table | Records | Description |
|---|---|---|
| `Cust_Demographics` | 23,896 | 79 anonymised features + target `Bad_label` |
| `Cust_Account` | 186,329 | Account type, balances, past-due amounts, payment history |
| `Cust_Enquiry` | 413,188 | Credit enquiry dates, purposes and amounts |

The target is highly imbalanced: about 4.2% of customers are labelled high-risk
(1,004 of 23,896).

## Workflow
1. **Data extraction:** connected to MySQL and loaded all three tables with pandas.
2. **Data quality checks:** hidden missing values, exact duplicates (13,827 in
   enquiries, 2,401 in accounts), constant and identical columns, ID validation.
3. **Feature engineering (customer level):**
   - Parsed payment-history strings into tokens and aggregated them.
   - Converted financial and date columns, and created account-behaviour and
     active-account features.
   - Built enquiry counts, amount statistics, purpose frequencies and recency features.
4. **Merging:** combined the three tables into one customer-level dataset and
   added enquiry indicators for customers with no enquiries.
5. **Preprocessing:** stratified train–test split, a pipeline with imputation,
   scaling and encoding, and removal of redundant and high-cardinality features.
6. **Modelling:** compared Logistic Regression, Decision Tree, Random Forest,
   Extra Trees, Gradient Boosting, XGBoost, AdaBoost and LightGBM using
   Stratified 5-fold cross-validation.
7. **Optimisation:** handled imbalance with class weighting, tuned XGBoost with
   `RandomizedSearchCV`, and chose the decision threshold from Precision–Recall analysis.
8. **Evaluation and deployment:** confusion matrix, ROC and PR curves, feature
   importance, and saving the final pipeline for predictions on new data.

## Results (tuned XGBoost, held-out test set of 4,780 customers)

| Metric | Value |
|---|---|
| Accuracy | 0.81 |
| Precision (high-risk) | 0.08 |
| Recall (high-risk) | 0.32 |
| F1 Score | 0.12 |
| ROC-AUC | 0.67 |
| PR-AUC | 0.07 |

With a threshold of about 0.57, the model catches roughly a third of
high-risk customers. Because only about 4% of customers are high-risk,
precision is low. The model works best as a screening aid, not a
standalone decision-maker.

## Tech Stack
Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, SHAP, Matplotlib, MySQL

## Future Improvements
- Add richer features from payment-history trends and utilisation ratios
- Try resampling methods such as SMOTE and cost-sensitive learning
- Calibrate probabilities and add explainability reports with SHAP
- Deploy as an API or Streamlit app

## How to Run
1. Clone the repo and install dependencies: `pip install -r requirements.txt`
2. Set your database credentials as environment variables (do not hardcode them).
3. Open `BankGoodCredit.ipynb` and run the cells in order.

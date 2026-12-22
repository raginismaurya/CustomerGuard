# CustomerGuard - Customer Churn Prediction

Predicts which telecom customers are likely to leave, estimates the revenue at risk,
and suggests retention actions. Built with Python, scikit-learn and Streamlit.

## Run it (3 commands)

```bash
pip install -r requirements.txt
python train.py          # trains 3 models, saves models/churn_model.pkl + models/metrics.json
streamlit run app.py     # opens the dashboard in your browser
```

The IBM Telco dataset is already in `data/`. If it is missing, `train.py` downloads it.

## Folder structure

```
CustomerGuard/
├── data/Telco-Customer-Churn.csv
├── models/                 (created by train.py)
├── .streamlit/config.toml  (dashboard theme)
├── train.py
├── app.py
├── requirements.txt
└── README.md
```

## What the dashboard shows

- KPI cards: customers analysed, high / medium risk counts, revenue in the high-risk group, expected monthly revenue loss
- Overview: risk distribution, churn by contract and tenure, revenue by risk band, recommended retention actions
- Customers: searchable, sortable list with churn probability and a suggested action, downloadable as CSV
- What-if simulator: change a customer's details and watch the risk move
- Model performance: model comparison, confusion matrix, ROC curve, feature importance
- Sidebar: upload your own CSV, filters, adjustable risk thresholds, currency symbol

## Method notes

- 80/20 stratified train/test split. Models are compared with 5-fold cross-validation on the
  training split only; the test set is used once, for final reporting.
- Class weights are balanced, so the models favour recall (catching churners).
- Risk bands (Medium from 40%, High from 70%) are adjustable defaults. Tune them to the cost of a
  retention offer versus the revenue lost.
- A churn probability is an estimate, not a guarantee. On the sample data the model scores customers
  it was trained on, so the numbers look better than they would for new customers.

## Using your own data

Upload a CSV in the sidebar with the same columns as the Telco dataset
(`customerID` and `Churn` are optional for scoring).

## Next steps

SQL storage of predictions, Power BI report, GridSearchCV tuning, deployment on Streamlit Community Cloud.

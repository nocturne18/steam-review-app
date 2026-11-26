# What Makes a Steam Game Well-Reviewed?

Final project for Data and Programming for Analytics.

Team members: Annie Lee, [Name 2], [Name 3], [Name 4]

Live app: [paste your Streamlit URL here]

## About the project
- Question: can a Steam game's store-page information (price, genres, tags, release year, platforms, publisher size) predict whether it will be well-reviewed (80%+ positive reviews)?
- Data: Steam Games Dataset by Fronkon Games (Kaggle), 30,647 games with at least 50 reviews.
- Models: logistic regression, random forest and XGBoost, tuned with 5-fold cross-validation.
- Best model: XGBoost (test ROC-AUC 0.771, accuracy 70.9% vs. a 55.1% baseline).

## The app
- Executive Summary: findings in plain language for non-technical readers
- Descriptive Analytics: key charts with short explanations
- Model Performance: model comparison, ROC curves, confusion matrix, best hyperparameters, feature importance
- Interactive Prediction: pick a model, describe a game, and see the predicted chance of being well-reviewed

The app only loads the saved models; it does not retrain anything.

## Files
- `app.py`: the Streamlit app
- `steam_game_final.ipynb`: the full analysis notebook
- `models/`: the three trained models (`lr.pkl`, `rf.pkl`, `xgb.pkl`), the feature list and top tags
- `data/`: small summary tables used for the charts, plus `meta.json` (metrics, hyperparameters, confusion matrices)
- `requirements.txt`: package versions matching the notebook, so the saved models load correctly

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

from pathlib import Path
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from features import create_initial_offensive_df, offensive_stats_feature_engineering, plot_top_feature_importances

DATA_PATH = Path(__file__).parent / 'data' / 'weekly_team_stats_offense.csv'
MIN_TRAIN_SEASONS = 3  # walk-forward evaluation starts once 3 seasons of training data exist

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [4, 8, 12, None],
    'min_samples_leaf': [1, 5, 20],
    'class_weight': ['balanced', None],
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    scoring='accuracy',
    cv=GroupKFold(n_splits=5),
    n_jobs=-1,
)

# takes 2-3 minutes to run
if __name__ == '__main__':
    df = create_initial_offensive_df(DATA_PATH)
    offense, offensive_features = offensive_stats_feature_engineering(df)

    X = offense[offensive_features]
    y = offense['won']
    groups = offense['season']

    grid_search.fit(X, y, groups=groups)
    best_model = RandomForestClassifier(random_state=42, n_jobs=-1, **grid_search.best_params_)
    print("Best params:", grid_search.best_params_)

    # Walk-forward evaluation: each season is predicted by a model trained only on earlier seasons.
    seasons = sorted(groups.unique())
    win_prob = pd.Series(index=X.index, dtype=float)
    for season in seasons[MIN_TRAIN_SEASONS:]:
        train, test = groups < season, groups == season
        model = clone(best_model).fit(X[train], y[train])
        win_prob[test] = model.predict_proba(X[test])[:, 1]

    evaluated = win_prob.notna()
    y_eval, prob_eval = y[evaluated], win_prob[evaluated]
    preds = (prob_eval >= 0.5).astype(int)

    print(f"Walk-forward test seasons: {seasons[MIN_TRAIN_SEASONS]}-{seasons[-1]} ({evaluated.sum()} team-games)")
    print("Walk-forward accuracy:", accuracy_score(y_eval, preds))
    print("Walk-forward ROC-AUC:", roc_auc_score(y_eval, prob_eval))
    print(classification_report(y_eval, preds))

    # Uncomment the lines below if want to see top features
    # final_model = clone(best_model).fit(X, y)
    # importances = pd.Series(final_model.feature_importances_, index=offensive_features).sort_values(ascending=False)
    # plot_top_feature_importances(importances, top_n=20)

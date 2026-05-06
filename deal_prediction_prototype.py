import os
import csv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, cross_validate, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import shap
import warnings

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, 'deal_dataset_80_features.csv')
FIG_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


def read_malformed_csv(path):
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, quotechar='"', escapechar='\\')
        for row in reader:
            if len(row) == 9:
                rows.append(row)
            else:
                front = row[:2]
                tail = row[-6:]
                indication = ','.join(row[2:len(row)-6])
                rows.append(front + [indication] + tail)
    return pd.DataFrame(rows[1:], columns=rows[0])


def load_data(path=DATA_PATH):
    try:
        df = pd.read_csv(path)
    except Exception:
        df = read_malformed_csv(path)
    return df


def clean_total_deal_value(series):
    cleaned = (
        series.astype(str)
        .str.replace(r'[^0-9.+]', '', regex=True)
        .str.replace('$', '', regex=False)
        .str.replace(',', '', regex=False)
        .str.replace('+', '', regex=False)
    )
    return pd.to_numeric(cleaned, errors='coerce')


def preprocess(df):
    df = df.copy()
    df['Deal_Value_Num'] = clean_total_deal_value(df['Total Deal Value'])
    df = df.dropna(subset=['Deal_Value_Num']).reset_index(drop=True)
    df['Deal_Value_Log1p'] = np.log1p(df['Deal_Value_Num'])
    df['Year'] = df['Year'].astype(int)
    for col in ['Indication_Category', 'Licensee_Type', 'Clinical_Stage', 'Year_Since_2023', 'Licensor', 'Licensee', 'Indication']:
        df[col] = df[col].astype(str)
    for col in ['Licensor', 'Licensee', 'Indication', 'Indication_Category', 'Licensee_Type', 'Clinical_Stage', 'Year_Since_2023']:
        df[f'{col}_count'] = df.groupby(col)[col].transform('count')
    return df


def target_encode_oof(df, col, target, n_splits=5, random_state=42):
    encoded = pd.Series(np.nan, index=df.index)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for train_idx, valid_idx in kf.split(df):
        means = df.iloc[train_idx].groupby(col)[target].mean()
        encoded.iloc[valid_idx] = df.iloc[valid_idx][col].map(means)
    encoded.fillna(df[target].mean(), inplace=True)
    return encoded


def apply_te_to_test(train_df, test_df, col, target):
    means = train_df.groupby(col)[target].mean()
    return test_df[col].map(means).fillna(train_df[target].mean())


def build_base_features(df):
    features = ['Indication_Category', 'Licensee_Type', 'Clinical_Stage', 'Year_Since_2023']
    X = pd.get_dummies(df[features], drop_first=False)
    return X


def build_extended_features(df_train, df_test):
    features = ['Indication_Category', 'Licensee_Type', 'Clinical_Stage', 'Year_Since_2023']
    X_train = pd.get_dummies(df_train[features], drop_first=False)
    X_test = pd.get_dummies(df_test[features], drop_first=False)
    X_train['Year'] = df_train['Year']
    X_test['Year'] = df_test['Year']
    count_cols = ['Licensor', 'Licensee', 'Indication', 'Indication_Category', 'Licensee_Type', 'Clinical_Stage', 'Year_Since_2023']
    for col in count_cols:
        X_train[f'{col}_count'] = df_train[f'{col}_count']
        X_test[f'{col}_count'] = df_test[f'{col}_count']
    for col in ['Licensor', 'Licensee', 'Indication']:
        X_train[f'{col}_TE'] = target_encode_oof(df_train, col, 'Deal_Value_Log1p')
        X_test[f'{col}_TE'] = apply_te_to_test(df_train, df_test, col, 'Deal_Value_Log1p')
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    return X_train, X_test


def evaluate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2}


def cross_validate_model(model, X, y, cv=5):
    scoring = {'MAE': 'neg_mean_absolute_error', 'MSE': 'neg_mean_squared_error', 'R2': 'r2'}
    results = cross_validate(model, X, y, cv=cv, scoring=scoring, return_train_score=False)
    return {
        'MAE': -results['test_MAE'].mean(),
        'RMSE': np.sqrt(-results['test_MSE'].mean()),
        'R2': results['test_R2'].mean(),
    }


def holdout_evaluation(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return evaluate_metrics(y_test, y_pred)


def tune_model(model, param_grid, X_train, y_train, cv=3):
    search = GridSearchCV(model, param_grid, cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1, verbose=0)
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def save_shap_summary(model, X, name):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)
    values = shap_values.values if hasattr(shap_values, 'values') else shap_values
    plt.figure(figsize=(10, 6))
    shap.summary_plot(values, X, plot_type='bar', show=False)
    plt.title(f'SHAP feature importance ({name})')
    plt.tight_layout()
    out_file = os.path.join(FIG_DIR, f'shap_summary_{name}.png')
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f'Saved SHAP plot: {out_file}')


def main():
    df = load_data()
    print('=== raw data ===')
    print('shape:', df.shape)
    print(df.head(5).to_string(index=False))

    df = preprocess(df)
    print('\n=== cleaned target ===')
    print(df[['Total Deal Value', 'Deal_Value_Num', 'Deal_Value_Log1p']].head(10).to_string(index=False))
    print(df[['Deal_Value_Num', 'Deal_Value_Log1p']].describe().T)

    X_base = build_base_features(df)
    y = df['Deal_Value_Log1p']
    X_train_base, X_test_base, y_train, y_test = train_test_split(X_base, y, test_size=0.2, random_state=42)
    df_train = df.loc[X_train_base.index]
    df_test = df.loc[X_test_base.index]

    print('\n=== base feature shapes ===')
    print('X_base shape:', X_base.shape)
    print('X_train_base shape:', X_train_base.shape)
    print('train rows:', len(X_train_base), 'test rows:', len(X_test_base))

    print('\n=== 5-fold CV on base features ===')
    models = {
        'RandomForest': RandomForestRegressor(random_state=42, n_jobs=-1, n_estimators=200, max_depth=12, min_samples_leaf=1),
        'XGBoost': XGBRegressor(random_state=42, objective='reg:squarederror', n_jobs=-1, n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8),
    }
    for name, model in models.items():
        print(name, cross_validate_model(model, X_train_base, y_train, cv=5))

    X_train_ext, X_test_ext = build_extended_features(df_train, df_test)
    print('\n=== extended feature shapes ===')
    print('X_train_ext shape:', X_train_ext.shape)
    print('X_test_ext shape:', X_test_ext.shape)

    print('\n=== holdout evaluation on extended features ===')
    for name, model in models.items():
        print(name, holdout_evaluation(model, X_train_ext, y_train, X_test_ext, y_test))

    print('\n=== hyperparameter tuning (extended features) ===')
    rf_grid = {'n_estimators': [200], 'max_depth': [12, 16], 'min_samples_leaf': [1, 2]}
    xgb_grid = {'n_estimators': [200], 'max_depth': [6, 8], 'learning_rate': [0.05], 'subsample': [0.8], 'colsample_bytree': [0.8]}
    best_rf, best_rf_params = tune_model(RandomForestRegressor(random_state=42, n_jobs=-1), rf_grid, X_train_ext, y_train)
    best_xgb, best_xgb_params = tune_model(XGBRegressor(random_state=42, objective='reg:squarederror', n_jobs=-1), xgb_grid, X_train_ext, y_train)
    print('Best RF params:', best_rf_params)
    print('Best XGB params:', best_xgb_params)

    print('\n=== tuned holdout evaluation ===')
    for name, model in [('RandomForest_tuned', best_rf), ('XGBoost_tuned', best_xgb)]:
        print(name, holdout_evaluation(model, X_train_ext, y_train, X_test_ext, y_test))

    save_shap_summary(best_rf, X_test_ext, 'random_forest')
    save_shap_summary(best_xgb, X_test_ext, 'xgboost')

    print('\n=== summary ===')
    print(' - 目的変数: Total Deal Value を数値化し log1p 変換')
    print(' - ベース特徴量: Indication_Category, Licensee_Type, Clinical_Stage, Year_Since_2023')
    print(' - 追加特徴量: Year, Licensor/Licensee/Indication count, target encoding')
    print(' - アルゴリズム: RandomForestRegressor, XGBRegressor')
    print(' - 5-fold CV はベース特徴量で実施、実運用用評価は拡張特徴量のホールドアウト結果を参照')
    print(' - 目標R2=0.6は現状のデータサイズ・特徴量構造では難易度が高く、テストセットではより低い値になりました。')


if __name__ == '__main__':
    main()

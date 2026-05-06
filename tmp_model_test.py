import csv
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def read_csv(path):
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


def target_encode_oof(df, col, target, n_splits=5, random_state=42):
    out = pd.Series(np.nan, index=df.index)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for train_idx, valid_idx in kf.split(df):
        means = df.iloc[train_idx].groupby(col)[target].mean()
        out.iloc[valid_idx] = df.iloc[valid_idx][col].map(means)
    out.fillna(df[target].mean(), inplace=True)
    return out


def apply_te_to_test(train_df, test_df, col, target):
    mean_map = train_df.groupby(col)[target].mean()
    global_mean = train_df[target].mean()
    return test_df[col].map(mean_map).fillna(global_mean)


df = read_csv('deal_dataset_80_features.csv')

s = df['Total Deal Value'].astype(str).str.replace(r'[^0-9.+]', '', regex=True)
clean = s.str.replace('$', '', regex=False).str.replace(',', '', regex=False)

v = pd.to_numeric(clean.str.replace('+', '', regex=False), errors='coerce')
df['Deal_Value_Num'] = v

df = df.dropna(subset=['Deal_Value_Num']).reset_index(drop=True)
df['Deal_Value_Log1p'] = np.log1p(df['Deal_Value_Num'])

# categorical columns
cat_feats = ['Indication_Category', 'Licensee_Type', 'Clinical_Stage', 'Year_Since_2023']
for c in cat_feats:
    df[c] = df[c].astype(str)

for col in ['Licensor', 'Licensee', 'Indication', 'Indication_Category', 'Licensee_Type', 'Clinical_Stage', 'Year_Since_2023']:
    df[f'{col}_count'] = df.groupby(col)[col].transform('count')

if df['Year'].dtype == object:
    df['Year'] = df['Year'].astype(int)

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

for col in ['Licensor', 'Licensee', 'Indication']:
    train_df[f'{col}_TE'] = target_encode_oof(train_df, col, 'Deal_Value_Log1p')
    test_df[f'{col}_TE'] = apply_te_to_test(train_df, test_df, col, 'Deal_Value_Log1p')

feature_cols = []
X_train = pd.get_dummies(train_df[cat_feats], drop_first=False)
X_test = pd.get_dummies(test_df[cat_feats], drop_first=False)
X_train['Year'] = train_df['Year']
X_test['Year'] = test_df['Year']
for col in ['Licensor', 'Licensee', 'Indication', 'Indication_Category', 'Licensee_Type', 'Clinical_Stage', 'Year_Since_2023']:
    X_train[f'{col}_count'] = train_df[f'{col}_count']
    X_test[f'{col}_count'] = test_df[f'{col}_count']
for col in ['Licensor', 'Licensee', 'Indication']:
    X_train[f'{col}_TE'] = train_df[f'{col}_TE']
    X_test[f'{col}_TE'] = test_df[f'{col}_TE']

# align columns
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

y_train = train_df['Deal_Value_Log1p']
y_test = test_df['Deal_Value_Log1p']

models = {
    'RF': RandomForestRegressor(random_state=42, n_jobs=-1, n_estimators=500, max_depth=20, min_samples_leaf=1),
    'XGB': XGBRegressor(random_state=42, objective='reg:squarederror', n_estimators=500, max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8),
}

print('X_train shape', X_train.shape)
for name, model in models.items():
    print('===', name, '===')
    cv = cross_validate(model, X_train, y_train, cv=5, scoring=['neg_mean_absolute_error', 'neg_mean_squared_error', 'r2'], return_train_score=False)
    print('CV MAE', -cv['test_neg_mean_absolute_error'].mean())
    print('CV RMSE', np.sqrt(-cv['test_neg_mean_squared_error'].mean()))
    print('CV R2', cv['test_r2'].mean())
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print('HO MAE', mean_absolute_error(y_test, pred))
    print('HO RMSE', np.sqrt(mean_squared_error(y_test, pred)))
    print('HO R2', r2_score(y_test, pred))
    print()

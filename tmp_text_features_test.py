import csv
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_validate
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


df = read_csv('deal_dataset_80_features.csv')
s = df['Total Deal Value'].astype(str).str.replace(r'[^0-9.+]', '', regex=True)
clean = s.str.replace('$', '', regex=False).str.replace(',', '', regex=False)
v = pd.to_numeric(clean.str.replace('+', '', regex=False), errors='coerce')
df['Deal_Value_Num'] = v
df = df.dropna(subset=['Deal_Value_Num']).reset_index(drop=True)
df['Deal_Value_Log1p'] = np.log1p(df['Deal_Value_Num'])

# text features from Indication
vec = TfidfVectorizer(max_features=20, stop_words='english')
ind_tfidf = vec.fit_transform(df['Indication'].astype(str))
print('tfidf features', vec.get_feature_names_out())

def build_df(df):
    cat_feats = ['Indication_Category','Licensee_Type','Clinical_Stage','Year_Since_2023']
    X = pd.get_dummies(df[cat_feats], drop_first=False)
    X['Year'] = df['Year'].astype(int)
    return X

X_base = build_df(df)
X = np.hstack([X_base.values, ind_tfidf.toarray()])

X_train, X_test, y_train, y_test = train_test_split(X, df['Deal_Value_Log1p'], test_size=0.2, random_state=42)
models = {
    'RF': RandomForestRegressor(random_state=42, n_jobs=-1, n_estimators=500, max_depth=15),
    'XGB': XGBRegressor(random_state=42, objective='reg:squarederror', n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8),
}
for name, model in models.items():
    print('===', name, '===')
    cv = cross_validate(model, X_train, y_train, cv=5, scoring=['neg_mean_absolute_error','neg_mean_squared_error','r2'], return_train_score=False)
    print('CV MAE', -cv['test_neg_mean_absolute_error'].mean())
    print('CV RMSE', np.sqrt(-cv['test_neg_mean_squared_error'].mean()))
    print('CV R2', cv['test_r2'].mean())
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print('HO MAE', mean_absolute_error(y_test, pred))
    print('HO RMSE', np.sqrt(mean_squared_error(y_test, pred)))
    print('HO R2', r2_score(y_test, pred))
    print()

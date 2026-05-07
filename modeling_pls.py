import pandas as pd
import numpy as np
import statsmodels.api as sm
import json
import os
import re

# 1. データ読み込み
file_path = '/Users/user/dev/projects/deal-prediction/deal_dataset_80_features.csv'
df = pd.read_csv(file_path, on_bad_lines='skip', quotechar='"', skipinitialspace=True)
df.columns = df.columns.str.strip()

# 2. 前処理：より強力な数値抽出ロジック
def clean_currency_robust(value):
    if pd.isna(value):
        return np.nan
    s_val = str(value).replace('Undisclosed', '').strip()
    # 数字、小数点以外をすべて除去
    s_val = re.sub(r'[^\d.]', '', s_val)
    if s_val == '':
        return np.nan
    return float(s_val)

target_col = 'Total Deal Value'
df['Value_Numeric'] = df[target_col].apply(clean_currency_robust)

# 0以下の値（対数変換できない）やNaNを除外
df_model = df[df['Value_Numeric'] > 0].copy()

print(f"モデル学習に使用するサンプル数: {len(df_model)} / 80")

if len(df_model) < 5:
    raise ValueError("有効なデータ数が少なすぎます。CSVのカラム名や数値形式を確認してください。")

# 3. 対数変換
df_model['Log_Value'] = np.log(df_model['Value_Numeric'])

# 4. 特徴量準備
feature_cols = ['Indication_Category', 'Licensee_Type', 'Clinical_Stage', 'Year_Since_2023']

# ダミー変数化（ここで型を確実に bool -> int に変換）
X = pd.get_dummies(df_model[feature_cols], columns=['Indication_Category', 'Licensee_Type', 'Clinical_Stage'], drop_first=True)
X = X.astype(float) # statsmodelsはfloat型を好みます
X = sm.add_constant(X)

# 5. モデル構築
model = sm.OLS(df_model['Log_Value'], X).fit()

# サマリー表示
print(model.summary())

# 6. 保存処理
output_params = {
    "intercept": float(model.params['const']),
    "coefficients": model.params.drop('const').to_dict(),
    "std_error": float(np.sqrt(model.mse_resid)),
    "feature_names": X.columns.tolist()
}

output_path = os.path.join(os.path.dirname(file_path), 'model_params.json')
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(output_params, f, indent=4, ensure_ascii=False)

# 7. Next.js用の類似ディール参照用データ(JSON)も書き出し
df_model.to_json(os.path.join(os.path.dirname(file_path), 'deals_data.json'), orient='records', force_ascii=False)

print(f"\nSuccess: 設定ファイルを保存しました。")
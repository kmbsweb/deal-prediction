import csv
from pathlib import Path
from collections import Counter

path = Path('deal_dataset_80_features.csv')
rows = []
with path.open('r', encoding='utf-8') as f:
    reader = csv.reader(f, quotechar='"', escapechar='\\')
    for row in reader:
        if len(row) == 9:
            rows.append(row)
        else:
            # malformed line: merge extra Indication columns
            front = row[:2]
            tail = row[-6:]
            indication = ','.join(row[2:len(row)-6])
            rows.append(front + [indication] + tail)

print('parsed rows', len(rows))
cols = ['Licensor','Licensee','Indication','Total Deal Value','Year','Indication_Category','Licensee_Type','Clinical_Stage','Year_Since_2023']
print('header', cols)
print('first row', rows[0])

# build simple stats
for i, name in enumerate(cols):
    values = [r[i] for r in rows[1:]]
    print(name, 'unique', len(set(values)))
    if i in [0,1,2,5,6,7]:
        c = Counter(values)
        print(' top 5', c.most_common(5))

# inspect target distribution and text issues
import numpy as np
s = [r[3] for r in rows[1:]]
clean = [float(x.replace('$','').replace(',','').replace('+','')) if x not in ['Undisclosed',''] else np.nan for x in s]
print('target nan count', sum(np.isnan(clean)))
print('target stats', np.nanmean(clean), np.nanmedian(clean), np.nanmin([v for v in clean if not np.isnan(v)]), np.nanmax([v for v in clean if not np.isnan(v)]))
print('top 10 values', sorted([v for v in clean if not np.isnan(v)], reverse=True)[:10])
print('target skew', pd.Series([v for v in clean if not np.isnan(v)]).skew())

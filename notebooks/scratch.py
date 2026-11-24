import pandas as pd
from Cleaning import clean_FEA_snap_events
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

data = {'a': [1,3,3,5,5],
        'b': [1,2,3,4,5],
        'group': ['one','two','one','two','two'],}
df = pd.DataFrame(data)
df['equals'] = df['a'] + df['b']
#df['group_min_idx'] = df.groupby('group')['equals'].transform('idxmin')
idx = df.groupby('group')['equals'].idxmin()

df['group_min_idx'] = df.index.isin(idx)

#df['group_min'] = df.groupby('group')['equals'].transform('min')
print(df.head())

result = df.loc[idx, ['group', 'a', 'b']]
print(result)
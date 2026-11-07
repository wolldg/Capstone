import pandas as pd
from pathlib import Path
pd.set_option('display.max_columns', None)

BASE_DIR = Path(__file__).resolve().parent.parent
df1_path = BASE_DIR / 'data' / 'thermal_cycle_summary1.csv'

df = pd.read_csv(df1_path)

print(df)
#my_list = list(zip(flat_temps1, flat_temps2))
'''print(my_list)
for i, e in list(zip(flat_temps1, flat_temps2)):
    print(i, e)
    print (i == e)'''
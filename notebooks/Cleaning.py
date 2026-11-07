import pandas as pd
from pathlib import Path
pd.set_option('display.max_columns', None)

BASE_DIR = Path(__file__).resolve().parent.parent
df1_path = BASE_DIR / 'data' / 'thermal_cycle_summary1.csv'

df = pd.read_csv(df1_path)

sweep_summary1 = pd.read_csv(r"C:\Users\wolld\PycharmProjects\Capstone\data\0.4_to_0.51_sweep_summary.csv")
sweep_summary2 = pd.read_csv(r"C:\Users\wolld\PycharmProjects\Capstone\data\0.52_to_0.64_sweep_summary.csv")

sweep_summary = pd.concat([sweep_summary1, sweep_summary2], ignore_index=True)
print(sweep_summary)
'''print(my_list)
for i, e in list(zip(flat_temps1, flat_temps2)):
    print(i, e)
    print (i == e)'''
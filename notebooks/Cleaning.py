import pandas as pd
from pathlib import Path
from find_data import find_csv
pd.set_option('display.max_columns', None)

BASE_DIR = Path(__file__).resolve().parent.parent
df1_path = BASE_DIR / 'data' / 'thermal_cycle_summary1.csv'

df = pd.read_csv(df1_path)

def coalese_data (folder) -> pd.DataFrame:
    '''
    :param folder:
    :return:
    '''
    list_of_df = [pd.read_csv(df) for df in find_csv(folder)]
    df = pd.concat(list_of_df)
    return df


domed_data = coalese_data(r"\\MDPC\D_drive\CapstoneData\CuppedCones\dome_results")
# domed_data.to_csv(BASE_DIR / 'data' / 'dome.csv', index=False)
# sweep_summary = pd.concat([], ignore_index=True)
#print(sweep_summary)

#sweep_summary.to_csv(BASE_DIR / 'data' /'sweep_summary.csv', index=False)'''
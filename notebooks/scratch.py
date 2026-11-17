import pandas as pd
from Cleaning import clean_FEA_snap_events
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)


raw_FEA_data = pd.read_csv('../data/dome.csv')

clean_data = clean_FEA_snap_events(raw_FEA_data)
clean_data['start_rise_in'] = (clean_data['start_rise'] * 0.03937008).round(4)
fea_summary = pd.read_csv('../data/sweep_summary.csv')
clean_data['forming_in'] = fea_summary['penetration_in'].round(4)
print(fea_summary.columns)

clean_data.to_csv('../data/clean_dome.csv', index=False)
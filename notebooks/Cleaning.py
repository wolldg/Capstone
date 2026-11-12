import pandas as pd
import numpy as np
import pathlib
pd.set_option('display.max_columns', None)

repo_directory = pathlib.Path(__file__).resolve().parent.parent

######################################################## Not used. Make sure the FEA works, then show when this is used
def find_csv(folder):
    csv_files = list(pathlib.Path(folder).glob("*.csv"))

    return csv_files


def coalese_data (folder, filename_as_feature = False) -> pd.DataFrame:
    '''
    :param folder:
    :return:
    '''
    list_of_df = [pd.read_csv(df) for df in find_csv(folder)]

    count = 0
    if filename_as_feature:
        for df in list_of_df:
            file_string = str(find_csv(folder)[count])
            measurement_location = file_string.split('\\')[-1][:-4]
            df['height_mm'] = [measurement_location for _ in range(len(df))]
            count += 1

    df = pd.concat(list_of_df)
    return df
###################################################################

#df = pd.read_csv("../data/dome.csv")


def find_floats (strings:list) -> list:
    temperatures = []
    for string in strings:
        try:
            temperatures.append(float(string))
        except ValueError:
            pass
    return temperatures


def split_FEA_snap_events(item):
    if item == 'none':
        return None, None
    else:
        events = item.split(';')
        event_list0 = find_floats(events[0].split())
        event_list1 = find_floats(events[1].split())
        return event_list0[0], event_list1[0]

def clean_FEA_snap_events(df:pd.DataFrame) -> pd.DataFrame:
    df.columns = ['family', 'param', 'start_rise',
                  'flat_on_heating', 'flat_on_cooling',
                  'max_step_over_median', 'snap_events']

    df = df.drop(columns=['family', 'param', 'max_step_over_median'])
    df['start_rise'] = np.abs(df['start_rise'])
    df['snap_events'] = df['snap_events'].apply(split_FEA_snap_events)
    return df

pinn_data = coalese_data("../data_source", filename_as_feature = True)
pinn_data.to_csv("../data/pinn_data.csv", index = False)
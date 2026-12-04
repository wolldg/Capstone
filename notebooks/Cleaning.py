import pandas as pd
import numpy as np
import pathlib


pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

repo_directory = pathlib.Path(__file__).resolve().parent.parent

# Combining .csv files after producing them individually (reproduce JK_data)
########################################################
def _find_csv(folder):
    csv_files = list(pathlib.Path(folder).glob("*.csv"))

    return csv_files


def coalese_data (folder, filename_as_feature = False) -> pd.DataFrame:
    '''
    input: folder and bool "filename_as_feature"
    filename as feature is used for pinn csv concatenation

    Output: pd.DataFrame of concatenated data
    '''
    list_of_df = [pd.read_csv(df) for df in _find_csv(folder)]

    count = 0
    if filename_as_feature: # The starting height of the disk as a feature
        for df in list_of_df:
            file_string = str(_find_csv(folder)[count])
            measurement_location = file_string.split('\\')[-1][:-4]
            df['height_mm'] = [measurement_location for _ in range(len(df))]
            count += 1

    df = pd.concat(list_of_df)
    return df
###################################################################
#df = coalese_data(r'..\JK_data_source', filename_as_feature = True)
#df.to_csv(r'..\data\JK_data.csv', index = False)


###################################################################
def find_floats (strings:list) -> list:
    '''
    works with lists like ["cooling", "213.6", "C"] and appends floats by trial and error
    '''
    temperatures = []
    for string in strings:
        try:
            temperatures.append(float(string))
        except ValueError:
            pass
    return temperatures


def split_FEA_snap_events(item):
    '''
    works with strings like "heating 214.6 C; cooling 213.6 C" or "none"
    from dome.csv
    '''
    if item == 'none':
        return (0.0, 0.0)
    else:
        events = item.split(';')
        event_list0 = find_floats(events[0].split())
        event_list1 = find_floats(events[1].split())
        return event_list0[0], event_list1[0]

def clean_FEA_snap_events(df:pd.DataFrame) -> pd.DataFrame:
    '''
    Assembles pd.DataFrame features
    '''
    df.columns = ['family', 'param', 'start_rise',
                  'flat_on_heating', 'flat_on_cooling',
                  'max_step_over_median', 'snap_events']


    df['height_mm'] = np.abs(df['start_rise'])
    df['snap_events'] = df['snap_events'].apply(split_FEA_snap_events)
    df['upper_snap_C'] = df['snap_events'].str[0]
    df['lower_snap_C'] = df['snap_events'].str[1]
    df['height_in'] = (df['start_rise'] * 0.03937008).round(4)
    df['start_rise'] = df['start_rise'].abs()

    fea_summary = pd.read_csv('../data/sweep_summary.csv')
    df['forming_in'] = fea_summary['penetration_in'].round(4)
    df = df.drop(columns=['family', 'param', 'max_step_over_median',
                          'flat_on_heating', 'flat_on_cooling',
                          'snap_events', 'height_in'])

    return df


def add_boolean_snap(df) -> pd.DataFrame:
    '''
    Adds one column, booleans of the snap_event
    also drops rows where the temperature was parsed as "-"
    '''

    df['snap'] = any(isinstance(x, float) for x in df['snap_events'])

    df['flat_on_heating'] = df['flat_on_heating'].replace('-', np.nan)
    df.dropna(subset=['flat_on_heating'], inplace=True)
    return df


################################################################
df = pd.read_csv('../data/dome.csv')
clean_df = clean_FEA_snap_events(df)
clean_df.to_csv('../data/clean_dome.csv', index=False)


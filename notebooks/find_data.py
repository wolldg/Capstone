import pathlib

def find_csv(folder):
    csv_files = list(pathlib.Path(folder).glob("*.csv"))

    return csv_files
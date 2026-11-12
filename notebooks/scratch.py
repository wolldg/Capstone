import pandas as pd

length = [1,2,3,4,5,6]
measurement = 22
df = pd.DataFrame()
df['height_mm'] = [measurement for i in range(len(length))]

print(df)
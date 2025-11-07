#%%
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Oct  6 19:06:00 2024

@author: kwaynas
"""
import pandas as pd
import os
from dataclasses import dataclass

@dataclass(order=True)
class Data:
    path: str
    file: str
    cols: 'list[str] | None' = None
    
    def __init__(self, file: str, path:str , cols: 'list[str] | None' = None):
        PATH = os.getcwd()
        self.file = file
        self.fullPath = os.path.join(PATH, path)
        self.df = pd.read_parquet(os.path.join(self.fullPath, self.file),
                                  columns=cols)
        
    # @staticmethod
    # def referenceDF():
    #     return pd.DataFrame({'dt': date_rng})
    
    
year = 2016
station_num = 98646 # Create dictionary for station location, station num, station code
station_code = 'PCEB'

rs = Data(path=rf'Radiosonde/Wyoming/{year}/',
          file=f'{station_num}_{year}.parquet', cols=['dt', 'pwv', 'elev'])

sn = Data(path=rf'Synoptic/Ogimet/{year}/', file=f'{station_num}_{year}.parquet')

gnss = Data(path=r'GNSS/NGL/Parquets/', file=f'{station_code}_{year}.parquet')

nm = Data(path=r'GNSS/Namria/', file=f'{station_code}_{year}.parquet')

era = Data(path=rf'ERA5/{year}', file=f'{station_code}_{year}.parquet')
era.df = era.df.reset_index()
# era.df['dt'] = era.df['time']

#%%
# def is_integer1(num):
#     if isinstance(num, float):
#         return num.is_integer()
#     elif isinstance(num, int):
#         return True
#     else:
#         return False

# %%

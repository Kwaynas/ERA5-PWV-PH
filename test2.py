#%% Imports
import pandas as pd
from bs4 import BeautifulSoup
import numpy as np
import requests
import os
import calendar
from time import sleep
from scipy import constants
pd.options.mode.chained_assignment = None
import xarray as xr
import dask.dataframe as dd

#%% Compute PWV using ERA5 Profile xarray
R = constants.R # J/mol-K
G = constants.g # m/s^2
M_W = 18.0167/1000 # kg/mol
M_A = 28.966/1000 # kg/mol
EPSILON = M_W/M_A
RHO_W = 1000 # kg/m^3
L = 2.25E6 # J/kg
E_0 = 6.110 # hPa
T_0 = 273.15 # K
R_W = R/M_W 

def e(Td): #vapor pressure in hPa
    return E_0 * np.exp(
                        (L/R_W) * ( (1/T_0) - ( 1/(Td+273.15) ) )
                        )
def e_numerical(Td): # Fitted vapor pressure (Murray, 1967) in hPa
    """
    https://cran.r-project.org/web/packages/humidity/vignettes/humidity-measures.html
    """
    Td = Td + 273.15 # deg C to K
    a = 17.2693882
    b = 35.86
    E_0 = 6.1078
    return E_0 * np.exp( 
                        ( a * (Td - 273.16) ) / ( Td - b )
                        )

def q(e, p): #specific humidity in kg/kg
    return 1000 * ( EPSILON * e ) / ( p -  ( (1 - EPSILON) * e ) )

def pwv(q, p):
    df = pd.DataFrame()
    df['q_prime'] = (q + q.shift(-1))/2
    df['p_prime'] = (p - p.shift(-1))
    df['product'] = df['q_prime'] * df['p_prime']
    return 100_000 * df['product'].sum() / (RHO_W*G)

source = (
            '/home/kwaynas/Github/Physics Thesis'
            '/ERA5/2015/'
            '2015-full-levels.nc'
            )
ds = xr.open_dataset(source, engine='netcdf4', chunks={'time': 1})

ds_filtered = (ds.where(ds.coords['latitude'] == lat)
                .where(ds.coords['longitude'] == lon)
                )
# %%
import requests
from bs4 import BeautifulSoup

station = 'PVIG'
url = f'http://geodesy.unr.edu/NGLStationPages/stations/{station}.sta'
response = requests.get(url, verify=False)
soup = BeautifulSoup(response.text, 'html.parser')
element = soup.find('iframe')
if element:
    print(element.get_text())
# %%
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import pandas as pd
import os
stat_df = pd.read_parquet('/home/kwaynas/Github/Physics Thesis/station_info.parquet')
addresses = []
for station in stat_df['sid']:
    # Initialize Selenium WebDriver
    driver = webdriver.Firefox()
    url = f'http://geodesy.unr.edu/NGLStationPages/stations/{station}.sta'
    # Open the webpage
    driver.get(url)
    iframe = WebDriverWait(driver, 5).until(
        EC.frame_to_be_available_and_switch_to_it((By.XPATH, "//iframe[contains(@src, 'google.com/maps')]"))
    )

    # Now that you're inside the iframe, locate the element that contains the address
    # The XPath here is just an example, you'll need to inspect the page to find the correct XPath
    address_element = WebDriverWait(driver, 5).until(
        EC.presence_of_element_located((By.XPATH, "//div[@class='address']"))
    )

    # Extract the text content
    address = address_element.text
    addresses.append(address)
    print(f"Station: {station} | Address: {address}")
    driver.close()
    
addresses_strip = [address.split(' ',1)[1] if len(address.split(' ',1)) > 1\
    else 'Puerto Princesa, Palawan' for address in addresses]
stat_df['Location'] = addresses_strip

# %%
import pandas as pd
stat_df = pd.read_parquet('station_info.parquet')
stat_df['station_code'] = stat_df['sid']
stat_df = stat_df[['station_code', 'station_num', 'lat', 'lon', 'hght', 'Location']]
os.chdir('/home/kwaynas/Github/Physics Thesis')
stat_df.to_parquet('station_info.parquet')
# %%
stat_df = pd.read_parquet('station_info.parquet')
filter = stat_df['Location'].str.contains('Legazpi')
a = stat_df.station_code[filter].values[0]

# %%

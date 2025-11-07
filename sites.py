
#%%
def dms2deg(inp=''):
    '''
    Converts Degree-Minute-Second coordinate to degrees
    from ogimet station data website:
    (https://www.ogimet.com/display_stations.php?
     lang=en&tipo=AND&isyn=&oaci=&nombre=&estado=philippines&Send=Send)
    Parameters
    ----------
    inp : string, optional
        Coordinate in degree-minute-second format (ex: '09-44-24N'). The default is ''.
    Returns
    -------
    val : float
        Coordinate in degrees.
    '''
    inp = inp[:-1]
    try:
        inp_d, inp_m, inp_s = inp.split('-')
    except:
        inp_d, inp_m = inp.split('-')
        inp_s = '0'
    finally:
        print(inp_d, inp_m, inp_s)
        val = np.round(float(inp_d) + float(inp_m)/60 + float(inp_s)/3600, 4)

    return val

def sid(s):
    try:
        return int(s)
    except:
        return np.nan
#%%
import numpy as np
import requests
from bs4 import BeautifulSoup
import pandas as pd
import os
os.chdir('/home/kwaynas/Github/Physics Thesis/Synoptic/Ogimet/')
# URL of the webpage
url = "https://www.ogimet.com/display_stations.php?lang=en&tipo=AND&isyn=&oaci=&nombre=&estado=Philippines&Send=Send"
headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'
}
col_names = ['WIGOS ID',
             'WMO INDEX',
             'ICAO',
             'Name',
             'Country',
             'Latitude',
             'Longitude',
             'Altitude',
             'Established',
             'Closed']
# Send a GET request to the URL
response = requests.get(url, headers=headers, verify=False, timeout=10)

# Parse the HTML content
soup = BeautifulSoup(response.content, 'html.parser')
# Find the table containing the data
table = soup.find('table', class_='border_black')

# Extract data from the table
rows = table.find_all('tr')
data = []
for row in rows:
    cols = row.find_all('td')
    cols = [col.text.strip() for col in cols]
    data.append(cols)
# Create a DataFrame from the extracted data
df = pd.DataFrame(data[1:], columns=col_names)
df['Latitude_deg'] = df['Latitude'].apply(dms2deg)
df['Longitude_deg'] = df['Longitude'].apply(dms2deg)
df['Altitude'] = df['Altitude'].astype(int)
df['SID'] = df['WMO INDEX'].apply(sid)
df.to_parquet('Ogimet_stations.parquet')
df.head(5)

#%%
import pandas as pd
import folium
import os
os.chdir('/home/kwaynas/Github/Physics Thesis/Synoptic/Ogimet/')
df = pd.read_parquet('Ogimet_stations.parquet')
# Create a map centered around the Philippines
map_philippines = folium.Map(location=[12.8797, 121.774], zoom_start=6)

# Add markers for each coordinate
for index, row in df.iterrows():
    folium.Marker([row['Latitude_deg'], row['Longitude_deg']]).add_to(map_philippines)

# Display the map
map_philippines
#%%
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
import os
os.chdir('/home/kwaynas/Github/Physics Thesis/Synoptic/Ogimet/')
df_syn = pd.read_parquet('Ogimet_stations.parquet')
os.chdir('/home/kwaynas/Github/Physics Thesis/')
df_gnss = pd.read_parquet('station_info.parquet')
# Create a Philippine map
plt.figure(figsize=(10, 8))
map = Basemap(llcrnrlon=116, llcrnrlat=4, urcrnrlon=127, urcrnrlat=21,
              projection='merc', resolution='f')

map.drawcoastlines()
map.drawcountries()
map.fillcontinents(color='lightgray', zorder=0)

# Plot coordinates
x1, y1 = map(df_syn['Longitude_deg'][:-1].values, df_syn['Latitude_deg'][:-1].values)
x2, y2 = map(df_gnss['lon'].values, df_gnss['lat'].values)
map.scatter(x1, y1, s=30, alpha=1, marker='o', color='red', zorder=4, label='Synoptic Stations')
map.scatter(x2, y2, s=30, alpha=1, marker='^', color='blue', zorder=5, label='GNSS Stations')
map.drawparallels(range(5, 22, 2), labels=[True, False, False, True], color='gray')
map.drawmeridians(range(116, 128, 2), labels=[True, False, False, True], color='gray')

# # Add labels
# for i, txt in enumerate(df_syn.SID):
#     if txt == np.nan:
#         continue
#     else:
#         plt.text(x[i], y[i], f'{txt:}', fontsize=10, color='blue')

# plt.title('')

plt.legend(loc='upper left')
plt.figtext(x=0.27, y=0.47, s='Latitude', rotation='vertical')
plt.figtext(x=0.47, y=0.07, s='Longitude', rotation='horizontal')
plt.title('Site Comparison')
plt.savefig('SYN_VS_GNSS.png', dpi=1000)
plt.show()
#%%
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
import os
os.chdir('/home/kwaynas/Github/Physics Thesis/Synoptic/Ogimet/')
df_syn = pd.read_parquet('Ogimet_stations.parquet')
os.chdir('/home/kwaynas/Github/Physics Thesis/')
df_gnss = pd.read_parquet('station_info.parquet')
locs = ['Legaspi', 'Cebu', 'Davao']
# Create a Philippine map
plt.figure(figsize=(10, 8))
map = Basemap(llcrnrlon=116, llcrnrlat=4, urcrnrlon=127, urcrnrlat=21,
              projection='merc', resolution='f')

map.drawcoastlines()
map.drawcountries()
map.fillcontinents(color='lightgray', zorder=0)

# Plot coordinates
x1, y1 = map(df_syn['Longitude_deg'].iloc[[43, 65, 77]].values, df_syn['Latitude_deg'].iloc[[43, 65, 77]].values)
x2, y2 = map(df_gnss['lon'].iloc[[35, 48, 61]].values, df_gnss['lat'].iloc[[35, 48, 61]].values)
map.scatter(x1, y1, s=60, alpha=1, marker='o', color='red', zorder=4, label='Synoptic Stations')
map.scatter(x2, y2, s=60, alpha=1, marker='^', color='blue', zorder=5, label='GNSS Stations')
map.drawparallels(range(5, 22, 2), labels=[True, False, False, True], color='gray')
map.drawmeridians(range(116, 128, 2), labels=[True, False, False, True], color='gray')

# Add labels
for i, txt in enumerate(df_gnss['sid'].iloc[[35, 48, 61]]):
    if txt == np.nan:
        continue
    else:
        # plt.text(x1[i]+5, y1[i]+5, f'{txt:}', fontsize=12, color='black')
        plt.annotate(locs[i], xy=(x1[i]-50000, y1[i]+60000), bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1))
# plt.title('')

plt.legend(loc='upper left')
plt.figtext(x=0.27, y=0.47, s='Latitude', rotation='vertical')
plt.figtext(x=0.47, y=0.07, s='Longitude', rotation='horizontal')
plt.title('Stations Considered')
plt.savefig('SYN_VS_GNSS_considered.png', dpi=300)
plt.show()
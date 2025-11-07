# %% Imports
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 27 21:56:21 2023

@author: kwaynas
"""
import os
from scipy.stats import norm
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pygeodesy.ellipsoidalKarney import LatLon
import pygeodesy
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import seaborn as sns
os.chdir('/home/kwaynas/Github/Physics Thesis/')
ginterpolator = pygeodesy.GeoidKarney("./geoids/egm2008-5.pgm")
# sns.set(style="whitegrid")
# %% Functions


def dms2deg(inp=''):
    '''
    Sample Input:
    inp = '09-44-24N'
    from ogimet station data website:
    https://www.ogimet.com/display_stations.php?lang=en&tipo=AND&isyn=&oaci=&nombre=&estado=philippines&Send=Send
    '''
    inp_d, inp_m, inp_s = inp.split('-')
    val = np.round(float(inp_d) + float(inp_m)/60 + float(inp_s[:-1])/3600, 4)

    return val


def namria_csv2pq(STATION, YEAR):
    os.chdir('/home/kwaynas/Github/Physics Thesis/GNSS/Namria/')
    test = pd.read_csv(f'{STATION}_{YEAR}.csv', delim_whitespace=True)

    df = test.replace(0, np.nan).dropna()
    df[['year', 'doy', 'sod']] = df['dt'].str.split(':', expand=True)

    df['year'] = df['year'].astype(int)
    df['doy'] = df['doy'].astype(int)
    df['sod'] = df['sod'].astype(int)

    df['dt_new'] = (pd.to_datetime(
        (df['year']+2000).astype(str) + df['doy'].astype(str), format='%Y%j') +
        pd.to_timedelta(df['sod'], unit='s'))
    df['dt'] = df['dt_new']
    date_rng = pd.date_range(start=f'{YEAR}-01-01 00:00:00',
                             end=f'{YEAR}-12-31 23:59:59',
                             freq='1H')
    dt_ref = pd.DataFrame({'dt': date_rng})
    df = pd.merge(dt_ref, df, on='dt', how='left')
    df['sid'] = station
    df = df[['dt', 'sid', 'ztd']]
    df.to_parquet(f'{STATION}_{YEAR}.parquet')


def main_func(station, station_num, station_code, year, lat, lon, h_s):
    lat = dms2deg(lat)
    lon = dms2deg(lon)
    date_rng = pd.date_range(start=f'{year}-01-01 00:00:00',
                             end=f'{year}-12-31 23:59:59',
                             freq='12H')
    dt_ref = pd.DataFrame({'dt': date_rng})
    rs_path = rf'/home/kwaynas/Github/Physics Thesis/Radiosonde/Wyoming/{year}/'
    rs_file = f'{station_num}_{year}.parquet'
    rs_df = pd.read_parquet(os.path.join(rs_path, rs_file),
                            columns=['dt', 'pwv', 'elev'])
    sn_path = rf'/home/kwaynas/Github/Physics Thesis/Synoptic/Ogimet/{year}/'
    sn_file = f'{station_num}_{year}.parquet'
    sn_df = pd.read_parquet(os.path.join(sn_path, sn_file))
    gnss_path = r'/home/kwaynas/Github/Physics Thesis/GNSS/NGL/Parquets/'
    gnss_file = f'{station_code}_{year}.parquet'
    gnss_df = pd.read_parquet(os.path.join(gnss_path, gnss_file))
    namria_path = r'/home/kwaynas/Github/Physics Thesis/GNSS/Namria/'
    namria_csv2pq(station_code, year)
    namria_file = f'{station_code}_{year}.parquet'
    namria_df = pd.read_parquet(os.path.join(namria_path, namria_file))
    era_path = rf'/home/kwaynas/Github/Physics Thesis/ERA5/{year}'
    era_file = f'{station_code}_{year}.parquet'
    era_df = pd.read_parquet(os.path.join(era_path, era_file))
    era_df = era_df.reset_index()
    # era_df = era_df.set_index('time')
    # era_df['dt'] = era_df['time']
    rs_data = rs_df.groupby('dt').max()
    rs_data = pd.merge(dt_ref, rs_data, on='dt', how='inner')
    # Filtering outliers
    pct1 = rs_data.pwv.quantile(0.005)
    pct99 = rs_data.pwv.quantile(0.995)

    rs_data = rs_data[(rs_data.pwv > pct1) & (rs_data.pwv < pct99)]
    rs_data.reset_index(inplace=True)
    rs_data = rs_data[(rs_data.dt < pd.Timestamp(f'{year+1}-01-01'))]
    rs_data.set_index('dt', inplace=True)
    plt.scatter(rs_data.index, rs_data.pwv, facecolors='none', edgecolors='b')
    plt.title(f'{station} {year} RS-PWV')
    plt.ylabel('PWV [mm]')
    plt.ylim([10, 70])
    plt.xlim([pd.Timestamp(f'{year-1}-12-01'),
             pd.Timestamp(f'{year+1}-01-15')])
    plt.show()
    rs_data.reset_index(inplace=True)
    pct1 = gnss_df.pwv.quantile(0.001)
    pct99 = gnss_df.pwv.quantile(0.999)
    gnss_data = pd.merge(rs_data.dt, gnss_df, on='dt', how='inner')

    # gnss_data = gnss_data[(gnss_data.pwv > pct1) & (gnss_data.pwv < pct99)]
    gnss_data = gnss_data[(gnss_data.dt < pd.Timestamp(f'{year+1}-01-01'))]

    plt.scatter(gnss_data.dt, gnss_data.pwv, facecolors='none', edgecolors='b')
    plt.title(f'{station} {year} NGL-PWV')
    plt.ylabel('PWV [mm]')
    plt.ylim([10, 70])
    plt.xlim([pd.Timestamp(f'{year-1}-12-01'),
             pd.Timestamp(f'{year+1}-01-15')])
    plt.show()
    bevis_df = pd.merge(sn_df, gnss_df, on='dt', how='inner')
    N = ginterpolator(LatLon(lat, lon))
    H = (N + h_s)
    lat_rad = lat*np.pi/180
    f = (1 - (0.00266 * np.cos(2*lat_rad)) - 0.00000028*H)

    # bevis_df['zhd'] = ((0.0022768 + 0.0000015) * bevis_df['p_s']) / f
    bevis_df['zhd'] = ((0.0022768) * bevis_df['p_s']) / f * 1000

    k_1 = 0.776
    k_2 = 0.704
    k_3 = 3739.0
    rho = 1025
    R = 461.5
    M_w = 18.0152
    M_d = 28.9644
    m = M_w/M_d
    k_2p = k_2 - m*k_1
    bevis_slope = 0.72
    bevis_intercept = 70.2

    bevis_df['zwd_comp'] = bevis_df['ztd'] - bevis_df['zhd']
    bevis_df['t_m_comp'] = bevis_slope * \
        (bevis_df['t_s']+273.15) + bevis_intercept
    bevis_df['pi'] = (10**6 /
                      ((rho*R) * ((k_3/bevis_df['t_m_comp']) + k_2p)))
    bevis_df['pwv_comp'] = bevis_df['pi'] * bevis_df['zwd_comp']
    bevis_df = pd.merge(rs_data, bevis_df, on='dt', how='inner')
    pct1 = bevis_df.pwv_comp.quantile(0.001)
    pct99 = bevis_df.pwv_comp.quantile(0.999)

    bevis_data = bevis_df[(bevis_df.pwv_comp > pct1) &
                          (bevis_df.pwv_comp < pct99)]
    # bevis_data = bevis_df
    plt.scatter(bevis_data.dt, bevis_data.pwv_comp,
                facecolors='none', edgecolors='b')
    plt.title(f'{station} {year} NGL-Ogimet PWV')
    plt.ylabel('PWV [mm]')
    plt.ylim([10, 70])
    plt.xlim([pd.Timestamp(f'{year-1}-12-01'),
              pd.Timestamp(f'{year+1}-01-15')])
    plt.show()
    pct1 = era_df.tcwv.quantile(0.005)
    pct99 = era_df.tcwv.quantile(0.995)

    era_data = era_df[(era_df.tcwv > pct1) & (era_df.tcwv < pct99)]
    # era_data['dt'] = era_data.index
    era_data = pd.merge(rs_data, era_data, on='dt', how='inner')
    plt.scatter(era_data.dt, era_data.tcwv, facecolors='none', edgecolors='b')
    plt.title(f'{station} {year} ERA5-PWV')
    plt.ylabel('PWV [mm]')
    plt.ylim([10, 70])
    plt.xlim([pd.Timestamp(f'{year-1}-12-01'),
              pd.Timestamp(f'{year+1}-01-15')])
    plt.show()
    new_df = pd.merge(era_df, gnss_df, on='dt', how='inner')
    N = ginterpolator(LatLon(lat, lon))
    H = (N + h_s)
    lat_rad = lat*np.pi/180
    f = (1 - (0.00266 * np.cos(2*lat_rad)) - 0.00000028*H)

    # bevis_df['zhd'] = ((0.0022768 + 0.0000015) * bevis_df['p_s']) / f
    new_df['zhd'] = ((0.0022768) * new_df['sp']/100) / f * 1000

    k_1 = 0.776
    k_2 = 0.704
    k_3 = 3739.0
    rho = 1025
    R = 461.5
    M_w = 18.0152
    M_d = 28.9644
    m = M_w/M_d
    k_2p = k_2 - m*k_1
    bevis_slope = 0.72
    bevis_intercept = 70.2

    new_df['zwd'] = new_df['ztd'] - new_df['zhd']
    new_df['t_m'] = bevis_slope*(new_df['t2m']) + bevis_intercept
    new_df['pi'] = (10**6 /
                    ((rho*R) * ((k_3/new_df['t_m']) + k_2p)))
    new_df['pwv'] = new_df['pi'] * new_df['zwd']
    new_df = pd.merge(rs_data, new_df, on='dt', how='inner')
    pct1 = bevis_df.pwv_comp.quantile(0.001)
    pct99 = bevis_df.pwv_comp.quantile(0.999)

    new_data = new_df[(new_df.pwv_y > pct1) & (new_df.pwv_y < pct99)]
    # bevis_data = bevis_df
    plt.scatter(new_data.dt, new_data.pwv_y,
                facecolors='none', edgecolors='b')
    plt.title(f'{station} {year} NGL+ERA5-PWV')
    plt.ylabel('PWV [mm]')
    plt.ylim([10, 70])
    plt.xlim([pd.Timestamp(f'{year-1}-12-01'),
              pd.Timestamp(f'{year+1}-01-15')])
    plt.show()
    N = ginterpolator(LatLon(lat, lon))
    H = (N + h_s)
    lat_rad = lat*np.pi/180
    f = (1 - (0.00266 * np.cos(2*lat_rad)) - 0.00000028*H)

    # namria_df['zhd'] = ((0.0022768 + 0.0000015) * namria_df['p_s']) / f
    namria_df['zhd'] = ((0.0022768) * era_df['sp']/100) / f * 1000

    k_1 = 0.776
    k_2 = 0.704
    k_3 = 3739.0
    rho = 1025
    R = 461.5
    M_w = 18.0152
    M_d = 28.9644
    m = M_w/M_d
    k_2p = k_2 - m*k_1
    namria_slope = 0.72
    namria_intercept = 70.2

    namria_df['zwd_comp'] = namria_df['ztd'] - namria_df['zhd']
    namria_df['t_m_comp'] = namria_slope * \
        (era_df['t2m']) + namria_intercept
    namria_df['pi'] = (10**6 /
                       ((rho*R) * ((k_3/namria_df['t_m_comp']) + k_2p)))
    namria_df['pwv_comp'] = namria_df['pi'] * namria_df['zwd_comp']
    namria_plot = pd.merge(rs_data, namria_df, on='dt', how='inner')
    pct1 = namria_plot.pwv_comp.quantile(0.001)
    pct99 = namria_plot.pwv_comp.quantile(0.999)

    namria_era_data = namria_plot[(namria_plot.pwv_comp > pct1) &
                                  (namria_plot.pwv_comp < pct99)]
    # namria_data = namria_df
    plt.scatter(namria_era_data.dt, namria_era_data.pwv_comp,
                facecolors='none', edgecolors='b')
    plt.title(f'{station} {year} PAGeNet+ERA5-PWV')
    plt.ylabel('PWV [mm]')
    plt.ylim([10, 70])
    plt.xlim([pd.Timestamp(f'{year-1}-12-01'),
              pd.Timestamp(f'{year+1}-01-15')])
    plt.show()
    namria_sn_df = pd.merge(sn_df, namria_df, on='dt', how='inner')
    N = ginterpolator(LatLon(lat, lon))
    H = (N + h_s)
    lat_rad = lat*np.pi/180
    f = (1 - (0.00266 * np.cos(2*lat_rad)) - 0.00000028*H)

    # namria_sn_df['zhd'] = ((0.0022768 + 0.0000015) * namria_sn_df['p_s']) / f
    namria_sn_df['zhd'] = ((0.0022768) * namria_sn_df['p_s']) / f * 1000

    k_1 = 0.776
    k_2 = 0.704
    k_3 = 3739.0
    rho = 1025
    R = 461.5
    M_w = 18.0152
    M_d = 28.9644
    m = M_w/M_d
    k_2p = k_2 - m*k_1
    namria_sn_slope = 0.72
    namria_sn_intercept = 70.2

    namria_sn_df['zwd_comp'] = namria_sn_df['ztd'] - namria_sn_df['zhd']
    namria_sn_df['t_m_comp'] = (namria_sn_slope*(namria_sn_df['t_s']+273.15) +
                                namria_sn_intercept)
    namria_sn_df['pi'] = (10**6 /
                          ((rho*R) * ((k_3/namria_sn_df['t_m_comp']) + k_2p)))
    namria_sn_df['pwv_comp'] = namria_sn_df['pi'] * namria_sn_df['zwd_comp']
    namria_sn_df = pd.merge(rs_data, namria_sn_df, on='dt', how='inner')
    pct1 = namria_sn_df.pwv_comp.quantile(0.001)
    pct99 = namria_sn_df.pwv_comp.quantile(0.999)

    namria_sn_data = namria_sn_df[(namria_sn_df.pwv_comp > pct1) &
                                  (namria_sn_df.pwv_comp < pct99)]
    # namria_sn_data = namria_sn_df
    plt.scatter(namria_sn_data.dt, namria_sn_data.pwv_comp,
                facecolors='none', edgecolors='b')
    plt.title(f'{station} {year} PAGeNet+Ogimet PWV')
    plt.ylabel('PWV [mm]')
    plt.ylim([10, 70])
    plt.xlim([pd.Timestamp(f'{year-1}-12-01'),
             pd.Timestamp(f'{year+1}-01-15')])
    plt.show()

    count = 0
    results = pd.DataFrame({'RS': rs_data.pwv,
                            'PAGeNet': namria_sn_data.pwv_comp,
                            'ERA5': era_data.tcwv,
                            'PAGeNet-ERA5': namria_era_data.pwv_comp})
    r_val = results.corr()
    r2_val = r_val ** 2
    results.dropna(inplace=True)
    plt.figure(figsize=[6, 6])
    fs = 14
    for i in range(len(results.columns)):
        for j in range(len(results.columns)):
            count += 1
            if i == j:  # Histogram
                ax = plt.subplot(len(results.columns),
                                 len(results.columns), count)
                plt.hist(results.iloc[:, i],
                         # density=True,
                         color='white',
                         ec='black',
                         bins=20,
                         lw=1)
                mu, std = norm.fit(results.iloc[:, i])
                xmin, xmax = plt.xlim()
                x = np.linspace(xmin, xmax, 100)
                p = norm.pdf(x, mu, std)
                # plt.plot(x, p, 'k', linewidth=2, label='Fitted Curve')
                # sns.kdeplot(results.iloc[:, i], color='r')
                plt.xlim(20, 65)
                plt.ylim(0, 70)
                ax.tick_params(axis='both', labelsize=8)
                # ax.get_xaxis().set_ticks([])
                # ax.get_yaxis().set_ticks([])
                ax.set_ylabel('')
                ax.set_xlabel('')
                ax.grid(False)
                # ax.ticklabel_format(axis='y',
                #                     style='sci',
                #                     scilimits=(0, 0),
                #                     useMathText=True)
                if i == 0:
                    ax.set_title(results.columns[i], fontsize=fs)
                    ax.set_ylabel(results.columns[i], fontsize=fs)
            elif i < j:  # R - Value
                ax = plt.subplot(len(results.columns),
                                 len(results.columns), count)
                plt.text(0.5, 0.5,
                         f'R = {r_val.iloc[i, j]:0.4}',
                         horizontalalignment='center',
                         verticalalignment='center',
                         color='k',
                         fontsize=12)
                ax.get_xaxis().set_ticks([])
                ax.get_yaxis().set_ticks([])
                if i == 0:
                    ax.set_title(results.columns[j], fontsize=fs)
            else:  # Scatter
                x_1 = np.linspace(0, 100)
                plt.subplot(len(results.columns), len(results.columns), count)
                ax = sns.regplot(data=results,
                                 x=results.iloc[:, i],
                                 y=results.iloc[:, j],
                                 line_kws={'color': 'r',
                                           'linewidth': 1},
                                 scatter_kws={'facecolors': 'none',
                                              'edgecolors': 'k',
                                              's': 10})
                ax.tick_params(axis='both', labelsize=8)
                # ax.get_xaxis().set_ticks([])
                ax.get_yaxis().set_ticks([0, 20., 40., 60., 80.])
                ax.set_xlabel('')
                ax.set_ylabel('')
                ax.grid(False)
                plt.plot(x_1, x_1, 'b--')
                plt.xlim([20, 70])
                plt.ylim([10, 70])
                tx = ax.get_yticks()
                if j == 0:
                    ax.set_ylabel(results.columns[i], fontsize=fs)
    plt.suptitle(f'{station} {year}', fontsize=16)
    plt.savefig(('/home/kwaynas/Github/Physics Thesis/Results/'
                 f'{station} {year} matrix.png'),
                dpi=500)
    plt.show()

    # Mean Absolute Error (MAE)
    mae_values = {}
    for column in results.columns[1:]:
        mae_values[column] = mean_absolute_error(
            results['RS'], results[column])

    # Mean Bias Error (MBE)
    mbe_values = {}
    for column in results.columns[1:]:
        mbe_values[column] = np.mean(results[column] - results['RS'])

    # Root Mean Squared Error (RMSE)
    rmse_values = {}
    for column in results.columns[1:]:
        rmse_values[column] = np.sqrt(
            mean_squared_error(results['RS'], results[column]))

    # Display results
    print(f'Results for {station} {year}')
    print('MAE:')
    text = ''
    for x, y in zip(mae_values.keys(), mae_values.values()):
        text = text + f'{x}: {y:.4}\t\t'
    print(text)

    print('MBE:')
    text = ''
    for x, y in zip(mbe_values.keys(), mbe_values.values()):
        text = text + f'{x}: {y:.4}\t\t'
    print(text)

    print('RMSE:')
    text = ''
    for x, y in zip(rmse_values.keys(), rmse_values.values()):
        text = text + f'{x}: {y:.4}\t\t'
    print(text)


# %% Common data
# Cebu
station = 'Cebu'
station_num = 98646
station_code = 'PCEB'
year = 2015
lat = '10-19-00N'
lon = '123-58-59E'
h_s = 126.958


# # # Puerto Princesa
# station = 'Puerto Princesa'
# station_num = 98618
# station_code = 'PPPC'
# year = 2015
# lat = '09-44-24N'
# lon = '118-45-31E'
# h_s = 66.528


lat = dms2deg(lat)
lon = dms2deg(lon)
date_rng = pd.date_range(start=f'{year}-01-01 00:00:00',
                         end=f'{year}-12-31 23:59:59',
                         freq='12H')
dt_ref = pd.DataFrame({'dt': date_rng})

# %% Importing RS data

rs_path = rf'/home/kwaynas/Github/Physics Thesis/Radiosonde/Wyoming/{year}/'
rs_file = f'{station_num}_{year}.parquet'
rs_df = pd.read_parquet(os.path.join(rs_path, rs_file),
                        columns=['dt', 'pwv', 'elev'])

# %% Importing SN data

sn_path = rf'/home/kwaynas/Github/Physics Thesis/Synoptic/Ogimet/{year}/'
sn_file = f'{station_num}_{year}.parquet'
sn_df = pd.read_parquet(os.path.join(sn_path, sn_file))

# %% Importing GNSS data

gnss_path = r'/home/kwaynas/Github/Physics Thesis/GNSS/NGL/Parquets/'
gnss_file = f'{station_code}_{year}.parquet'
gnss_df = pd.read_parquet(os.path.join(gnss_path, gnss_file))

# %% Importing Namria data
namria_path = r'/home/kwaynas/Github/Physics Thesis/GNSS/Namria/'
namria_csv2pq(station_code, year)
namria_file = f'{station_code}_{year}.parquet'
namria_df = pd.read_parquet(os.path.join(namria_path, namria_file))

# %% Importing ERA5 data
era_path = rf'/home/kwaynas/Github/Physics Thesis/ERA5/{year}'
era_file = f'{station_code}_{year}.parquet'
era_df = pd.read_parquet(os.path.join(era_path, era_file))
era_df = era_df.reset_index()
# era_df = era_df.set_index('time')
# era_df['dt'] = era_df['time']

# %%  Importing ERA5 levels data
era_levels_path = rf'/home/kwaynas/Github/Physics Thesis/ERA5/{year}/'
era_levels_file = f'{station_code}_{year}_levels.parquet'
era_levels_df = pd.read_parquet(os.path.join(era_levels_path, era_levels_file))
era_levels_df['dt'] = pd.to_datetime(era_levels_df['dt'])

# %% RS-PWV

rs_data = rs_df.groupby('dt').max()
rs_data = pd.merge(dt_ref, rs_data, on='dt', how='inner')
pct1 = rs_data.pwv.quantile(0.005)
pct99 = rs_data.pwv.quantile(0.995)

rs_data = rs_data[(rs_data.pwv > pct1) & (rs_data.pwv < pct99)]
rs_data = rs_data[(rs_data.dt < pd.Timestamp(f'{year+1}-01-01'))]
plt.scatter(rs_data.dt, rs_data.pwv, facecolors='none', edgecolors='b')
plt.title(f'{station} {year} RS-PWV')
plt.ylabel('PWV [mm]')
plt.ylim([10, 70])
plt.xlim([pd.Timestamp(f'{year-1}-12-01'), pd.Timestamp(f'{year+1}-01-15')])
plt.show()

# %% GNSS-PWV NGL
pct1 = gnss_df.pwv.quantile(0.001)
pct99 = gnss_df.pwv.quantile(0.999)
gnss_data = pd.merge(rs_data.dt, gnss_df, on='dt', how='inner')

# gnss_data = gnss_data[(gnss_data.pwv > pct1) & (gnss_data.pwv < pct99)]
gnss_data = gnss_data[(gnss_data.dt < pd.Timestamp(f'{year+1}-01-01'))]

plt.scatter(gnss_data.dt, gnss_data.pwv, facecolors='none', edgecolors='b')
plt.title(f'{station} {year} NGL-PWV')
plt.ylabel('PWV [mm]')
plt.ylim([10, 70])
plt.xlim([pd.Timestamp(f'{year-1}-12-01'), pd.Timestamp(f'{year+1}-01-15')])
plt.show()

# %% GNSS-PWV Bevis


bevis_df = pd.merge(sn_df, gnss_df, on='dt', how='inner')
N = ginterpolator(LatLon(lat, lon))
H = (N + h_s)
lat_rad = lat*np.pi/180
f = (1 - (0.00266 * np.cos(2*lat_rad)) - 0.00000028*H)

# bevis_df['zhd'] = ((0.0022768 + 0.0000015) * bevis_df['p_s']) / f
bevis_df['zhd'] = ((0.0022768) * bevis_df['p_s']) / f * 1000

k_1 = 0.776
k_2 = 0.704
k_3 = 3739.0
rho = 1025
R = 461.5
M_w = 18.0152
M_d = 28.9644
m = M_w/M_d
k_2p = k_2 - m*k_1
bevis_slope = 0.72
bevis_intercept = 70.2

bevis_df['zwd_comp'] = bevis_df['ztd'] - bevis_df['zhd']
bevis_df['t_m_comp'] = bevis_slope*(bevis_df['t_s']+273.15) + bevis_intercept
bevis_df['pi'] = (10**6 /
                  ((rho*R) * ((k_3/bevis_df['t_m_comp']) + k_2p)))
bevis_df['pwv_comp'] = bevis_df['pi'] * bevis_df['zwd_comp']
bevis_df = pd.merge(rs_data, bevis_df, on='dt', how='inner')
pct1 = bevis_df.pwv_comp.quantile(0.001)
pct99 = bevis_df.pwv_comp.quantile(0.999)

bevis_data = bevis_df[(bevis_df.pwv_comp > pct1) & (bevis_df.pwv_comp < pct99)]
# bevis_data = bevis_df
plt.scatter(bevis_data.dt, bevis_data.pwv_comp,
            facecolors='none', edgecolors='b')
plt.title(f'{station} {year} NGL-Ogimet PWV')
plt.ylabel('PWV [mm]')
plt.ylim([10, 70])
plt.xlim([pd.Timestamp(f'{year-1}-12-01'), pd.Timestamp(f'{year+1}-01-15')])
plt.show()
# %% ERA5-PWV

pct1 = era_df['pwv'].quantile(0.005)
pct99 = era_df['pwv'].quantile(0.995)

era_data = era_df[(era_df['pwv'] > pct1) & (era_df['pwv'] < pct99)]
# era_data['dt'] = era_data.index
era_data = pd.merge(rs_data, era_data, on='dt', how='inner', suffixes=['_rs', '_era5'])
plt.scatter(era_data.dt, era_data['pwv_era5'], facecolors='none', edgecolors='b')
plt.title(f'{station} {year} ERA5-PWV')
plt.ylabel('PWV [mm]')
plt.ylim([10, 70])
plt.xlim([pd.Timestamp(f'{year-1}-12-01'), pd.Timestamp(f'{year+1}-01-15')])
plt.show()

# %% GNSS-PWV NGL ERA5

new_df = pd.merge(era_df, gnss_df, on='dt', how='inner')
N = ginterpolator(LatLon(lat, lon))
H = (N + h_s)
lat_rad = lat*np.pi/180
f = (1 - (0.00266 * np.cos(2*lat_rad)) - 0.00000028*H)

# bevis_df['zhd'] = ((0.0022768 + 0.0000015) * bevis_df['p_s']) / f
new_df['zhd'] = ((0.0022768) * new_df['p_s']/100) / f * 1000

k_1 = 0.776
k_2 = 0.704
k_3 = 3739.0
rho = 1025
R = 461.5
M_w = 18.0152
M_d = 28.9644
m = M_w/M_d
k_2p = k_2 - m*k_1
bevis_slope = 0.72
bevis_intercept = 70.2

new_df['zwd'] = new_df['ztd'] - new_df['zhd']
new_df['t_m'] = bevis_slope*(new_df['t2m']) + bevis_intercept
new_df['pi'] = (10**6 /
                ((rho*R) * ((k_3/new_df['t_m']) + k_2p)))
new_df['pwv'] = new_df['pi'] * new_df['zwd']
new_df = pd.merge(rs_data, new_df, on='dt', how='inner')
pct1 = bevis_df.pwv_comp.quantile(0.001)
pct99 = bevis_df.pwv_comp.quantile(0.999)

new_data = new_df[(new_df.pwv_y > pct1) & (new_df.pwv_y < pct99)]
# bevis_data = bevis_df
plt.scatter(new_data.dt, new_data.pwv_y,
            facecolors='none', edgecolors='b')
plt.title(f'{station} {year} NGL+ERA5-PWV')
plt.ylabel('PWV [mm]')
plt.ylim([10, 70])
plt.xlim([pd.Timestamp(f'{year-1}-12-01'), pd.Timestamp(f'{year+1}-01-15')])
plt.show()


# %% GNSS-PWV PAGeNet ERA5

N = ginterpolator(LatLon(lat, lon))
H = (N + h_s)
lat_rad = lat*np.pi/180
f = (1 - (0.00266 * np.cos(2*lat_rad)) - 0.00000028*H)

# namria_df['zhd'] = ((0.0022768 + 0.0000015) * namria_df['p_s']) / f
namria_df['zhd'] = ((0.0022768) * era_df['p_s']/100) / f * 1000

k_1 = 0.776
k_2 = 0.704
k_3 = 3739.0
rho = 1025
R = 461.5
M_w = 18.0152
M_d = 28.9644
m = M_w/M_d
k_2p = k_2 - m*k_1
namria_slope = 0.72
namria_intercept = 70.2

namria_df['zwd_comp'] = namria_df['ztd'] - namria_df['zhd']
namria_df['t_m_comp'] = namria_slope * \
    (era_df['t_s']) + namria_intercept
namria_df['pi'] = (10**6 /
                   ((rho*R) * ((k_3/namria_df['t_m_comp']) + k_2p)))
namria_df['pwv_comp'] = namria_df['pi'] * namria_df['zwd_comp']
namria_plot = pd.merge(rs_data, namria_df, on='dt', how='inner')
pct1 = namria_plot.pwv_comp.quantile(0.001)
pct99 = namria_plot.pwv_comp.quantile(0.999)

namria_era_data = namria_plot[(namria_plot.pwv_comp > pct1) &
                              (namria_plot.pwv_comp < pct99)]
# namria_data = namria_df
plt.scatter(namria_era_data.dt, namria_era_data.pwv_comp,
            facecolors='none', edgecolors='b')
plt.title(f'{station} {year} PAGeNet+ERA5-PWV')
plt.ylabel('PWV [mm]')
plt.ylim([10, 70])
plt.xlim([pd.Timestamp(f'{year-1}-12-01'), pd.Timestamp(f'{year+1}-01-15')])
plt.show()

# %% GNSS-PWV PAGeNet + Ogimet
namria_sn_df = pd.merge(sn_df, namria_df, on='dt', how='inner')
N = ginterpolator(LatLon(lat, lon))
H = (N + h_s)
lat_rad = lat*np.pi/180
f = (1 - (0.00266 * np.cos(2*lat_rad)) - 0.00000028*H)

# namria_sn_df['zhd'] = ((0.0022768 + 0.0000015) * namria_sn_df['p_s']) / f
namria_sn_df['zhd'] = ((0.0022768) * namria_sn_df['p_s']) / f * 1000

k_1 = 0.776
k_2 = 0.704
k_3 = 3739.0
rho = 1025
R = 461.5
M_w = 18.0152
M_d = 28.9644
m = M_w/M_d
k_2p = k_2 - m*k_1
namria_sn_slope = 0.72
namria_sn_intercept = 70.2

namria_sn_df['zwd_comp'] = namria_sn_df['ztd'] - namria_sn_df['zhd']
namria_sn_df['t_m_comp'] = (namria_sn_slope*(namria_sn_df['t_s']+273.15) +
                            namria_sn_intercept)
namria_sn_df['pi'] = (10**6 /
                      ((rho*R) * ((k_3/namria_sn_df['t_m_comp']) + k_2p)))
namria_sn_df['pwv_comp'] = namria_sn_df['pi'] * namria_sn_df['zwd_comp']
namria_sn_df = pd.merge(rs_data, namria_sn_df, on='dt', how='inner')
pct1 = namria_sn_df.pwv_comp.quantile(0.001)
pct99 = namria_sn_df.pwv_comp.quantile(0.999)

namria_sn_data = namria_sn_df[(namria_sn_df.pwv_comp > pct1) &
                              (namria_sn_df.pwv_comp < pct99)]
# namria_sn_data = namria_sn_df
plt.scatter(namria_sn_data.dt, namria_sn_data.pwv_comp,
            facecolors='none', edgecolors='b')
plt.title(f'{station} {year} PAGeNet+Ogimet PWV')
plt.ylabel('PWV [mm]')
plt.ylim([10, 70])
plt.xlim([pd.Timestamp(f'{year-1}-12-01'), pd.Timestamp(f'{year+1}-01-15')])
plt.show()

# %% ERA5-PWV using ERA5 Profiles

era_levels_data = pd.merge(dt_ref, era_levels_df, on='dt', how='inner')
plt.scatter(era_levels_data.dt, era_levels_data.pwv, facecolors=None, edgecolors='b')
plt.title(f'{station} {year} ERA5-PWV from Profile')
plt.ylabel('PWV [mm]')
plt.ylim([10, 70])
plt.xlim([pd.Timestamp(f'{year-1}-12-01'), pd.Timestamp(f'{year+1}-01-15')])
plt.show()

# %% Results
plt.style.use('default')
count = 0
results = pd.DataFrame({'RS': rs_data.pwv,
                        'PAGeNet': namria_sn_data.pwv_comp,
                        'ERA5': era_data.tcw,
                        'PAGeNet-ERA5': namria_era_data.pwv_comp,
                        'ERA5 PF': era_levels_data.pwv})
r_val = results.corr()
r2_val = r_val ** 2
results.dropna(inplace=True)
plt.figure(figsize=[9, 6])
fs = 14
for i in range(len(results.columns)):
    for j in range(len(results.columns)):
        count += 1
        if i == j:  # Histogram
            ax = plt.subplot(len(results.columns), len(results.columns), count)
            plt.hist(results.iloc[:, i],
                     # density=True,
                     color='white',
                     ec='black',
                     bins=20,
                     lw=1)
            mu, std = norm.fit(results.iloc[:, i])
            xmin, xmax = plt.xlim()
            x = np.linspace(xmin, xmax, 100)
            p = norm.pdf(x, mu, std)
            # plt.plot(x, p, 'k', linewidth=2, label='Fitted Curve')
            # sns.kdeplot(results.iloc[:, i], color='r')
            plt.xlim(20, 65)
            plt.ylim(0, 70)
            ax.tick_params(axis='both', labelsize=8)
            # ax.get_xaxis().set_ticks([])
            # ax.get_yaxis().set_ticks([])
            ax.set_ylabel('')
            ax.set_xlabel('')
            ax.grid(False)
            # ax.ticklabel_format(axis='y',
            #                     style='sci',
            #                     scilimits=(0, 0),
            #                     useMathText=True)
            if i == 0:
                ax.set_title(results.columns[i], fontsize=fs)
                ax.set_ylabel(results.columns[i], fontsize=fs)
        elif i < j:  # R - Value
            ax = plt.subplot(len(results.columns), len(results.columns), count)
            plt.text(0.5, 0.5,
                     f'R = {r_val.iloc[i, j]:0.4}',
                     horizontalalignment='center',
                     verticalalignment='center',
                     color='k',
                     fontsize=12)
            ax.get_xaxis().set_ticks([])
            ax.get_yaxis().set_ticks([])
            if i == 0:
                ax.set_title(results.columns[j], fontsize=fs)
        else:  # Scatter
            x_1 = np.linspace(0, 100)
            plt.subplot(len(results.columns), len(results.columns), count)
            ax = sns.regplot(data=results,
                             x=results.iloc[:, i],
                             y=results.iloc[:, j],
                             line_kws={'color': 'r',
                                       'linewidth': 1},
                             scatter_kws={'facecolors': 'none',
                                          'edgecolors': 'k',
                                          's': 10})
            ax.tick_params(axis='both', labelsize=8)
            # ax.get_xaxis().set_ticks([])
            ax.get_yaxis().set_ticks([0, 20., 40., 60., 80.])
            ax.set_xlabel('')
            ax.set_ylabel('')
            ax.grid(False)
            plt.plot(x_1, x_1, 'b--')
            plt.xlim([20, 70])
            plt.ylim([10, 70])
            tx = ax.get_yticks()
            if j == 0:
                ax.set_ylabel(results.columns[i], fontsize=fs)
plt.suptitle(f'{station} {year}', fontsize=16)
plt.savefig(('/home/kwaynas/Github/Physics Thesis/Results/'
             f'{station} {year} matrix_with_ERAprofile.png'),
            dpi=500)
plt.show()

# Mean Absolute Error (MAE)
mae_values = {}
for column in results.columns[1:]:
    mae_values[column] = mean_absolute_error(
        results['RS'], results[column])

# Mean Bias Error (MBE)
mbe_values = {}
for column in results.columns[1:]:
    mbe_values[column] = np.mean(results[column] - results['RS'])

# Root Mean Squared Error (RMSE)
rmse_values = {}
for column in results.columns[1:]:
    rmse_values[column] = np.sqrt(
        mean_squared_error(results['RS'], results[column]))

# Display results
print(f'Results for {station} {year}')
print('MAE:')
text = ''
for x, y in zip(mae_values.keys(), mae_values.values()):
    text = text + f'{x}: {y:.4}\t\t'
print(text)


print('MBE:')
text = ''
for x, y in zip(mbe_values.keys(), mbe_values.values()):
    text = text + f'{x}: {y:.4}\t\t'
print(text)

print('RMSE:')
text = ''
for x, y in zip(rmse_values.keys(), rmse_values.values()):
    text = text + f'{x}: {y:.4}\t\t'
print(text)
# %% Input

stations = ['Cebu', 'Puerto Princesa']
station_nums = [98646, 98618]
station_codes = ['PCEB', 'PPPC']
years = [2015, 2016, 2017]
lats = ['10-19-00N', '09-44-24N']
lons = ['123-58-59E', '118-45-31E']
h_s = [126.958, 66.528]
for n, station in enumerate(stations):
    for year in years:
        try:
            main_func(station,
                      station_nums[n],
                      station_codes[n],
                      year, lats[n],
                      lons[n],
                      h_s[n])
        except:
            pass


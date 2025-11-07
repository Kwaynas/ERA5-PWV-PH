#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Feb  6 19:59:51 2024

@author: kwaynas
"""
# %% Imports
import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import requests
from bs4 import BeautifulSoup
import pygeodesy
from pygeodesy.ellipsoidalKarney import LatLon
import functools as ft
from scipy.stats import norm, linregress
from sklearn.metrics import mean_absolute_error, mean_squared_error
import seaborn as sns
from matplotlib.dates import AutoDateLocator, AutoDateFormatter
from datetime import datetime, timedelta


# %% Functions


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
    inp_d, inp_m, inp_s = inp.split('-')
    val = np.round(float(inp_d) + float(inp_m)/60 + float(inp_s[:-1])/3600, 4)

    return val


def in_params(YEARS, STATION_CODE, STATION_NUM):
    '''
    Imports data from Radiosonde, Synoptic, NGL, Namria, and ERA5
    for PWV computation

    Parameters
    ----------
    YEARS : List of integers
        List of years to be investigated.
    STATION_CODE : String
        4-Letter code for GNSS station (ex: 'PCEB').
    STATION_NUM : integer
        5-digit station identifier for Radiosonde stations (98646).

    Returns
    -------
    rs_df : DataFrame object
        Contains Radiosonde data.
    sn_df : DataFrame object
        Contains Synoptic data.
    gnss_df : DataFrame object
        Contains GNSS data from NGL.
    namria_df : DataFrame object
        Contains GNSS data from PAGeNet.
    era_df : DataFrame object
        Contains ERA5 data.
    '''
    rs_df = sn_df = gnss_df = namria_df = era_df = pd.DataFrame()
    for YEAR in YEARS:
        # Inputs
        rs_path = rf'/home/kwaynas/Github/Physics Thesis/Radiosonde/Wyoming/{YEAR}/'
        sn_path = rf'/home/kwaynas/Github/Physics Thesis/Synoptic/Ogimet/{YEAR}/'
        gnss_path = r'/home/kwaynas/Github/Physics Thesis/GNSS/NGL/Parquets/'
        namria_path = r'/home/kwaynas/Github/Physics Thesis/GNSS/Namria/'
        era_path = rf'/home/kwaynas/Github/Physics Thesis/ERA5/{YEAR}'

        # Paths
        rs_file = f'{STATION_NUM}_{YEAR}.parquet'
        rs_df = pd.concat([rs_df,
                           pd.read_parquet(os.path.join(rs_path, rs_file),
                                           columns=['dt', 'pwv', 'elev'])])
        sn_file = f'{STATION_NUM}_{YEAR}.parquet'
        sn_df = pd.concat([sn_df,
                           pd.read_parquet(os.path.join(sn_path, sn_file))])
        # gnss_file = f'{STATION_CODE}_{YEAR}.parquet'
        # gnss_df = pd.concat([gnss_df, pd.read_parquet(os.path.join(gnss_path,
        #                                                            gnss_file))])
        namria_file = f'{STATION_CODE}_{YEAR}.parquet'
        namria_df = pd.concat([namria_df, pd.read_parquet(os.path.join(namria_path,
                                                                       namria_file))])
        era_file = f'{STATION_CODE}_{YEAR}.parquet'
        era_df = pd.concat(
            [era_df, pd.read_parquet(os.path.join(era_path, era_file))])
        # era_df = era_df.reset_index()
        # era_df = era_df.set_index('time')
        # era_df['dt'] = era_df['time']

    return rs_df, sn_df, gnss_df, namria_df, era_df


def rem_out(df, col='pwv', a=0.25, b=0.75, c=1.5):
    '''
    Parameters
    ----------
    df : DataFrame Object
        Contains data with outliers to remove.
    col : string, optional
        Column with outliers. The default is 'pwv'.
    a : float, optional
        1st Quartile range, 0 < a < 1. The default is 0.25.
    b : float, optional
        3rd Quartile range, 0 < b < 1. The default is 0.75.
    c : float, optional
        Determines the strength of the outliers to be removed
        (Weak:1.5, Strong:3). The default is 1.5.

    Returns
    -------
    df : DataFrame Object
        Returns the clean dataframe (outliers removed).
    '''
    pct_a = df[col].quantile(a)
    pct_b = df[col].quantile(b)
    iqr = pct_b - pct_a
    filt = c*iqr
    df = df[(df[col] > pct_a-filt) & (df[col] < pct_b+filt)]
    return df


def gnss_pwv_comp(ztd_df, met_df, ref_df, STATION_CODE):
    '''
    Parameters
    ----------
    ztd_df : DataFrame object
        Contains ZTD data.
    met_df : DataFrame object
        Contains surface meteorological parameters.
    ref_df : DataFrame object
        Contains complete datetime column to be used as reference.
    STATION_CODE : string
        4-Letter code for GNSS station (ex: 'PCEB').

    Returns
    -------
    ztd_data : DataFrame object
        Contains computed PWV (pwv_cp).
    '''
    df = pd.read_parquet(
        '/home/kwaynas/Github/Physics Thesis/station_info.parquet')
    lat = df.lat[df.sid == STATION_CODE].values[0]
    lon = df.lon[df.sid == STATION_CODE].values[0]
    h_s = df.hght[df.sid == STATION_CODE].values[0]
    ginterpolator = pygeodesy.GeoidKarney(
        "/home/kwaynas/Github/Physics Thesis/geoids/egm2008-5.pgm")
    # Constants in SI
    k_1 = 0.776
    k_2 = 0.704
    k_3 = 3739.0
    rho = 1025
    R = 461.5
    M_w = 18.0152
    M_d = 28.9644
    m = M_w/M_d
    k_2p = k_2 - m*k_1
    tm_slope = 0.72
    tm_intercept = 70.2

    ztd_df = pd.merge(met_df, ztd_df, on='dt', how='inner')
    N = ginterpolator(LatLon(lat, lon))
    H = (N + h_s)
    lat_rad = lat*np.pi/180
    f = (1 - (0.00266 * np.cos(2*lat_rad)) - 0.00000028*H)
    ztd_df['zhd'] = ((0.0022768) * ztd_df['p_s']) / f * 1000
    ztd_df['zwd_cp'] = ztd_df['ztd'] - ztd_df['zhd']
    ztd_df['t_m_cp'] = tm_slope*(ztd_df['t_s']+273.15) + tm_intercept
    ztd_df['pi'] = (10**6 /
                    ((rho*R) * ((k_3/ztd_df['t_m_cp']) + k_2p)))
    ztd_df['pwv_cp'] = ztd_df['pi'] * ztd_df['zwd_cp']
    ztd_df = pd.merge(ref_df, ztd_df, on='dt', how='inner')
    ztd_data = rem_out(ztd_df, col='pwv_cp', c=3)
    # ztd_data = ztd_df
    return ztd_data


def plot_pwv(dt, pwv, STATION, YEARS, title,
             sc_kws={'facecolors': 'none', 'edgecolors': 'k'},
             fig_size=[10, 6],
             ylim=[20, 80]):
    '''
    Parameters
    ----------

    Plots PWV vs Time

    dt : Pandas Series Object
        Column of datetime values to be used as x-axis in plot.
    pwv : Pandas Series Object
        Column of PWV values to be used as y-axis in plot.
    STATION : string
        Plain name of station/place being investigated to be used in title of plot ('Cebu').
    YEARS : list of integers
        Contains the years being investigated to be used in x-axis limits and title.
    title : string
        Contains a descriptive text for the source of the data to be used in title (ex: RS, NGL, PAGeNet, etc).
    sc_kws : dict, optional
        Contains keyword pairs for the scatterplot parameters. The default is {'facecolors':'none', 'edgecolors':'k'}.
    fig_size : list of integers, optional
        Size of the figure [length, width]. The default is [10, 6].
    ylim : list of integers, optional
        Contains the upper and lower values of the y-axis to be used in the plot. The default is [20, 80].
    '''
    plt.figure(figsize=fig_size)
    plt.scatter(dt, pwv, **sc_kws)
    if YEARS[0] == YEARS[-1]:
        plt.title(f'{STATION} {YEARS[0]} {title} PWV')
    else:
        plt.title(f'{STATION} {YEARS[0]}-{YEARS[-1]} {title} PWV')
    plt.ylabel('PWV [mm]')
    plt.ylim(ylim)
    plt.xlim([pd.Timestamp(f'{YEARS[0]-1}-12-01'),
             pd.Timestamp(f'{YEARS[-1]+1}-01-15')])
    if YEARS[0] == YEARS[-1]:
        plt.savefig(('/home/kwaynas/Github/Physics Thesis/Results/'
                     f'{STATION} {title} {YEARS[0]}.png'), dpi=500)
    else:
        plt.savefig(('/home/kwaynas/Github/Physics Thesis/Results/'
                     f'{STATION} {title} {YEARS[0]}-{YEARS[-1]}.png'), dpi=500)
    # plt.show()

def plot_all_pwv(df, STATION, YEARS, title,
             fig_size=[10, 6],
             ylim=[0, 80]):
    '''
    Parameters
    ----------

    Plots PWV vs Time

    df : Pandas Dataframe Object
        Contains the data to be plotted.
    STATION : string
        Plain name of station/place being investigated to be used in title of plot ('Cebu').
    YEARS : list of integers
        Contains the years being investigated to be used in x-axis limits and title.
    title : string
        Contains a descriptive text for the source of the data to be used in title (ex: RS, NGL, PAGeNet, etc).
    sc_kws : dict, optional
        Contains keyword pairs for the scatterplot parameters. The default is {'facecolors':'none', 'edgecolors':'k'}.
    fig_size : list of integers, optional
        Size of the figure [length, width]. The default is [10, 6].
    ylim : list of integers, optional
        Contains the upper and lower values of the y-axis to be used in the plot. The default is [20, 80].
    '''
    plt.figure(figsize=fig_size)
    plt.scatter(df.dt, df.pwv_rs,
                label='RS',
                facecolors='none',
                edgecolors='k', alpha=0.5)
    plt.scatter(df.dt, df.pwv_nmr_sn,
                label='PN&OG',
                facecolors='none',
                edgecolors='b', alpha=0.5)
    plt.scatter(df.dt, df.pwv_nmr_era,
                label='PN&ERA5',
                facecolors='none',
                edgecolors='r', alpha=0.5)
    
    # dt_ref = pd.DataFrame({'dt': date_rng})
    # df_cplt = pd.merge(dt_ref, df, on='dt', how='left')
    # plt.plot(df_cplt.dt, df_cplt.pwv_rs, 'k--', label='RS')
    
    # plt.plot(df_cplt.dt, df_cplt.pwv_nmr_sn, 'b', label='PN&OG')
    # plt.plot(df_cplt.dt, df_cplt.pwv_nmr_era, 'r', label='PN&ERA5')
    
    
    if YEARS[0] == YEARS[-1]:
        plt.title(f'{STATION} {YEARS[0]} PWV')
    else:
        plt.title(f'{STATION} {YEARS[0]}-{YEARS[-1]} PWV')
    plt.ylabel('PWV [mm]')
    plt.ylim(ylim)
    plt.xlim([pd.Timestamp(f'{YEARS[0]-1}-12-01'),
             pd.Timestamp(f'{YEARS[-1]+1}-01-15')])
    plt.legend(loc='lower right')
    if YEARS[0] == YEARS[-1]:
        plt.savefig(('/home/kwaynas/Github/Physics Thesis/Results/'
                     f'{STATION} {YEARS[0]}.png'), dpi=500)
    else:
        plt.savefig(('/home/kwaynas/Github/Physics Thesis/Results/'
                     f'{STATION} {YEARS[0]}-{YEARS[-1]}.png'), dpi=500)
    
    plt.show()

def plot_all_pwv2(df, station, fig_size=[10,8], title_fs=18, other_fs=14):
    plt.figure(figsize=fig_size)
    plt.scatter(df.dt,
                df.pwv_rs,
                edgecolors='r',
                facecolors='r',
                s=7,
                label = 'RS-PWV')
    plt.scatter(df.dt,
                df.pwv_nmr_era,
                edgecolors='g',
                facecolors='g',
                s=7,
                label = 'GNSS-ERA5-PWV')
    plt.scatter(df.dt,
                df.pwv_nmr_sn,
                edgecolors='b',
                facecolors='b',
                s=7,
                label = 'GNSS-PWV')
    plt.title(label=f'{station} PWV Comparison', size=title_fs, fontweight='bold')
    plt.ylim([0, 80])
    plt.legend(loc='lower left', fontsize=other_fs)
    # plt.xticks(ha='right')
    
    plt.xticks(fontsize=other_fs)
    plt.yticks(fontsize=other_fs)
    plt.ylabel('PWV (mm)', fontsize=other_fs)
    plt.rc('xtick', labelsize=other_fs)
    plt.rc('ytick', labelsize=other_fs)
    plt.rc('axes', labelsize=other_fs)
    plt.tight_layout()
    plt.savefig('/home/kwaynas/Github/Physics Thesis/Results/'
                f'{station} Scatter.png', dpi=500)
    plt.show()
    
def corr_mat(results, STATION, YEARS,
             fig_size=[10, 8],
             bins=30,
             hist_xlim=[20, 80],
             hist_ylim=[0, 80],
             sc_xlim=[0, 80],
             sc_ylim=[0, 80],
             other_fs=14,
             title_fs=18):
    '''
    Plots the correlation matrix and outputs MAE, MBE, RMSE in terminal

    Parameters
    ----------
    results : DataFrame object
        Contains columns of PWV from different sources to be compared.
    STATION : string
        Plain name of station/place being investigated to be used in title (ex: 'Cebu').
    YEARS : list of integers
        Contains years being investigated to be used in title.
    fig_size : list of integers, optional
        Size of the figure [length, width]. The default is [10, 8].
    bins : int, optional
        Number of bins for the histograms. The default is 30
    hist_xlim : list of integers, optional
        Contains the upper and lower values of the x-axis to be used in the histogram plot.
        The default is [20, 80].
    hist_ylim : list of integers, optional
        Contains the upper and lower values of the y-axis to be used in the histogram plot.
        The default is [0, 80].
    sc_xlim : list of integers, optional
        Contains the upper and lower values of the x-axis to be used in the scatter plot.
        The default is [20, 80].
    sc_ylim : list of integers, optional
        Contains the upper and lower values of the y-axis to be used in the scatter plot.
        The default is [20, 80].
    row_col_fs : int, optional
        Font size for the labels. The default is 14.
    title_fs : int, optional
        Font size for the title. The default is 18.

    Returns
    -------
    None.

    '''
    results = results.rename(columns={'pwv_rs': 'RS-PWV',
                                      'pwv_nmr_sn': 'GNSS-PWV',
                                      'pwv_era': 'ERA5',
                                      'pwv_nmr_era': 'GNSS-ERA5-PWV'})
    count = 0
    letters = ['a','b','c','d','e','f','g','h','i','j','k','l','m']
    r_val = results.corr()
    results.dropna(inplace=True)
    plt.figure(figsize=fig_size)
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
                         bins=bins,
                         lw=1)
                mu, std = norm.fit(results.iloc[:, i])
                xmin, xmax = plt.xlim()
                x = np.linspace(xmin, xmax, 100)
                # p = norm.pdf(x, mu, std)
                # plt.plot(x, p, 'k', linewidth=2, label='Fitted Curve')
                # sns.kdeplot(results.iloc[:, i], color='r')
                plt.xlim(hist_xlim)
                plt.ylim(hist_ylim)
                ax.tick_params(axis='both', labelsize=other_fs)
                # ax.get_xaxis().set_ticks([])
                # ax.get_yaxis().set_ticks([0, 50, 100, 150, 200])
                ax.set_ylabel('')
                ax.set_xlabel('')
                ax.grid(False)
                # ax.ticklabel_format(axis='y',
                #                     style='sci',
                #                     scilimits=(0, 0),
                #                     useMathText=True)
                if i == 0:
                    ax.set_title(results.columns[i], fontsize=other_fs)
                    ax.set_ylabel(f'{results.columns[i]}\nFrequency', fontsize=other_fs)
                else:
                    ax.set_ylabel('Frequency', fontsize=other_fs)
                ax.set_xlabel('PWV (mm)', fontsize=other_fs)
                plt.text(73, 15, f'({letters[count-1]})',
                         horizontalalignment='center',
                         verticalalignment='center',
                         color='k',
                         weight='bold',
                         fontsize=other_fs)
            elif i < j:  # R - Value
                ax = plt.subplot(len(results.columns),
                                 len(results.columns), count)
                plt.text(0.5, 0.5,
                         f'R = {r_val.iloc[i, j]:0.4}',
                         horizontalalignment='center',
                         verticalalignment='center',
                         color='k',
                         fontsize=other_fs)
                ax.get_xaxis().set_ticks([])
                ax.get_yaxis().set_ticks([])
                if i == 0:
                    ax.set_title(results.columns[j], fontsize=other_fs)
                plt.text(0.9, 0.1, f'({letters[count-1]})',
                         horizontalalignment='center',
                         verticalalignment='center',
                         color='k',
                         weight='bold',
                         fontsize=other_fs)
            else:  # Scatter
                x_1 = np.linspace(0, 100)
                plt.subplot(len(results.columns), len(results.columns), count)
                ax = plt.gca()
                ax.set_xlim(sc_xlim)
                p = sns.regplot(data=results,
                            x=results.iloc[:, j],
                            y=results.iloc[:, i],
                            line_kws={'color': 'r',
                                      'linewidth': 1},
                            scatter_kws={'facecolors': 'none',
                                         'edgecolors': 'k',
                                         's': 10, 
                                         'alpha':0.5},
                            truncate=False)
                
                (slope,
                 intercept,
                 r_value,
                 p_value,
                 std_err) = linregress(x=p.get_lines()[0].get_xdata(),
                                       y=p.get_lines()[0].get_ydata())
                if intercept < 0:
                    eqn_text = f'y = {slope:.2f}x - {np.abs(intercept):.2f}'
                else:
                    eqn_text = f'y = {slope:.2f}x + {intercept:.2f}'
                ax.get_yaxis().set_ticks([20., 40., 60., 80.])
                ax.get_xaxis().set_ticks([20., 40., 60., 80.])
                ax.tick_params(axis='both', labelsize=other_fs)
                # ax.get_xaxis().set_ticks([])
                
                ax.set_xlabel('')
                ax.set_ylabel('')
                ax.grid(False)
                plt.text(sc_xlim[0] + 3,
                         sc_ylim[1] - 10,
                         eqn_text, size=other_fs, color='r')
                plt.plot(x_1, x_1, 'b--')
                plt.xlim(sc_xlim)
                plt.ylim(sc_ylim)
                if j == 0:
                    ax.set_ylabel(f'{results.columns[i]}\nPWV (mm)', fontsize=other_fs)
                else:
                    ax.set_ylabel('PWV (mm)', fontsize=other_fs)
                ax.set_xlabel('PWV (mm)', fontsize=other_fs)    
                plt.text(73, 7, f'({letters[count-1]})',
                         horizontalalignment='center',
                         verticalalignment='center',
                         color='k',
                         weight='bold',
                         fontsize=other_fs)
    # plt.subplots_adjust(wspace=0.2)
    # plt.subplots_adjust(hspace=0.3)
    # plt.subplots_adjust(top=0.2)
    if YEARS[0] == YEARS[-1]:
        plt.suptitle(t=f'{STATION} {YEARS[0]}', fontsize=title_fs, fontweight='bold')
        plt.tight_layout(h_pad=1, w_pad=1)
        plt.savefig(('/home/kwaynas/Github/Physics Thesis/Results/'
                     f'{STATION} {YEARS[0]} matrix.png'), dpi=500)
    else:
        plt.suptitle(t=f'{STATION} {YEARS[0]} - {YEARS[-1]}', fontsize=title_fs, fontweight='bold')
        plt.tight_layout(h_pad=1, w_pad=1)
        plt.savefig(('/home/kwaynas/Github/Physics Thesis/Results/'
                     f'{STATION} {YEARS[0]}-{YEARS[-1]} matrix.png'), dpi=500)
    plt.show()

    # Mean Absolute Error (MAE)
    mae_values = {}
    for column in results.columns[1:]:
        mae_values[column] = mean_absolute_error(
            results['RS-PWV'], results[column])

    # Mean Bias Error (MBE)
    mbe_values = {}
    for column in results.columns[1:]:
        mbe_values[column] = np.mean(results[column] - results['RS-PWV'])
    mbe_values2 = np.mean(results['GNSS-ERA5-PWV'] - results['GNSS-PWV'])
    # Root Mean Squared Error (RMSE)
    rmse_values = {}
    for column in results.columns[1:]:
        rmse_values[column] = np.sqrt(
            mean_squared_error(results['RS-PWV'], results[column]))

    # Display results
    if YEARS[0] == YEARS[-1]:
        print(f'Results for {STATION} {YEARS[0]}')
    else:
        print(f'Results for {STATION} {YEARS[0]}-{YEARS[-1]}')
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
    print(f'Compe: {mbe_values2:.2f}')
    print('RMSE:')
    text = ''
    for x, y in zip(rmse_values.keys(), rmse_values.values()):
        text = text + f'{x}: {y:.4}\t\t'
    print(text)
    print('\n')

# %% Main


YEARS = [2015, 2016, 2017]
STATIONS = ['Cebu', 'Puerto Princesa', 'Albay', 'Davao']
# STATIONS = ['Davao']
STATION_NUMS = [98646, 98618, 98444, 98753]
# STATION_NUMS = [98753]
STATION_CODES = ['PCEB', 'PPPC', 'PLEG', 'PDAV']
# STATION_CODES = ['PDAV']
for i, STATION_CODE in enumerate(STATION_CODES):
    date_rng = pd.date_range(start=f'{YEARS[0]}-01-01 00:00:00',
                             end=f'{YEARS[-1]}-12-31 23:59:59',
                             freq='12H')
    dt_ref = pd.DataFrame({'dt': date_rng})
    rs_df, sn_df, ngl_df, nmr_df, era_df = in_params(YEARS,
                                                     STATION_CODE,
                                                     STATION_NUMS[i])
    # PWV
    rs_data = rs_df.groupby('dt').max().reset_index()
    rs_data = rem_out(rs_data, c=1.5)
    nmr_sn = gnss_pwv_comp(nmr_df, sn_df, dt_ref, STATION_CODE)
    nmr_era = gnss_pwv_comp(nmr_df, era_df, dt_ref, STATION_CODE)
    # ngl_sn = gnss_pwv_comp(ngl_df, sn_df, dt_ref, STATION_CODE)
    # ngl_era = gnss_pwv_comp(ngl_df, era_df, dt_ref, STATION_CODE)
    # dfs = [rs_data, nmr_sn, nmr_era, ngl_sn, ngl_era]
    dfs = [rs_data, nmr_sn, nmr_era]
    df_final = ft.reduce(
        lambda left, right: pd.merge(left, right, on='dt'), dfs)
    df_final.rename(columns={'pwv_x': 'pwv_rs',
                             'pwv_y': 'pwv_era',
                             'pwv_cp_x': 'pwv_nmr_sn',
                             'pwv_cp_y': 'pwv_nmr_era', }, inplace=True)
    # results_df = df_final[['pwv_rs', 'pwv_nmr_sn', 'pwv_era', 'pwv_nmr_era']]
    results_df = df_final[['pwv_rs', 'pwv_nmr_sn', 'pwv_nmr_era']]
    ylim = [np.floor(results_df.min().min())-5,
            np.ceil(results_df.max().max())+5]
    # plot_pwv(df_final.dt, df_final.pwv_rs, STATIONS[i], YEARS, 'RS', ylim=ylim)
    # # plot_pwv(df_final.dt, df_final.pwv_era,
    # #          STATIONS[i], YEARS, 'ERA5', ylim=ylim)
    # plot_pwv(df_final.dt, df_final.pwv_nmr_sn,
    #           STATIONS[i], YEARS, 'PAGeNet+Ogimet', ylim=ylim)
    # plot_pwv(df_final.dt, df_final.pwv_nmr_era,
    #           STATIONS[i], YEARS, 'PAGeNet+ERA5', ylim=ylim)

    bins = 30
    lims = [max(np.histogram(results_df[col], bins=bins)[0])
            for col in results_df]
    plot_all_pwv2(df_final,
                  STATIONS[i],
                  fig_size=[13,9],
                  title_fs=18,
                  other_fs=16)
    corr_mat(results_df,
              STATIONS[i],
              YEARS,
              fig_size=[13,9],
              bins=bins,
              hist_xlim=[0, 80],
              hist_ylim=[0, 160],
              title_fs=18, other_fs=16)

 # %% P_s Test
YEARS = [2015, 2016, 2017]
STATIONS = ['Cebu', 'Puerto Princesa', 'Albay', 'Davao']
STATION_NUMS = [98646, 98618, 98444, 98753]
STATION_CODES = ['PCEB', 'PPPC', 'PLEG', 'PDAV']
for i, STATION_CODE in enumerate(STATION_CODES):
    date_rng = pd.date_range(start=f'{YEARS[0]}-01-01 00:00:00',
                             end=f'{YEARS[-1]}-12-31 23:59:59',
                             freq='12H')
    dt_ref = pd.DataFrame({'dt': date_rng})
    rs_df, sn_df, ngl_df, nmr_df, era_df = in_params(YEARS,
                                                     STATION_CODE,
                                                     STATION_NUMS[i])
    # PWV
    rs_data = rs_df.groupby('dt').max().reset_index()
    rs_data = rem_out(rs_data, c=1.5)

    sn_df = rem_out(sn_df, col='p_s')
    # Inner join
    p_df = pd.merge(sn_df[['dt', 'p_s']], era_df[['dt', 'p_s']],
                    how='inner', on='dt', suffixes=['_sn', '_era'])
    p_df['diff'] = p_df.p_s_sn - p_df.p_s_era
    fig, ax = plt.subplots()
    ax.plot(p_df.dt, p_df.p_s_sn, 'k--', label='Ogimet')
    ax.plot(p_df.dt, p_df.p_s_era, 'r', label='ERA5')
    locator = AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    formatter = AutoDateFormatter(locator)
    ax.xaxis.set_major_formatter(formatter)
    plt.xticks(rotation=45, ha='right')
    plt.title(f'{STATIONS[i]} Surface Pressure')
    plt.ylabel('Pressure [hPa]')
    plt.legend()
    plt.tight_layout()
    plt.savefig(('/home/kwaynas/Github/Physics Thesis/Results/'
                 f'{STATIONS[i]} Surface Pressure'), dpi=500)
    plt.show()

    fig, ax = plt.subplots()
    ax.plot(p_df.dt, p_df['diff'], 'k')
    locator = AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    formatter = AutoDateFormatter(locator)
    ax.xaxis.set_major_formatter(formatter)
    plt.xticks(rotation=45, ha='right')
    plt.title(f'{STATIONS[i]} Pressure Difference')
    plt.ylabel('ΔPressure [hPa]')
    plt.tight_layout()
    plt.savefig(('/home/kwaynas/Github/Physics Thesis/Results/'
                 f'{STATIONS[i]} P_s Difference.png'), dpi=500)
    plt.show()

    # Mean Absolute Error (MAE)
    mae = mean_absolute_error(p_df.p_s_sn, p_df.p_s_era)

    # Mean Bias Error (MBE)
    mbe = (p_df.p_s_sn - p_df.p_s_era).mean()

    # Root Mean Squared Error (RMSE)
    rmse = np.sqrt(mean_squared_error(p_df.p_s_sn, p_df.p_s_era))
    print('Pressure Analysis:')
    print(f'{STATIONS[i]}:')
    print(f'\tmin = {p_df["diff"].min():0.02f},'
          f'\tmax = {p_df["diff"].max():0.02f}')
    print(f'\tMAE = {mae:0.02f},\tMBE = {mbe:0.02f},\tRMSE = {rmse:0.02f}')

#%%
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
# plt.scatter(p_df.p_s_sn, p_df.p_s_era)
sns.regplot(x=p_df.p_s_sn,
            y=p_df.p_s_era,
            line_kws={'color': 'r',
                      'linewidth': 1},
            scatter_kws={'facecolors': 'none',
                         'edgecolors': 'k',
                         's': 10},
            truncate=False)

model = LinearRegression()
model.fit(p_df.p_s_sn, p_df.p_s_era)
coefficients = model.coef_
intercept = model.intercept_
# print(f'y = {coefficients}')
# %% T_s Test
YEARS = [2015, 2016, 2017]
STATIONS = ['Cebu', 'Puerto Princesa', 'Albay', 'Davao']
STATION_NUMS = [98646, 98618, 98444, 98753]
STATION_CODES = ['PCEB', 'PPPC', 'PLEG', 'PDAV']
for i, STATION_CODE in enumerate(STATION_CODES):
    date_rng = pd.date_range(start=f'{YEARS[0]}-01-01 00:00:00',
                             end=f'{YEARS[-1]}-12-31 23:59:59',
                             freq='12H')
    dt_ref = pd.DataFrame({'dt': date_rng})
    rs_df, sn_df, ngl_df, nmr_df, era_df = in_params(YEARS,
                                                     STATION_CODE,
                                                     STATION_NUMS[i])
    # PWV
    rs_data = rs_df.groupby('dt').max().reset_index()
    rs_data = rem_out(rs_data, c=1.5)

    sn_df = rem_out(sn_df, col='t_s')
    # Inner join
    t_df = pd.merge(sn_df[['dt', 't_s']], era_df[['dt', 't_s']],
                    how='inner', on='dt', suffixes=['_sn', '_era'])
    t_df['diff'] = t_df.t_s_sn - t_df.t_s_era
    fig, ax = plt.subplots()
    ax.plot(t_df.dt, t_df.t_s_sn, 'k--', label='Ogimet')
    ax.plot(t_df.dt, t_df.t_s_era, 'r', label='ERA5')
    locator = AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    formatter = AutoDateFormatter(locator)
    ax.xaxis.set_major_formatter(formatter)
    plt.xticks(rotation=45, ha='right')
    plt.legend()
    plt.title(f'{STATIONS[i]} Surface Temperature')
    plt.show()

    fig, ax = plt.subplots()
    ax.plot(t_df.dt, t_df['diff'], 'b')
    locator = AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    formatter = AutoDateFormatter(locator)
    ax.xaxis.set_major_formatter(formatter)
    plt.xticks(rotation=45, ha='right')
    plt.title(f'{STATIONS[i]} T_s Difference')
    plt.show()
    # Mean Absolute Error (MAE)
    mae = mean_absolute_error(t_df.t_s_sn, t_df.t_s_era)

    # Mean Bias Error (MBE)
    mbe = (t_df.t_s_sn - t_df.t_s_era).mean()

    # Root Mean Squared Error (RMSE)
    rmse = np.sqrt(mean_squared_error(t_df.t_s_sn, t_df.t_s_era))
    print('Temperature Analysis:')
    print(f'{STATIONS[i]}:')
    print(f'\tmin = {t_df["diff"].min():0.02f},'
          f'\tmax = {t_df["diff"].max():0.02f}')
    print(f'\tMAE = {mae:0.02f},\tMBE = {mbe:0.02f},\tRMSE = {rmse:0.02f}')
# %% P_s Fix


YEARS = [2015, 2016, 2017]
STATIONS = ['Cebu', 'Puerto Princesa', 'Albay', 'Davao']
STATION_NUMS = [98646, 98618, 98444, 98753]
STATION_CODES = ['PCEB', 'PPPC', 'PLEG', 'PDAV']
for i, STATION_CODE in enumerate(STATION_CODES):
    R = 8.3144598  # Universal Gas Constant [J/mol*K]
    M = 0.0289644  # Molar mass of air [kg/mol]
    g = 9.80665  # Acceleration due to Earth's gravity [m/s^2]
    station_heights = {
        '98223': 5,
        '98233': 59,
        '98328': 1500,
        '98426': 18,
        '98433': 646,
        '98444': 15,
        '98618': 15,
        '98646': 24,
        '98747': 186,
        '98753': 17,
        '98836': 7, }

    H = R*(era_df['t_s']+273.15)/(M*g)
    era_df['p_s_comp'] = era_df['p_s'] * \
        np.exp(-station_heights[str(STATION_NUMS[i])]/H)

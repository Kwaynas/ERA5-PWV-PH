"""
Created on Wed Oct 23 04:44:02 2024

@author: kwaynas
"""

# %% Imports
import os
from scipy.stats import linregress
from scipy.signal import savgol_filter
from pygeodesy.ellipsoidalKarney import LatLon
import pygeodesy
from matplotlib import pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from scipy import constants
import matplotlib.dates as mdates
from itertools import product
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error
import hydroeval as he
import pickle
import pymannkendall as mk
from itertools import count
from dataclasses import dataclass, field
from string import ascii_lowercase as lc
from astropy.timeseries import LombScargle
from scipy.signal import find_peaks
from mpl_toolkits.basemap import Basemap

os.chdir("/home/kwaynas/Github/Physics Thesis/")
ginterpolator = pygeodesy.GeoidKarney("./geoids/egm2008-5.pgm")


# %% Class and Functions
@dataclass(order=True)
class Source:
    kind: str = ""
    station: str = ""
    frequency: str = "12H"

    def __post_init__(self):
        self.stat_df = pd.read_parquet(
            "/home/kwaynas/Github/Physics Thesis/station_info.parquet"
        )
        filter = self.stat_df["Location"].str.contains(self.station)
        try:
            self.station_code = self.stat_df.station_code[filter].values[0]
        except IndexError:
            print("Error: Check station input!")
            return self

        self.station_num = self.stat_df.station_num[filter].values[0]

        self.lat_gnss = self.stat_df.lat_gnss[filter].values[0]
        self.lon_gnss = self.stat_df.lon_gnss[filter].values[0]
        self.hgt_gnss = self.stat_df.hgt_gnss[filter].values[0]

        self.lat_syn = self.stat_df.lat_syn[filter].values[0]
        self.lon_syn = self.stat_df.lon_syn[filter].values[0]
        self.hgt_syn = self.stat_df.hgt_syn[filter].values[0]

        self.lat_era5 = era5_latlon(self.lat_gnss)
        self.lat_era5 = era5_latlon(self.lon_gnss)
        self.hgt_era5 = 0

        if self.kind == "ERA5":
            self.hgt_diff = self.hgt_gnss - self.hgt_era5
        elif self.kind == "Synoptic":
            self.hgt_diff = self.hgt_gnss - self.hgt_syn

        self.path = os.path.join(os.getcwd(), f"Data/{self.kind}")
        if self.kind == "Radiosonde":
            self.fname = f"{self.station_num}_recomputed.parquet"
        elif self.kind == "Synoptic":
            self.fname = f"{self.station_num}_complete.parquet"
        elif self.kind == "ERA5_levels":
            self.fname = f"{self.station_code}_inc_gph.parquet"
        elif self.kind == "ERA5":
            self.fname = f"{self.station_code}_nearest.parquet"
            # self.fname = f'{self.station_code}_interpolation.parquet'
            # self.fname = f'{self.station_code}_complete.parquet'
        else:
            self.fname = f"{self.station_code}_complete.parquet"

        # Change years accordingly: year bounds should be dependent on min and max year of source df
        date_rng = pd.date_range(
            start="2015-01-01 00:00:00", end="2017-12-31 23:59:59", freq=self.frequency
        )

        self.dt_df = pd.DataFrame({"dt": date_rng})
        self.df = pd.read_parquet(os.path.join(self.path, self.fname))

        if self.kind == "Radiosonde":
            self.data = self.df.groupby("dt").max()
            self.data = pd.merge(self.dt_df, self.data, on="dt", how="left")
            # self.data = remove_over(self.data, col='pwv', val1=0, val2=100)
        elif self.kind == "ERA5_levels":
            self.data = pd.merge(self.dt_df, self.df, on="dt", how="inner")
            # self.data = remove_over(self.data, col='pwv', val1=0, val2=100)
        elif (self.kind == "Namria") | (self.kind == "NGL"):
            self.data = pd.merge(self.dt_df, self.df, on="dt", how="inner")
        elif self.kind == "ERA5":
            self.data = pd.merge(self.dt_df, self.df, on="dt", how="inner")
            # self.data = remove_over(self.data, col='t_s', val1=0, val2=55)
            # self.data = remove_over(self.data, col='p_s', val1=900, val2=1100)
            # self.data = remove_over(self.data, col='pwv', val1=0, val2=100)
            # self.data = remove_over(self.data, col='tcw', val1=0, val2=100)
        elif self.kind == "Synoptic":
            self.data = pd.merge(self.dt_df, self.df, on="dt", how="inner")
            self.data["hgt"] = self.hgt_syn
            self.data, self.data_removed = remove_over(
                self.data, col="t_s", val1=0, val2=55
            )
            self.data, self.data_removed = remove_over(
                self.data, col="p_s", val1=900, val2=1100
            )


@dataclass(order=True)
class PWV:
    type: str = ""
    location: str = ""
    # GNSS_coefs: str = "Yao_coefs.pkl"
    GNSS_coefs: str = "GNSS_coefs.pkl"
    frequency: str = "12H"

    def __post_init__(self):
        self.kinds = ["Radiosonde", "Synoptic", "ERA5", "ERA5_levels", "Namria", "NGL"]
        self.abvs = ["RS", "SN", "ERA5", "ERA5-Lv", "NMR", "NGL"]
        self.sources = [
            Source(kind, self.location, frequency=self.frequency) for kind in self.kinds
        ]
        self.dict_sources = {
            abv: source for abv, source in zip(self.abvs, self.sources)
        }

        with open(self.GNSS_coefs, "rb") as f:
            self.saastamoinen_coef, self.bevis1994_coef, self.bevis1992_coef = (
                pickle.load(f)
            )

        # with open(self.GNSS_coefs, 'rb') as f:
        #     self.saastamoinen_coef, self.bevis1994_coef, self.yao2014_coef = pickle.load(f)

        self.components = self.type.split("-")
        self.components_len = len(self.components)

        if self.components_len > 2:  # x-GNSS-PWV
            self.surface = self.components[0]
            self.ztd = self.components[1]
            self.hgt_diff = self.dict_sources[self.surface].hgt_diff
            self.data = pwv_gnss(
                surface_params=self.dict_sources[self.surface],
                gnss_params=self.dict_sources[self.ztd],
                zhd_coef=self.saastamoinen_coef,
                # Tm_coef = self.yao2014_coef,
                Tm_coef=self.bevis1992_coef,
                pi_coef=self.bevis1994_coef,
                hgt_diff=self.hgt_diff,
            )
        else:  # RS-PWV / ERA5-PWV
            if self.type != "ERA5-Lv":
                self.data = self.dict_sources[self.components[0]].data
            else:
                self.data = self.dict_sources["ERA5-Lv"].data

            self.data_filtered, self.data_removed = remove_over(
                self.data, val1=5, val2=95
            )
            _, self.data_removed_IQR = iqr_filter(self.data_filtered)
            if self.components[0] == "RS":
                self.data = self.data_filtered
            # self.data = self.dict_sources[self.components[0]].data
            # self.data_removed_iqr = iqr_filtered_items(self.data)
            # self.data_filtered_iqr = iqr_filter(self.data)
            # self.data_removed_invalid = remove_over_items(self.data, 'pwv', val1=5, val2=95)
            # self.data_filtered_invalid = remove_over(self.data, 'pwv', val1=5, val2=95)


@dataclass(order=True)
class data:
    location: str = ""
    members: list = field(default_factory=list)
    frequency: str = "12H"

    def __post_init__(self):
        self.kind = {
            member: PWV(member, self.location, frequency=self.frequency)
            for member in self.members
        }


def era5_latlon(x):
    return round(0.25 * round(x / 0.25), 2)


def clean_outliers(df, lwr_pct, upr_pct, col="pwv"):
    df_clean = df[
        (df[col] > df[col].quantile(lwr_pct)) & (df[col] < df[col].quantile(upr_pct))
    ]
    return df_clean


def iqr_filter(df, multiplier=1.5, pct=0.25):
    q1 = df.pwv.quantile(pct)
    q3 = df.pwv.quantile(1 - pct)
    iqr = q3 - q1
    threshold = multiplier * iqr
    mask = (df.pwv >= (q1 - threshold)) & (df.pwv <= (q3 + threshold))
    df_removed = df[~mask]
    df_filtered = df[mask]
    return df_filtered, df_removed


def remove_over(df, col="pwv", val1=0, val2=100):
    mask = (df[col] >= val1) & (df[col] <= val2)
    df_removed = df[~mask]
    df_filtered = df[mask]
    return df_filtered, df_removed


def station_correction(saastamoinen_coef, lat_deg, height):
    return (
        1 - (saastamoinen_coef[0] * np.cos(2 * lat_deg)) - saastamoinen_coef[1] * height
    )


def weighted_mean_temperature(fitting_coefficients, surface_temperature):
    return (fitting_coefficients[0] * surface_temperature) + fitting_coefficients[1]


def weighted_mean_temperature_yao(
    fitting_coefficients, surface_temperature, surface_pressure
):
    return (
        fitting_coefficients[0]
        + fitting_coefficients[1] * surface_temperature
        + fitting_coefficients[2] * surface_pressure ** fitting_coefficients[3]
    )


def pwv_correction_factor(T_m, k_3, k_prime_2, rho, vapor_gas_constant):
    denominator = rho * vapor_gas_constant * ((k_3 / T_m) + k_prime_2)
    return 100e6 / denominator  # pi * 100 for unit correction (hPa -> Pa)


def pwv_gnss(surface_params, gnss_params, zhd_coef, Tm_coef, pi_coef, hgt_diff):
    df = pd.merge(
        surface_params.data,
        gnss_params.data,
        on="dt",
        how="inner",
        suffixes=["_sn", "_gnss"],
    )

    # Constants
    R = constants.R  # J/mol-K
    M_W = 18.0167 / 1000  # kg/mol
    RHO_W = 1000  # kg/m^3
    R_W = R / M_W  # J/kg-K
    N = ginterpolator(
        LatLon(gnss_params.lat_gnss, gnss_params.lon_gnss)
    )  # lat: deg; lon: deg
    H_correction = N + gnss_params.hgt_gnss  # m
    f = station_correction(
        zhd_coef, gnss_params.lat_gnss, H_correction / 1000
    )  # Height (H_correction) should be in km; f: [hPa/hPa]

    M_d = 0.02896
    g = 9.80665
    R = 8.31432
    df["p_antenna"] = df["p_s"] * np.exp(
        -(M_d * g * hgt_diff) / (R * (273.15 + df["t_s"]))
    )

    df["zhd"] = zhd_coef[2] * df["p_antenna"] / f  # mm
    df["zwd"] = df["ztd"] - df["zhd"]  # mm
    df["T_m"] = weighted_mean_temperature(
        Tm_coef, df["t_s"] + 273.15
    )  # t_s: [C]; T_m: [K]
    # df['T_m'] = weighted_mean_temperature_yao(Tm_coef, df['t_s'] + 273.15, df['p_s'])
    df["pi"] = pwv_correction_factor(
        df["T_m"], pi_coef[2], pi_coef[3], RHO_W, R_W
    )  # [unitless]
    df["pwv"] = df.pi * df.zwd  # mm]
    return df


def pwv_gnss_interp(surface_params, gnss_params, zhd_coef, Tm_coef, pi_coef):
    df = pd.merge(
        surface_params,
        gnss_params.data,
        on="dt",
        how="inner",
        suffixes=["_sn", "_gnss"],
    )
    R = constants.R  # J/mol-K
    M_W = 18.0167 / 1000  # kg/mol
    RHO_W = 1000  # kg/m^3
    R_W = R / M_W  # J/kg-K

    N = ginterpolator(LatLon(gnss_params.lat_gnss, gnss_params.lon_gnss))  # m
    H_correction = N + gnss_params.hgt_gnss  # m
    f = station_correction(
        zhd_coef, gnss_params.lat_gnss, H_correction / 1000
    )  # Height should be in km [hPa/hPa]
    df["zhd"] = zhd_coef[2] * df.p_s / f  # mm
    df["zwd"] = df["ztd"] - df["zhd"]  # mm
    df["T_m"] = weighted_mean_temperature(Tm_coef, df["t_s"] + 273)  # K
    df["pi"] = pwv_correction_factor(
        df["T_m"], pi_coef[2], pi_coef[3], RHO_W, R_W
    )  # [unitless]
    df["pwv"] = df.pi * df.zwd  # mm]
    return df


def pwv_gnss_full(
    surface_params, gnss_params, zhd_coef, Tm_coef, pi_coef, freq="1h", method="ffill"
):
    surface_resampled = resample(surface_params.data, freq=freq, method=method)
    df = pd.merge(
        surface_resampled,
        gnss_params.data,
        on="dt",
        how="inner",
        suffixes=["_sn", "_gnss"],
    )
    R = constants.R  # J/mol-K
    M_W = 18.0167 / 1000  # kg/mol
    RHO_W = 1000  # kg/m^3
    R_W = R / M_W  # J/kg-K

    N = ginterpolator(LatLon(gnss_params.lat_gnss, gnss_params.lon_gnss))  # m
    H_correction = N + gnss_params.hgt_gnss  # m
    f = station_correction(
        zhd_coef, gnss_params.lat_gnss, H_correction / 1000
    )  # Height should be in km [hPa/hPa]
    df["zhd"] = zhd_coef[2] * df.p_s / f  # mm
    df["zwd"] = df["ztd"] - df["zhd"]  # mm
    df["T_m"] = weighted_mean_temperature(Tm_coef, df["t_s"] + 273)  # K
    df["pi"] = pwv_correction_factor(
        df["T_m"], pi_coef[2], pi_coef[3], RHO_W, R_W
    )  # [unitless]
    df["pwv"] = df.pi * df.zwd  # mm]
    return df


def scatter_plot(df, **kwargs):
    plt.scatter(df.dt, df.pwv, c="none", s=1, **kwargs)


def show_plot(STYLE="classic", INTERVAL=6):
    plt.style.use(style=STYLE)
    plt.legend(loc="lower right")
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=INTERVAL))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=15)
    plt.ylabel("PWV [mm]")
    plt.title(loc)
    plt.show()


def calculate_errors(
    df: pd.DataFrame,
    col1: str = "pwv_ref",
    col2: str = "pwv_target",
    loc: str = "",
    method: str = "",
) -> dict:
    """
    Calculate r, MAE, MBE, RMSE, and KGE between two columns in a DataFrame.

    Parameters:
    df (pd.DataFrame): Input DataFrame containing the two columns.
    col1 (str): Name of the first column (actual values).
    col2 (str): Name of the second column (predicted values).

    Returns:
    dict: A dictionary containing MAE, MBE, and RMSE values.
    """
    y_true = df[col1].values
    y_pred = df[col2].values

    r, _ = pearsonr(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mbe = np.mean(y_pred - y_true)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    res = he.evaluator(he.kge, y_true, y_pred)

    return [
        loc,
        method,
        r.round(4),
        mae.round(4),
        mbe.round(4),
        rmse.round(4),
        res[0][0].round(4),
    ]


def resample(df: pd.DataFrame, freq: str = "1h", method="ffill") -> pd.DataFrame:
    """
    Resample a DataFrame to the specified frequency.

    Parameters:
    df (pd.DataFrame): Input DataFrame to be resampled.
    freq (str): Frequency to resample the DataFrame to. Default is '1h'.
    method (str); Method to use for resampling. Options are 'ffill', 'bfill', and 'interpolate'. Default is 'ffill'.

    Returns:
    pd.DataFrame: Resampled DataFrame.
    """
    df.set_index("dt", inplace=True)
    df_resampled = df.resample(freq)
    if method == "ffill":
        df_resampled = df_resampled.ffill()
    elif method == "bfill":
        df_resampled = df_resampled.bfill()
    elif method == "interpolate":
        df_resampled = df_resampled.interpolate()
    df_resampled.reset_index(inplace=True)
    return df_resampled


def compute_ls_periodogram_and_peaks(
    t,
    y,
    samples_per_peak=10,
    min_frequency=None,
    max_frequency=None,
    peak_prominence=0.1,
):
    """
    Compute the Lomb-Scargle periodogram and find peaks in the power spectrum.

    Parameters:
    -----------
    t : array-like
        Array of observation times.
    y : array-like
        Array of observed values.
    samples_per_peak : int, optional
        Controls the frequency grid resolution (default is 10).
    min_frequency : float, optional
        Minimum frequency to search. If None, uses the default from LombScargle.
    max_frequency : float, optional
        Maximum frequency to search. If None, uses the default from LombScargle.
    peak_prominence : float, optional
        Required prominence of peaks for detection (default is 0.1).

    Returns:
    --------
    frequency : ndarray
        Array of frequencies evaluated.
    power : ndarray
        Lomb-Scargle power corresponding to each frequency.
    peaks_indices : ndarray
        Indices of the detected peaks in the power array.
    peaks_frequencies : ndarray
        Frequencies corresponding to the detected peaks.
    peaks_power : ndarray
        Power values corresponding to the detected peaks.
    """
    # Compute Lomb-Scargle periodogram
    ls = LombScargle(t, y)
    frequency, power = ls.autopower(
        minimum_frequency=min_frequency,
        maximum_frequency=max_frequency,
        samples_per_peak=samples_per_peak,
    )

    # Find peaks in the power spectrum
    peaks_indices, properties = find_peaks(power, prominence=peak_prominence)
    peaks_frequencies = frequency[peaks_indices]
    peaks_power = power[peaks_indices]
    return frequency, power, peaks_indices, peaks_frequencies, peaks_power


# %% Main
locs = ["Legazpi City", "Cebu City", "Davao City"]
members = ["RS-PWV", "SN-NMR-PWV", "ERA5-NMR-PWV", "ERA5-Lv"]
# frequency = '5min'
frequency = "12h"
pwv = {loc: data(loc, members, frequency) for loc in locs}


# %% Monthly Analysis
def grouping(source: pd.DataFrame, frequency: str):
    indexed = source.set_index("dt")
    grouped = indexed.groupby(pd.Grouper(freq=frequency)).mean()
    return grouped


df = grouping(dict_sources["RS"].data, "3M")
plt.plot(df.pwv)
ax = plt.gca()
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.xticks(rotation=30)
plt.ylabel("PWV (mm)")
plt.title("Monthly Analysis")

# %% Seasonal


def categorize_seasons(month):
    if month in [3, 4, 5]:
        return "Mar-Apr-May"
    elif month in [6, 7, 8]:
        return "Jun-Jul-Aug"
    elif month in [9, 10, 11]:
        return "Sep-Oct-Nov"
    elif month in [12, 1, 2]:
        return "Dec-Jan-Feb"


seasons = ["Mar-Apr-May", "Jun-Jul-Aug", "Sep-Oct-Nov", "Dec-Jan-Feb"]

df = dict_sources["RS"].data

# Create a new column for season based on month bins
df["seasons"] = df["dt"].dt.month.apply(categorize_seasons)

# Group by the custom month group and apply any aggregation (e.g., sum)
grouped_df = df.groupby("seasons").mean(numeric_only=True)
sorted_df = grouped_df.loc[seasons]
plt.plot(sorted_df.index, sorted_df.pwv)
plt.ylabel("PWV (mm)")
plt.title("Seasonal Analysis")
plt.show()
a = df.boxplot(column="pwv", by="seasons", grid=False, return_type="both")
plt.title("Seasonal Analysis")
plt.xlabel("")
plt.ylabel("PWV (mm)")
plt.suptitle("")
plt.show()


# %% Lomb scargle scipy

from scipy.signal import lombscargle

tm = dict_sources["RS"].data.dt.dt.dayofyear + dict_sources["RS"].data.dt.dt.hour / 24
freq = np.linspace(1, 400, 800)
a = lombscargle(tm, dict_sources["RS"].data["pwv"], freqs=freq)

# %% lombscargle astropy

from astropy.timeseries import LombScargle

tm = data.dt.dt.dayofyear + data.dt.dt.hour / 24
freq, power = LombScargle(tm, data.pwv).autopower()
plt.plot(1 / freq, power)

# %% Lombscargle MATLAB preparation

locs = ["Legazpi City", "Cebu City", "Davao City"]
abvs = ["RS", "ERA5", "ERA5-Lv"]
kinds = ["Radiosonde", "ERA5", "ERA5_levels"]
for loc in locs:
    sources = [Source(kind, loc) for kind in kinds]
    dict_sources = {kind: source for kind, source in zip(abvs, sources)}
    for abv in abvs:
        temp_data = dict_sources[abv].data[["dt", "pwv"]]
        temp_data.to_parquet(f"./Data/PWV/{loc}_{abv}_raw.parquet")
        plt.scatter(temp_data.dt, temp_data.pwv)
        plt.title(f"{loc}_{abv}")
        plt.ylim([0, 100])
        plt.show()

        temp_data = iqr_filter(temp_data)
        plt.scatter(temp_data.dt, temp_data.pwv)
        plt.title(f"{loc}_{abv}")
        plt.ylim([0, 100])
        plt.show()
        temp_data.to_parquet(f"./Data/PWV/{loc}_{abv}_filt.parquet")


# %% Compute GNSS-PWV

locs = ["Legazpi City", "Cebu City", "Davao City"]
saastamoinen_coef = (2.66e-3, 2.8e-04, 2.2768)  # (-, km^-1, mm/hPa)
bevis1994_coef = (
    77.6,
    70.4,
    3.739e5,
    22.1,
)  # (k_1 K/hPa, k_2 K/hPa, k_3 K^2/hPa, k'_2 K/hPa)
bevis1992_coef = (0.72, 70.2)  # (K, K/K)

kinds = ["Radiosonde", "Synoptic", "ERA5", "ERA5_levels", "Namria", "NGL"]
abv = ["RS", "SN", "ERA5", "ERA5-Lv", "NMR", "NGL"]
for loc in locs:
    sources = [Source(kind, loc) for kind in kinds]
    dict_sources = {kind: source for kind, source in zip(abv, sources)}

    surface_src = ["SN", "ERA5"]
    ztd_src = ["NMR"]
    edgecolors = ["g", "r"]
    count = 0
    for surface, ztd in product(surface_src, ztd_src):
        data = pwv_gnss(
            surface_params=dict_sources[surface],
            gnss_params=dict_sources[ztd],
            zhd_coef=saastamoinen_coef,
            Tm_coef=bevis1992_coef,
            pi_coef=bevis1994_coef,
        )

        plt.scatter(data.dt, data.pwv)
        plt.title(f"{loc}_{surface}")
        plt.ylim([0, 100])
        plt.show()
        data.to_parquet(f"./Data/PWV/{loc}_{surface}_GNSS_raw.parquet")

        data = iqr_filter(data)
        temp_data = data[["dt", "pwv"]]
        plt.scatter(temp_data.dt, temp_data.pwv)
        plt.title(f"{loc}_{surface}")
        plt.ylim([0, 100])
        plt.show()
        temp_data.to_parquet(f"./Data/PWV/{loc}_{surface}_GNSS_filt.parquet")

# %% Scipy Time Series Analysis

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose

# corr_data = [dict_sources['RS'].data.pwv.autocorr(lag=x)
#              for x in range(len(dict_sources['RS'].data.pwv))]
temp_df = dict_sources["ERA5"].data.dropna()
for i in range(len(temp_df)):
    decompose = seasonal_decompose(temp_df.pwv, model="multiplicative", period=i + 1)
    decompose.plot()
    plt.suptitle(i)
    plt.show()
# %% Detrend
plt.plot(temp_df.pwv)
plt.ylim([-100, 100])
plt.title("raw")
plt.show()

from scipy import signal

detrended = signal.detrend(temp_df.pwv)
plt.plot(detrended)
plt.title("detrended")
plt.ylim([-100, 100])
plt.show()


plt.plot(temp_df.pwv - detrended)
plt.ylim([-100, 100])
plt.title("trend")
plt.show()

# %% Autocorrelation

from pandas.plotting import autocorrelation_plot

temp_df = dict_sources["RS"].data.dropna()
# Draw Plot
autocorrelation_plot(temp_df.pwv.tolist())
plt.vlines(670, -1, 1)
# plt.vlines(1460, -1, 1)
# plt.vlines(365,-1,1)
# plt.vlines(1095, -1, 1)

# %% Statistical Analysis


locs = ["Legazpi City", "Cebu City", "Davao City"]
saastamoinen_coef = (2.66e-3, 2.8e-04, 2.2768)  # (-, km^-1, mm/hPa)
bevis1994_coef = (
    77.6,
    70.4,
    3.739e5,
    22.1,
)  # (k_1: K/hPa, k_2: K/hPa, k_3 K^2/hPa, k'_2: K/hPa)
bevis1992_coef = (0.72, 70.2)  # (K, K/K)

kinds = ["Radiosonde", "Synoptic", "ERA5", "ERA5_levels", "Namria", "NGL"]
abv = ["RS", "SN", "ERA5", "ERA5-Lv", "NMR", "NGL"]
for loc in locs:
    sources = [Source(kind, loc) for kind in kinds]
    dict_sources = {kind: source for kind, source in zip(abv, sources)}

    surface_src = ["SN", "ERA5"]
    # surface_src = ['ERA5']
    ztd_src = ["NMR"]
    count = 0
    ref = dict_sources["RS"].data[["dt", "pwv"]]
    ref = remove_over(ref)
    # ref = iqr_filter(ref)
    for surface, ztd in product(surface_src, ztd_src):
        data = pwv_gnss(
            surface_params=dict_sources[surface],
            gnss_params=dict_sources[ztd],
            zhd_coef=saastamoinen_coef,
            Tm_coef=bevis1992_coef,
            pi_coef=bevis1994_coef,
        )

        data = remove_over(data)
        # data = iqr_filter(data)
        target = data[["dt", "pwv"]]
        # plt.scatter(data.dt, data.pwv)
        # plt.title(f'{loc}_{surface}_filt')
        # plt.ylim([0,80])
        # plt.show()

        merged_df = pd.merge(
            ref, target, on="dt", how="inner", suffixes=["_ref", "_target"]
        ).dropna()
        if surface == "SN":
            errors_SN = calculate_errors(merged_df)
            print(loc, surface, errors_SN)
        else:
            errors_ERA5 = calculate_errors(merged_df)
            print(loc, surface, errors_ERA5)
    difference = [x - y for x, y in zip(errors_SN.values(), errors_ERA5.values())]
    errors_diff = dict(zip(errors_SN.keys(), np.round(difference, 4)))
    print(loc, "difference: ", errors_diff, "\n")


# %% Error Correction - MBE
loc = "Cebu City"
sources = [Source(kind, loc) for kind in kinds]
dict_sources = {kind: source for kind, source in zip(abv, sources)}

surface_src = ["SN", "ERA5"]
surface_src = ["ERA5"]
ztd_src = ["NMR"]
count = 0
ref = dict_sources["RS"].data[["dt", "pwv"]]
ref = iqr_filter(ref)
for surface, ztd in product(surface_src, ztd_src):
    data = pwv_gnss(
        surface_params=dict_sources[surface],
        gnss_params=dict_sources[ztd],
        zhd_coef=saastamoinen_coef,
        Tm_coef=bevis1992_coef,
        pi_coef=bevis1994_coef,
    )

    data = remove_over(data)
    target = data[["dt", "pwv"]]
    merged_df = pd.merge(
        ref, target, on="dt", how="inner", suffixes=["_ref", "_target"]
    ).dropna()
    errors = calculate_errors(merged_df)
    plt.scatter(merged_df.dt, merged_df.pwv_ref, s=2, label="RS")
    plt.scatter(merged_df.dt, merged_df.pwv_target, s=2, label="SN-old")
    plt.scatter(merged_df.dt, merged_df.pwv_target + errors["MBE"], s=2, label="SN-new")
    plt.legend(loc="lower right")
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=15)
    plt.ylabel("PWV [mm]")
    plt.title(loc)

# %% Error Correction - Linear (ERA5)
from scipy import stats

loc = "Cebu City"
sources = [Source(kind, loc) for kind in kinds]
dict_sources = {kind: source for kind, source in zip(abv, sources)}

surface_src = ["SN", "ERA5"]
surface_src = ["ERA5"]
ztd_src = ["NMR"]
count = 0
ref = dict_sources["RS"].data[["dt", "pwv"]]
ref = iqr_filter(ref)
for surface, ztd in product(surface_src, ztd_src):
    data = pwv_gnss(
        surface_params=dict_sources[surface],
        gnss_params=dict_sources[ztd],
        zhd_coef=saastamoinen_coef,
        Tm_coef=bevis1992_coef,
        pi_coef=bevis1994_coef,
    )

    data = remove_over(data)
    target = data[["dt", "pwv"]]
    merged_df = pd.merge(
        ref, target, on="dt", how="inner", suffixes=["_ref", "_target"]
    ).dropna()
# plt.scatter(merged_df.pwv_target, merged_df.pwv_ref)
slope, intercept, r_value, p_value, std_err = stats.linregress(
    merged_df["pwv_target"], merged_df["pwv_ref"]
)
print(f"y = {slope:.2f}x{intercept:+.2f}")


merged_df["pwv_new"] = slope * merged_df["pwv_target"] + intercept
errors_old = calculate_errors(merged_df, "pwv_ref", "pwv_target")
errors_new = calculate_errors(merged_df, "pwv_ref", "pwv_new")
print("old", errors_old)
print("new", errors_new)
plt.style.use(style="default")
# plt.scatter(merged_df.dt, merged_df.pwv_ref, label='RS', s=1, alpha=0.5, c='black')
plt.scatter(merged_df.dt, merged_df.pwv_target, label="ERA5-old", s=1, alpha=0.5, c="r")
plt.scatter(merged_df.dt, merged_df.pwv_new, label="ERA5-corr", s=1, alpha=0.5, c="b")
plt.legend(loc="lower right")
ax = plt.gca()
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.xticks(rotation=15)
plt.ylabel("PWV [mm]")
plt.title(loc)
plt.ylim([10, 80])
plt.show()

# %% Error Correction - Linear (SN)

from scipy import stats

loc = "Cebu City"
sources = [Source(kind, loc) for kind in kinds]
dict_sources = {kind: source for kind, source in zip(abv, sources)}

surface_src = ["SN", "ERA5"]
surface_src = ["SN"]
ztd_src = ["NMR"]
count = 0
ref = dict_sources["RS"].data[["dt", "pwv"]]
ref = iqr_filter(ref)
for surface, ztd in product(surface_src, ztd_src):
    data = pwv_gnss(
        surface_params=dict_sources[surface],
        gnss_params=dict_sources[ztd],
        zhd_coef=saastamoinen_coef,
        Tm_coef=bevis1992_coef,
        pi_coef=bevis1994_coef,
    )

    data = remove_over(data)
    target = data[["dt", "pwv"]]
    merged_df = pd.merge(
        ref, target, on="dt", how="inner", suffixes=["_ref", "_target"]
    ).dropna()
# plt.scatter(merged_df.pwv_target, merged_df.pwv_ref)
slope, intercept, r_value, p_value, std_err = stats.linregress(
    merged_df["pwv_target"], merged_df["pwv_ref"]
)
print(f"y = {slope:.2f}x{intercept:+.2f}")

merged_df["pwv_new"] = slope * merged_df["pwv_target"] + intercept
errors_old = calculate_errors(merged_df, "pwv_ref", "pwv_target")
errors_new = calculate_errors(merged_df, "pwv_ref", "pwv_new")
print("old", errors_old)
print("new", errors_new)
plt.style.use(style="default")
plt.scatter(merged_df.dt, merged_df.pwv_ref, label="RS", s=1, alpha=0.5, c="black")
plt.scatter(merged_df.dt, merged_df.pwv_target, label="SN-old", s=1, alpha=0.5, c="r")
plt.scatter(merged_df.dt, merged_df.pwv_new, label="SN-corr", s=1, alpha=0.5, c="b")
plt.legend(loc="lower right")
ax = plt.gca()
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.xticks(rotation=15)
plt.ylabel("PWV [mm]")
plt.title(loc)
plt.ylim([10, 80])
plt.show()

# %% Interpolated

locs = ["Legazpi City", "Cebu City", "Davao City"]
locs = ["Davao City"]
saastamoinen_coef = (2.66e-3, 2.8e-04, 2.2768)  # (-, km^-1, mm/hPa)
bevis1994_coef = (
    77.6,
    70.4,
    3.739e5,
    22.1,
)  # (k_1 K/hPa, k_2 K/hPa, k_3 K^2/hPa, k'_2 K/hPa)
bevis1992_coef = (0.72, 70.2)  # (K, K/K)

kinds = ["Radiosonde", "Synoptic", "ERA5", "ERA5_levels", "Namria", "NGL"]
abv = ["RS", "SN", "ERA5", "ERA5-Lv", "NMR", "NGL"]
for loc in locs:
    sources = [Source(kind, loc) for kind in kinds]
    dict_sources = {kind: source for kind, source in zip(abv, sources)}

    surface_src = ["SN", "ERA5", "interp"]
    ztd_src = ["NMR"]
    edgecolors = ["g", "r"]
    count = 0
    ref = dict_sources["RS"].data[["dt", "pwv"]]
    ref = iqr_filter(ref)
    for surface, ztd in product(surface_src, ztd_src):
        if surface == "interp":
            data = pwv_gnss_interp(
                surface_params=pd.read_parquet("sample.parquet"),
                gnss_params=dict_sources[ztd],
                zhd_coef=saastamoinen_coef,
                Tm_coef=bevis1992_coef,
                pi_coef=bevis1994_coef,
            )
        else:
            data = pwv_gnss(
                surface_params=dict_sources[surface],
                gnss_params=dict_sources[ztd],
                zhd_coef=saastamoinen_coef,
                Tm_coef=bevis1992_coef,
                pi_coef=bevis1994_coef,
            )
        data = remove_over(data)
        # data = iqr_filter(data)
        target = data[["dt", "pwv"]]
        # plt.scatter(data.dt, data.pwv)
        # plt.title(f'{loc}_{surface}_filt')
        # plt.ylim([0,80])
        # plt.show()

        merged_df = pd.merge(
            ref, target, on="dt", how="left", suffixes=["_ref", "_target"]
        ).dropna()
        errors = calculate_errors(merged_df)

        print(loc, surface, errors)

# %% Full SN-GNSS-PWV data
locs = ["Legazpi City", "Cebu City", "Davao City"]
locs = ["Legazpi City"]
saastamoinen_coef = (2.66e-3, 2.8e-04, 2.2768)  # (-, km^-1, mm/hPa)
bevis1994_coef = (
    77.6,
    70.4,
    3.739e5,
    22.1,
)  # (k_1 K/hPa, k_2 K/hPa, k_3 K^2/hPa, k'_2 K/hPa)
bevis1992_coef = (0.72, 70.2)  # (K, K/K)

kinds = ["Radiosonde", "Synoptic", "ERA5", "ERA5_levels", "Namria", "NGL"]
abv = ["RS", "SN", "ERA5", "ERA5-Lv", "NMR", "NGL"]
for loc in locs:
    # sources = [Source(kind, loc) for kind in kinds]
    sources = [
        Source(kind, loc, frequency="5min")
        #    if (kind != 'Synoptic') | (kind != 'NMR') else Source(kind, loc, frequency='5min') # 5 minutes max freq for synoptic
        for kind in kinds
    ]

    dict_sources = {kind: source for kind, source in zip(abv, sources)}

    surface_src = ["SN", "ERA5"]
    surface_src = ["SN"]
    ztd_src = ["NMR"]
    edgecolors = ["g", "r"]
    count = 0
    for surface, ztd in product(surface_src, ztd_src):
        data_full = pwv_gnss_full(
            surface_params=dict_sources[surface],
            gnss_params=dict_sources[ztd],
            zhd_coef=saastamoinen_coef,
            Tm_coef=bevis1992_coef,
            pi_coef=bevis1994_coef,
            freq="1h",
            method="interpolate",
        )
        # data_full = remove_over(data_full)
        data = pwv_gnss(
            surface_params=dict_sources[surface],
            gnss_params=dict_sources[ztd],
            zhd_coef=saastamoinen_coef,
            Tm_coef=bevis1992_coef,
            pi_coef=bevis1994_coef,
        )

    # plt.scatter(data.dt, data.pwv, c='k', s=1, alpha=0.5)
    # plt.scatter(data_new.dt, data_new.pwv, c='r', s=1, alpha=0.5)
    # plt.show()
    # data = remove_over(data)
    # data = iqr_filter(data)

# %% Typhoons

# January 17–18, 2015: Tropical Storm Mekkhala (Amang) affects Eastern Visayas and the Bicol Region. Notably, the storm disturbed Pope Francis’ visit to the country after the victims of Typhoon Haiyan on November 8, 2013. Although the storm also caused an airplane crash in Tacloban, nobody was hurt in the incident.
# April 5, 2015: A weakening Tropical Storm Maysak (Chedeng) hits Cagayan Valley, killing only 5 people.
# May 8–10, 2015: Typhoon Noul (Dodong) hits the northwestern tip of Luzon as a Category 5 super typhoon.
# July 4–6, 2015: Tropical Storm Linfa (Egay) affects Northern Luzon. 198 houses were damaged and power outages were experienced within the affected area.
# August 19–21, 2015: Typhoon Goni (Ineng) batters the northern portion of Luzon as a strong typhoon.
# September 30 – October 1, 2015: Tropical Storm Mujigae (Kabayan) brings light rainfall over much of Luzon.
# October 17–19, 2015: Typhoon Koppu (Lando) impacts Northern Luzon as a Category 4 super typhoon, killing 62 people in total.
# December 14–15, 2015: Typhoon Melor (Nona) passes through northern Visayas and Southern Luzon as a strong typhoon.
# December 18, 2015: Tropical Depression Onyok makes landfall over Davao Oriental, bringing minor damages.

# June 26, 2016: Tropical Depression Ambo brings some rainfall over Luzon.
# July 31, 2016: Tropical Storm Nida (Carina) makes landfall over Cagayan. Landslides made major roads in the regions impassible.
# September 13, 2016: Typhoon Meranti (Ferdie) strikes the province of Batanes as a Category 5 super typhoon and passes by Itbayat. A state of calamity was declared in the province a few days later.
# October 14–15, 2016: Typhoon Sarika (Karen) impacts Central Luzon as a Category 4 typhoon.
# October 19, 2016: Typhoon Haima (Lawin) impacts Northern Luzon from a Category 5 super typhoon. Signal No. 5 was raised in the passage of the typhoon.
# November 24–25, 2016: Tropical Storm Tokage (2016) passes by Visayas, bringing heavy rainfall and flooding.
# December 25, 2016: Typhoon Nock-ten (Nina) impacts the Bicol Region and Southern Luzon.

# January 8–10, 2017: Tropical Depression Auring makes landfall over Northern Mindanao. Flooding from Auring killed a total of 11 people.[23] and damages were totalled at ₱7.14 million (US$144,000) from agriculture and fishing in Negros Occidental.[24]
# April 15, 2017: Tropical Depression Crising passes Visayas bringing some rainfall. Ten people were killed by the storm in Cebu.
# July 28–29, 2017: Typhoon Nesat (Gorio) enhanced the southwestern monsoon which brought widespread rainfall and flooding throughout much of the country. Damages reportedly reached ₱247.58 million (US$4.9 million).[25]
# August 25, 2017: Tropical Storm Pakhar (Jolina) affects Northern Luzon. The Cordillera Administrative Region experiences power outages and several landslides.
# September 11–12, 2017: Tropical Storm Doksuri (Maring) passes Central Luzon and Metro Manila. The storm left 22 people dead and four missing.
# October 12, 2017: Tropical Storm Khanun (Odette) develops to the coast of Ilocos Region, killing only one person.
# October 31, 2017: Tropical Storm Damrey (Ramil) brings torrential rainfall over Western Visayas.
# November 9–10, 2017: Tropical Storm Haikui (Salome) traverses Southern Luzon and Bicol Region with landslides being reported over the provinces.
# December 15–17, 2017: Tropical Storm Kai-tak (Urduja) makes a few landslides over Visayas, bringing torrential rainfall and flash flooding, killing 83 people.
# December 21–22, 2017: Typhoon Tembin (Vinta) passes over Mindanao and Palawan. 266 people died from the storm.

typhoon_df = data_full.copy()
# typhoon_df = dict_sources['ERA5-Lv'].data.copy()
typhoon_df = typhoon_df.set_index("dt")

typhoon_df["pwv_filt"] = savgol_filter(typhoon_df.pwv, window_length=2, polyorder=1)

names = [
    "Amang",
    "Chedeng",
    "Dodong",
    "Egay",
    "Ineng",
    "Kabayan",
    "Lando",
    "Nona",
    "Onyok",
    "Ambo",
    "Carina",
    "Ferdie",
    "Karen",
    "Lawin",
    "Tokage",
    "Nina",
    "Auring",
    "Crising",
    "Gorio",
    "Jolina",
    "Maring",
    "Odette",
    "Ramil",
    "Salome",
    "Urduja",
    "Vinta",
]

dates = [
    ("01-17-15", "01-18-15"),
    ("04-05-15", "04-07-15"),
    ("05-08-15", "05-10-15"),
    ("07-04-15", "07-06-15"),
    ("08-19-15", "08-21-15"),
    ("09-30-15", "10-01-15"),
    ("10-17-15", "10-19-15"),
    ("12-14-15", "12-15-15"),
    ("12-18-15", "12-19-15"),
    ("06-26-16", "06-27-16"),
    ("07-31-16", "08-01-16"),
    ("09-13-16", "09-14-16"),
    ("10-14-16", "10-15-16"),
    ("10-19-16", "10-20-16"),
    ("11-24-16", "11-25-16"),
    ("12-25-16", "12-26-16"),
    ("01-08-17", "01-10-17"),
    ("04-15-17", "04-16-17"),
    ("07-28-17", "07-29-17"),
    ("08-25-17", "08-26-17"),
    ("09-11-17", "09-12-17"),
    ("10-12-17", "10-13-17"),
    ("10-31-17", "11-01-17"),
    ("11-09-17", "11-10-17"),
    ("12-15-17", "12-17-17"),
    ("12-21-17", "12-22-17"),
]

# landfalls = [('07:00:00'), ('00:00:00'), ('08:45:00'), ('00:00:00'), ('00:00:00'), ('00:00:00'), ('00:00:00'), ('03:00:00'), ('00:00:00'),
#              ('00:00:00'), ('00:00:00'), ('00:00:00'), ('00:00:00'), ('00:00:00'), ('00:00:00'), ('00:00:00'),
#              ('00:00:00'), (), ('00:00:00'), ('00:00:00'), ('00:00:00'), ('00:00:00'), ('00:00:00'), ('00:00:00'), ('00:00:00'), ('00:00:00')]
# locations = [('Legazpi City', 'Cebu City'), (), ('Legazpi City'), (), (), (), (), ('Legazpi City', 'Cebu City'), ('Davao City'),
#              (), (), (), (), (), ('Cebu City'), ('Legazpi City'),
#              ('Davao City'), ('Cebu City'), ('Legazpi City', 'Cebu City', 'Davao City'), (), (), (), ('Cebu City'), ('Legazpi City'), ('Cebu City'), ('Davao City')]
# locs = ('Legazpi City', 'Cebu City', 'Davao City')
# details = zip(names, dates, locations, landfalls)
details = zip(names, dates)
INTERVAL = 1
offset = pd.DateOffset(days=3)
for name, date in details:
    start_date, end_date = date
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    fig, ax1 = plt.subplots(dpi=300)

    ax2 = ax1.twinx()
    ax1.plot(typhoon_df.index, typhoon_df.pwv, "k")
    ax1.set_xlim(start_dt - offset, end_dt + offset)
    ax1.set_ylim([10, 80])
    ax1.set_ylabel("PWV [mm]")
    ax1.set_xlabel("Date")
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=INTERVAL))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax1.set_title(f"{name} - Legazpi City: Raw")
    ax1.vlines(
        pd.to_datetime(f"{start_date}"),
        0,
        100,
        linestyles="dashed",
        colors="k",
        label="landfall",
    )
    ax1.legend()
    ax1.set_xticks(ax1.get_xticks(), ax1.get_xticklabels(), rotation=15, ha="right")

    ax2.plot(typhoon_df.index, typhoon_df.pwv_filt.diff(), "r")
    ax2.set_ylim([-10, 10])
    ax2.set_ylabel("dPWV/dt [mm/hr]", color="r")
    ax2.tick_params(axis="y", labelcolor="r", color="r")
    ax2.hlines(
        0, typhoon_df.index[0], typhoon_df.index[-1], linestyles="dashed", colors="r"
    )
    ax2.spines["right"].set_color("r")

    plt.show()
    break
# %%
plt.plot(typhoon_df.index, typhoon_df.pwv.diff(), "k", label="dPWV/dt")
plt.title(name)
plt.ylabel("dPWV/dt [mm/hr]")
plt.xlabel("Date")
plt.ylim([-10, 10])

ax = plt.gca()
ax.xaxis.set_major_locator(mdates.DayLocator(interval=INTERVAL))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

plt.xticks(rotation=15)
plt.vlines(
    pd.to_datetime(start_date + " 07-00-00"),
    -10,
    10,
    linestyles="dashed",
    colors="r",
    label="landfall",
)
plt.hlines(
    0, typhoon_df.index[0], typhoon_df.index[-1], linestyles="dashed", colors="k"
)
plt.legend()
plt.show()
# %%
plt.plot(typhoon_df.index, typhoon_df.pwv.diff().diff(), "k", label="dPWV/dt")
plt.title(name)
plt.ylabel("d^2 PWV/dt^2 [mm/hr^2]")
plt.xlabel("Date")
# plt.ylim([-10, 10])

ax = plt.gca()
ax.xaxis.set_major_locator(mdates.DayLocator(interval=INTERVAL))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

plt.xticks(rotation=15)
plt.hlines(
    0, typhoon_df.index[0], typhoon_df.index[-1], linestyles="dashed", colors="k"
)
plt.vlines(
    pd.to_datetime(start_date + " 07-00-00"),
    -10,
    10,
    linestyles="dashed",
    colors="r",
    label="landfall",
)
plt.legend()
plt.show()
# %% Correlation Matrix
fs = 18
locs = ["Legazpi City", "Cebu City", "Davao City"]
locs_proper = ["Legazpi City", "Mactan, Cebu", "Davao City"]
fnames = ["Legazpi_Corr", "Mactan_Corr", "Davao_Corr"]
# locs = ['Cebu City']
cols = ["RS-PWV", "SN-NMR-PWV", "ERA5-NMR-PWV", "ERA5-Lv"]
titles = ["RS-PWV", "SN-GNSS-PWV", "ERA5-GNSS-PWV", "ERA5-PRF-PWV"]
texts = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p"]
rows = cols
bounds = 90
for h, loc in enumerate(locs):
    count = 0
    dict_PWV = {col: PWV(col, loc) for col in cols}
    fig = plt.figure(figsize=[12, 12], dpi=100)
    for i, col in enumerate(cols):
        for j, row in enumerate(rows):
            row_df = dict_PWV[row].data[["dt", "pwv"]].dropna()
            col_df = dict_PWV[col].data[["dt", "pwv"]].dropna()

            count += 1
            if col == row:  # Histogram
                col_df.to_parquet(
                    f"/home/kwaynas/Github/Physics Thesis/Data/Lomb-Scargle Parquets/{loc}-{col}.parquet"
                )
                mean = col_df.pwv.mean()
                median = col_df.pwv.median()
                ax = fig.add_subplot(len(cols), len(cols), count)
                n, bins, patches = ax.hist(
                    col_df.pwv, color="white", ec="black", bins=20, lw=1
                )

                hist_max = np.max(n) + 50
                ax.set_xlabel("PWV [mm]", fontsize=fs)
                # ax.ticklabel_format(axis='y', style='scientific', scilimits=(0, 0))
                # ax.get_yaxis().set_ticks([0, 100., 200., 300., 400., 500.])
                ax.get_xaxis().set_ticks([0, 20.0, 40.0, 60.0, 80.0])
                ax.yaxis.set_major_locator(ticker.MultipleLocator(100))

                # Format tick labels by dividing by 100.
                ax.yaxis.set_major_formatter(
                    ticker.FuncFormatter(lambda val, pos: f"{int(val / 100)}")
                )
                ax.yaxis.get_offset_text().set_visible(False)
                ax.get_yaxis().set_ticks([0, 100.0, 200.0, 300.0, 400.0, 500.0])

                # Annotate the multiplier "×10²" on the top of the y-axis.
                ax.text(
                    0.1,
                    1.03,
                    r"$\times 10^{2}$",
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=fs - 6,
                    clip_on=False,
                )
                ax.tick_params(axis="both", which="major", labelsize=fs)
                ax.set_ylim([0, 600])
                ax.set_xlim([0, 90])
                ax.vlines(mean, 0, 390, color="r", lw=1, label=rf"$\mu$ = {mean:.2f}")
                ax.vlines(
                    median,
                    0,
                    390,
                    color="b",
                    lw=1,
                    label=rf"$\tilde{{x}}$ = {median:.2f}",
                    linestyles="dashed",
                )
                # ax.legend(fontsize=fs-5, loc='upper right', fancybox=True, markerfirst=False)
                txt1 = f"$\mu$ = {mean:.2f}"
                txt2 = f"\n$\\tilde{{x}}$ = {median:.2f}"
                ax.text(
                    bounds * 5 / 9,
                    600 * 7.8 / 9,
                    txt1,
                    fontsize=fs - 2,
                    ha="center",
                    va="center",
                    color="r",
                )
                ax.text(
                    bounds * 5 / 9,
                    600 * 7 / 9,
                    txt2,
                    fontsize=fs - 2,
                    ha="center",
                    va="center",
                    color="b",
                )
                ax.text(
                    bounds * 1.1 / 9,
                    600 * (8 / 9),
                    f"({texts[count - 1]})",
                    fontsize=fs,
                    ha="center",
                    va="center",
                    weight="bold",
                )
                if count == 1:
                    ax.set_title(titles[j], fontsize=fs)
                    ax.set_ylabel(f"{titles[i]}\n", fontsize=fs)
                    fig.text(
                        0.047,
                        0.85,
                        "Count",
                        fontsize=fs,
                        rotation=90,
                        ha="center",
                        va="center",
                    )
                else:
                    ax.set_ylabel("Count", fontsize=fs)
                # print(loc, col, f'{mean:.4f}', f'({median:.4f})')
            elif j > i:  # Scatterplot
                scatter_df = pd.merge(
                    row_df, col_df, on="dt", how="inner", suffixes=["_row", "_col"]
                )
                ax = fig.add_subplot(len(cols), len(cols), count)
                ax.scatter(
                    scatter_df.pwv_row, scatter_df.pwv_col, s=5, c="k", marker="."
                )
                slope, intercept, r, p, sterr = linregress(
                    x=scatter_df.pwv_row, y=scatter_df.pwv_col
                )

                x_diag = np.linspace(0, bounds)
                y_diag = x_diag
                x_bfl = np.linspace(
                    scatter_df.pwv_row.min() - 5, scatter_df.pwv_row.max() + 5
                )
                y_bfl = slope * x_bfl + intercept
                ax.plot(x_diag, y_diag, "k--", alpha=0.5)
                if intercept < 0:
                    txt = f"y = {slope:.2f}x – {np.abs(intercept):.2f}"
                    ax.plot(x_bfl, y_bfl, "r", label=txt)
                else:
                    txt = f"y = {slope:.2f}x + {np.abs(intercept):.2f}"
                    ax.plot(x_bfl, y_bfl, "r", label=txt)

                ax.set_ylim([0, bounds])
                ax.set_xlim([0, bounds])
                ax.get_yaxis().set_ticks([0, 20.0, 40.0, 60.0, 80.0])
                ax.get_xaxis().set_ticks([0, 20.0, 40.0, 60.0, 80.0])
                # ax.get_yaxis().set_ticks([0, 40., 80., 120., 160.])
                # ax.get_xaxis().set_ticks([0, 20., 40., 60., 80.])
                # ax.get_xaxis().set_ticks([0, 40., 80., 120., 160.])
                ax.set_ylabel("PWV [mm]", fontsize=fs)
                ax.set_xlabel("PWV [mm]", fontsize=fs)
                ax.tick_params(axis="both", which="major", labelsize=fs)
                # ax.legend(loc='lower right',
                #           fontsize=fs-7,
                #           framealpha=0.1,
                #           markerfirst=False)
                ax.text(
                    bounds * 8.8 / 9,
                    bounds * 0.7 / 9,
                    txt,
                    fontsize=fs - 4,
                    ha="right",
                    va="center",
                    color="r",
                )
                ax.text(
                    bounds * 1.1 / 9,
                    8 / 9 * bounds,
                    f"({texts[count - 1]})",
                    fontsize=fs,
                    ha="center",
                    va="center",
                    weight="bold",
                )
                if count < len(cols) + 1:
                    ax.set_title(titles[j], fontsize=fs)

                # print(loc, row, col, f'{slope:.4f}', f'({intercept:.4f})')
            else:  # Correlation Coefficient
                ax = fig.add_subplot(len(cols), len(cols), count)
                corr_df = pd.merge(
                    row_df, col_df, on="dt", how="inner", suffixes=["_row", "_col"]
                )
                y_true = corr_df.pwv_row.values
                y_pred = corr_df.pwv_col.values
                r_val, p_val = pearsonr(y_true, y_pred)
                # print(row, col, r_val, p_val)
                ax.text(
                    0.5,
                    0.5,
                    f"r = {r_val:.4f}",
                    fontsize=fs + 2,
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.text(
                    1.1 / 9,
                    8 / 9,
                    f"({texts[count - 1]})",
                    fontsize=fs,
                    ha="center",
                    va="center",
                    weight="bold",
                )
                ax.get_xaxis().set_ticks([])
                ax.get_yaxis().set_ticks([])
                if j == 0:
                    ax.set_ylabel(f"{titles[i]}\n\n", fontsize=fs)
    fig.suptitle(locs_proper[h], fontsize=fs + 4)
    fig.set_tight_layout(tight=True)
    fpath = f"/home/kwaynas/Github/Physics Thesis/Results/Correlation Matrix Defense/{fnames[h]}.png"
    # fig.savefig(fpath ,dpi=300, format='png')
    # plt.subplots_adjust(wspace=0.5, hspace=0.5)
    plt.show()
# %% Earthquakes


eq_df = data_full.copy()
eq_df = eq_df.set_index("dt")


dates = ["2017-02-10 14:00:00", "2017-07-06 8:00:00"]
locations = ["Surigao", "Leyte"]
events = zip(locations, dates)
INTERVAL = 3
offset = pd.DateOffset(hours=12)
count = 0
for loc, date in events:
    count += 1
    date_dt = pd.to_datetime(date)
    # spliced_df = eq_df.loc[date_dt - offset:date_dt + offset]
    fig, ax1 = plt.subplots(dpi=600)
    ax2 = ax1.twinx()

    ax1.plot(eq_df.index, eq_df.pwv, "k")
    ax1.set_xlim(date_dt - offset, date_dt + offset)
    ax1.set_ylim([10, 80])
    ax1.set_ylabel("PWV [mm]")
    ax1.set_xlabel("Date")
    ax1.xaxis.set_major_locator(mdates.HourLocator(interval=INTERVAL))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax1.set_title(loc)
    ax1.vlines(date_dt, 0, 100, linestyles="dashed", colors="k", label="EQ Event")
    ax1.legend()
    ax2.plot(eq_df.index, eq_df.pwv.diff(), "r")
    ax2.set_ylim([-10, 10])
    ax2.set_ylabel("dPWV/dt [mm/hr]", color="r")
    ax2.tick_params(axis="y", labelcolor="r", color="r")
    ax2.hlines(0, eq_df.index[0], eq_df.index[-1], linestyles="dashed", colors="r")
    ax2.spines["right"].set_color("r")
    # plt.plot(typhoon_df.index, typhoon_df.pwv, 'k', label='PWV')
    # plt.plot(typhoon_df.index, typhoon_df.pwv.diff(), 'r', label='dPWV/dt', secondary_y=True)
    ax1.set_xticks(ax1.get_xticks(), ax1.get_xticklabels(), rotation=15, ha="right")
    # plt.title(name)
    # plt.xlabel('Date')
    # plt.ylabel('PWV [mm]')
    # plt.ylim([10, 80])

    # ax = plt.gca()
    # ax.xaxis.set_major_locator(mdates.DayLocator(interval=INTERVAL))
    # ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))

    # plt.xticks(rotation=15)
    # plt.vlines(pd.to_datetime(start_date + ' 07-00-00'), 0, 100, linestyles='dashed',colors = 'r', label='landfall')
    # plt.legend()
    plt.show()
    # break

# %% Filtered Profiles
locs = ["Legazpi City", "Cebu City", "Davao City"]
members = ["RS-PWV", "SN-NMR-PWV", "ERA5-NMR-PWV", "ERA5-Lv"]
for lookup in members:
    for location in locs:
        count = 0
        try:
            fig = plt.figure()
            pwv = {loc: data(loc, members) for loc in locs}
            rs_df = pwv[location].kind[lookup].data
            removed_df = pwv[location].kind[lookup].data_removed
            ax = fig.add_subplot(1, 1, 1)
            ax.scatter(rs_df.dt, rs_df.pwv, c="k", s=2, label="Not Filtered")
            ax.set_ylim([-5, 130])
            ax.set_title(f"{location}: {lookup}")
            ax.scatter(removed_df.dt, removed_df.pwv, c="r", s=2, label="Filtered")
            ax.legend()
            print(f"{lookup}:", rs_df.pwv.count())
            plt.show()
        except Exception as e:
            print(e)
# %% Parquet for LS
locs = ["Legazpi City", "Cebu City", "Davao City"]
members = ["RS-PWV", "SN-NMR-PWV", "ERA5-NMR-PWV", "ERA5-Lv"]
pwv = {loc: data(loc, members) for loc in locs}

for loc in locs:
    for member in members:
        pwv[loc].kind[member].data.to_parquet(
            f"/home/kwaynas/Github/Physics Thesis/Data/Lomb-Scargle Parquets/{loc}_{member}.parquet"
        )
# %% Error Analysis and Plotting (run main before this) (add plots to appendix, fix x-axis labels)
total_df = pd.DataFrame()
for loc in locs:
    ref_df = pwv[loc].kind["RS-PWV"].data[["dt", "pwv"]]
    errors_list = []

    for member in members[1:]:
        target_df = pwv[loc].kind[member].data[["dt", "pwv"]]
        merged_df = pd.merge(
            ref_df, target_df, how="inner", on="dt", suffixes=["_ref", "_target"]
        ).dropna()
        errors_list.append(calculate_errors(merged_df, loc=loc, method=member))
    errors_df = pd.DataFrame(
        errors_list, columns=["Location", "Method", "r", "MAE", "MBE", "RMSE", "KGE"]
    )

    total_df = pd.concat([total_df, errors_df])
total_df = total_df.set_index("Method").sort_index(ascending=False)
print(total_df[["Location", "MBE", "MAE", "RMSE", "KGE"]].to_latex(float_format="%.4f"))

# %% Seasonal Mann-Kendall Test: Hirsch, R.M., Slack, J.R. and Smith, R.A. (1982)

for loc in locs:
    for member in members[1:-1]:
        try:
            df = pwv[loc].kind[member].data[["dt", "pwv"]].dropna()
            df["dt_num"] = df["dt"].apply(lambda d: d.toordinal())
            res = mk.seasonal_test(df.pwv, period=1)
            plt.scatter(df.dt, df.pwv, c="k", s=2, label=f"{member} Data")
            y = res.intercept + res.slope * df.index.to_numpy()
            plt.plot(
                df.dt,
                y,
                color="r",
                label=f"y = {res.slope:.4f}x + {res.intercept:.4f}: {res.trend}",
            )
            plt.xticks(rotation=15)
            plt.legend()
            plt.ylim([0, 90])
            plt.title(f"{loc}: {member}")
            plt.show()
            # print(f'{loc}\t{member}\t\ty = {res.slope:.4f}x + {res.intercept:.4f}: {res.trend}')

        except:
            print(f"error in {member}")

# %% Regional Mann-Kendall Test: Hirsch (1982) proposed seasonal mk test, Helsel, D.R. and Frans, L.M., (2006)
for loc in locs:
    for member in members:
        print(loc, member)
        try:
            df = pwv[loc].kind[member].data
            res = mk.regional_test(df.pwv)
            print(f"y = {res.slope}x + {res.intercept}: {a.trend}")

        except:
            print(f"error in {member}")

# %% Correlated Seasonal Mann-Kendal Test: Hipel (1994)
for loc in locs:
    for member in members:
        print(loc, member)
        try:
            df = pwv[loc].kind[member].data
            res = mk.correlated_seasonal_test(df.pwv)
            print(f"y = {res.slope}x + {res.intercept}: {a.trend}")

        except:
            print(f"error in {member}")

# %% Autocorrelation

from statsmodels.graphics.tsaplots import plot_acf

plt.figure(figsize=(10, 5))
plot_acf(df["pwv"].dropna(), lags=50)  # Check correlation up to 50 time steps
plt.title("Autocorrelation Function (ACF) of PWV")
plt.show()

# %% Seasonal Decomposition
from statsmodels.tsa.seasonal import STL


def stl_decomposition(df):
    # STL decomposition with 365-day cycle
    stl = STL(df["pwv"], period=730)
    result = stl.fit()

    # Plot decomposition
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    axes[0].plot(df.dt, df["pwv"], label="Original", color="green")
    axes[0].set_title("Original Series")
    axes[1].plot(df.dt, result.trend, label="Trend", color="red")
    axes[1].set_title("Trend Component")
    axes[2].scatter(df.dt, result.seasonal, label="Seasonality", color="blue")
    axes[2].set_title("Seasonal Component")
    axes[3].scatter(df.dt, result.resid, label="Residuals", color="black")
    axes[3].set_title("Residual Component")
    plt.xlabel("Date")
    plt.tight_layout()
    plt.show()
    result_trend = mk.original_test(result.trend.dropna())
    print(result_trend)


for loc in locs:
    for member in members:
        print(loc, member)
        try:
            df = pwv[loc].kind[member].data.dropna()
            stl_decomposition(df)
        except:
            print(f"error in {member}")
# %% Bias Correction using Fitting Coefficients:
errors_lst = []
errors_lst_new = []
for loc in locs:
    ref_df = pwv[loc].kind["RS-PWV"].data[["dt", "pwv"]]
    for member in members[1:]:
        try:
            target_df = pwv[loc].kind[member].data[["dt", "pwv"]]
            merged_df = pd.merge(
                ref_df, target_df, how="inner", on="dt", suffixes=["_ref", "_target"]
            ).dropna()
            errors_lst.append(calculate_errors(merged_df, loc=loc, method=member))
            slope, intercept, r, p, sterr = linregress(
                x=merged_df.pwv_target, y=merged_df.pwv_ref
            )
            merged_df["pwv_corrected"] = (merged_df["pwv_target"] * slope) + intercept

            fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 5))

            axes[0].scatter(merged_df.dt, merged_df.pwv_ref, s=2, label="RS", c="k")
            axes[0].scatter(
                merged_df.dt, merged_df.pwv_target, s=2, label="Raw PWV", c="r"
            )
            axes[0].legend()
            axes[0].set_title(f"{loc}: RS-PWV vs {member}")
            axes[0].set_ylabel("PWV [mm]")

            target_df = merged_df[["dt", "pwv_corrected"]].rename(
                columns={"pwv_corrected": "pwv"}
            )
            merged_df_new = pd.merge(
                ref_df, target_df, how="inner", on="dt", suffixes=["_ref", "_target"]
            ).dropna()
            errors_lst_new.append(
                calculate_errors(merged_df_new, loc=loc, method=member)
            )

            axes[1].scatter(merged_df.dt, merged_df.pwv_ref, s=2, label="RS", c="k")
            axes[1].scatter(
                merged_df.dt, merged_df.pwv_corrected, s=2, label="Corrected PWV", c="b"
            )
            axes[1].legend()
            axes[1].set_title(f"{loc}: RS-PWV vs {member}: Corrected")
            axes[1].set_ylabel("PWV [mm]")

            axes[2].scatter(
                merged_df.dt, merged_df.pwv_target, s=2, label="Raw PWV", c="r"
            )
            axes[2].scatter(
                merged_df.dt, merged_df.pwv_corrected, s=2, label="Corrected PWV", c="b"
            )
            axes[2].legend()
            axes[2].set_title(f"{loc}: Raw vs Corrected")
            axes[2].set_ylabel("PWV [mm]")
            plt.show()
        except:
            pass
errors_df = (
    pd.DataFrame(
        errors_lst, columns=["Location", "Method", "r", "MAE", "MBE", "RMSE", "KGE"]
    )
    .set_index("Method")
    .sort_index(ascending=False)
)
errors_df_new = (
    pd.DataFrame(
        errors_lst_new, columns=["Location", "Method", "r", "MAE", "MBE", "RMSE", "KGE"]
    )
    .set_index("Method")
    .sort_index(ascending=False)
)
# errors_df = errors_df[['Location', 'MBE', 'MAE', 'RMSE', 'KGE']]
# errors_df_new = errors_df_new[['Location', 'MBE', 'MAE', 'RMSE', 'KGE']]

# print(errors_df.to_latex(float_format='%.4f'))
# %% Bias Correction using MBE:
print("MBE")
for loc in locs:
    ref_df = pwv[loc].kind["RS-PWV"].data[["dt", "pwv"]]
    for member in members[1:]:
        try:
            target_df = pwv[loc].kind[member].data[["dt", "pwv"]]
            merged_df = pd.merge(
                ref_df, target_df, how="inner", on="dt", suffixes=["_ref", "_target"]
            ).dropna()
            errors_df = calculate_errors(merged_df)

            merged_df["pwv_corrected"] = merged_df["pwv_target"] - errors_df["MBE"]

            # fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10,5))

            # axes[0].scatter(merged_df.dt, merged_df.pwv_ref, s=2, label='RS', c='k')
            # axes[0].scatter(merged_df.dt, merged_df.pwv_target, s=2, label='Raw PWV', c='r')
            # axes[0].legend()
            # axes[0].set_title(f'{loc}: RS-PWV vs {member}')
            # axes[0].set_ylabel('PWV [mm]')

            # axes[1].scatter(merged_df.dt, merged_df.pwv_ref, s=2, label='RS', c='k')
            # axes[1].scatter(merged_df.dt, merged_df.pwv_corrected, s=2, label='Corrected PWV', c='b')
            # axes[1].legend()
            # axes[1].set_title(f'{loc}: RS-PWV vs {member}: Corrected')
            # axes[1].set_ylabel('PWV [mm]')

            # plt.show()

            target_df = merged_df[["dt", "pwv_corrected"]].rename(
                columns={"pwv_corrected": "pwv"}
            )
            merged_df_new = pd.merge(
                ref_df, target_df, how="inner", on="dt", suffixes=["_ref", "_target"]
            ).dropna()
            errors_df_new = calculate_errors(merged_df_new)
            print("Location \t Type \t\t MAE \t\t MBE \t\t RMSE \t\t KGE")
            print(
                f"{loc} \t {member} \t {errors_df['MAE']:.4f} \t {errors_df['MBE']:.4f} \t {errors_df['RMSE']:.4f} \t {errors_df['KGE']:.4f} \\\\"
            )
            print(
                f"{loc} \t {member} \t {errors_df_new['MAE']:.4f} \t {errors_df_new['MBE']:.4f} \t {errors_df_new['RMSE']:.4f} \t {errors_df_new['KGE']:.4f} \\\\"
            )

        except:
            print(f"error in {member}")


# %% Outliers to latex:

for loc in locs:
    for member in members:
        try:
            df = (
                pwv[loc]
                .kind[member]
                .data_removed_IQR.dropna()[["dt", "pwv"]]
                .set_index("dt")
            )
            print(
                df.to_latex(
                    caption=f"Outlier data points from {loc} for {member}",
                    label=f"App: {loc}-{member}",
                    float_format="%.4f",
                    header=["PWV [mm]"],
                    index=["Timestamp"],
                )
            )
        except Exception as e:
            pass

# %% Pressure and Temperature investigation
members = ["SN-NMR-PWV", "ERA5-NMR-PWV"]
for loc in locs:
    df_rs = pwv[loc].kind["RS-PWV"].data
    df_sn = pwv[loc].kind["SN-NMR-PWV"].surface_data
    df_era5 = pwv[loc].kind["ERA5-NMR-PWV"].surface_data
    merged1 = pd.merge(df_rs, df_era5, on="dt", how="inner", suffixes=["_rs", "_era5"])
    merged2 = pd.merge(df_rs, df_sn, on="dt", how="inner", suffixes=["_rs", "_sn"])
    merged3 = pd.merge(df_sn, df_era5, on="dt", how="inner", suffixes=["_sn", "_era5"])
    fig, axes = plt.subplots(3, 1, figsize=(10, 5))

    slope, intercept, r, p, sterr = linregress(x=merged1.t_s_era5, y=merged1.t_s_rs)
    x_diag = np.linspace(0, 100)
    y_diag = x_diag
    x_bfl = np.linspace(0, 100)
    y_bfl = slope * x_bfl + intercept
    axes[0].scatter(merged1.t_s_era5, merged1.t_s_rs, s=1, c="k")
    axes[0].plot(x_diag, y_diag, "r", label="y = x")
    axes[0].plot(
        x_bfl, y_bfl, "b--", label=f"y = {slope:.2f}x + {np.abs(intercept):.2f}"
    )

    axes[0].set_xlim([20, 40])
    axes[0].set_ylim([20, 40])
    axes[0].legend()
    axes[0].set_title("RS-ERA5")

    slope, intercept, r, p, sterr = linregress(x=merged2.t_s_sn, y=merged2.t_s_rs)
    x_diag = np.linspace(0, 100)
    y_diag = x_diag
    x_bfl = np.linspace(0, 100)
    y_bfl = slope * x_bfl + intercept
    axes[1].scatter(merged2.t_s_sn, merged2.t_s_rs, s=1, c="k")
    axes[1].plot(x_diag, y_diag, "r", label="y = x")
    axes[1].plot(
        x_bfl, y_bfl, "b--", label=f"y = {slope:.2f}x + {np.abs(intercept):.2f}"
    )

    axes[1].set_xlim([20, 40])
    axes[1].set_xlim([20, 40])
    axes[1].legend()
    axes[1].set_title("RS-SN")

    slope, intercept, r, p, sterr = linregress(x=merged3.t_s_era5, y=merged3.t_s_sn)
    x_diag = np.linspace(0, 100)
    y_diag = x_diag
    x_bfl = np.linspace(0, 100)
    y_bfl = slope * x_bfl + intercept
    axes[2].scatter(merged3.t_s_era5, merged3.t_s_sn, s=1, c="k")
    axes[2].plot(x_diag, y_diag, "r", label="y = x")
    axes[2].plot(
        x_bfl, y_bfl, "b--", label=f"y = {slope:.2f}x + {np.abs(intercept):.2f}"
    )

    axes[2].set_xlim([950, 1050])
    axes[2].set_ylim([950, 1050])
    axes[2].legend()
    axes[2].set_title("SN-ERA5")
    fig.set_tight_layout(True)
    plt.suptitle(loc)
    plt.show()
# %% Seasonal Variation
members = ["RS-PWV", "SN-NMR-PWV", "ERA5-NMR-PWV", "ERA5-Lv"]
fig, ax = plt.subplots(3, 1, sharex=True, sharey=True)
colors = ["k", "b", "r", "g"]
for i, loc in enumerate(locs):
    for j, member in enumerate(members):
        df = pwv[loc].kind[member].data[["dt", "pwv"]].dropna()
        df_grp = df.groupby(df.dt.dt.month).mean()
        ax[i].plot(df_grp.index, df_grp.pwv, colors[j], label=member)
        ax[i].set_title(loc)
        ax[i].get_xaxis().set_ticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        ax[i].set_xticklabels(
            [
                "Jan",
                "Feb",
                "Mar",
                "Apr",
                "May",
                "Jun",
                "Jul",
                "Aug",
                "Sep",
                "Oct",
                "Nov",
                "Dec",
            ]
        )
        ax[i].set_ylabel("PWV")
        ax[i].set_ylim([30, 70])
        ax[i].legend(loc="upper right")
        ax[i].grid(True)
fig.set_tight_layout(True)
plt.suptitle("Seasonal Variation")
plt.show()

# %% Pressure and Temperature Analysis
columns = ["p_s", "t_s"]
members = ["SN-NMR-PWV", "ERA5-NMR-PWV"]
labels = ["Pressure", "Temperature"]
for member in members:
    fig, ax = plt.subplots(3, 2)
    for i, loc in enumerate(locs):
        for j, column in enumerate(columns):
            rs_df = pwv[loc].kind["RS-PWV"].data[["dt", column]].dropna()
            target_df = pwv[loc].kind[member].data[["dt", column]].dropna()
            merged_df = pd.merge(
                rs_df, target_df, on="dt", how="inner", suffixes=["_rs", "_target"]
            )

            slope, intercept, r, p, sterr = linregress(
                x=merged_df[f"{column}_target"], y=merged_df[f"{column}_rs"]
            )
            bounds = [
                merged_df[f"{column}_target"].min(),
                merged_df[f"{column}_target"].max(),
            ]
            x_ref = np.arange(*bounds)
            y_ref = x_ref
            x_bfl = x_ref
            y_bfl = intercept + slope * x_bfl
            ax[i][j].scatter(
                merged_df[f"{column}_target"], merged_df[f"{column}_rs"], c="k", s=1
            )
            ax[i][j].plot(x_ref, y_ref, "k--")
            ax[i][j].plot(x_bfl, y_bfl, "b--")
            ax[i][j].set_ylabel(f"RS {labels[j]}")
            ax[i][j].set_xlabel(f"{member.split('-')[0]} {labels[j]}")
            ax[i][j].set_title(f"{loc} {labels[j]}")
            ax[i][j].text(
                bounds[1],
                bounds[0],
                f"y = {slope:.2f}x + {np.abs(intercept):.2f}",
                color="b",
            )
            # ax[i][j].legend()
            ax[i][j].set_ylim([bounds[0], bounds[1]])
            ax[i][j].set_xlim([bounds[0], bounds[1]])
    fig.set_tight_layout(True)
# %% RS-GNSS comparison
for i, loc in enumerate(locs):
    pwv_rs = pwv[loc].kind["RS-PWV"].data
    pwv_sn = pwv[loc].kind["SN-NMR-PWV"].data
    merged = pd.merge(pwv_rs, pwv_sn, on="dt", how="inner", suffixes=["_rs", "_sn"])

    plt.scatter(merged.dt, merged.pwv_rs, c="k", s=1, label="RS")
    plt.scatter(merged.dt, merged.pwv_sn, c="r", s=1, label="SN")
    plt.legend()
    plt.title(f"{loc} PWV")
    plt.show()

    plt.scatter(merged.dt, merged.p_s_rs, c="k", s=1, label="RS")
    plt.scatter(merged.dt, merged.p_s_sn, c="r", s=1, label="SN")
    plt.legend()
    plt.title(f"{loc} Pressure")
    plt.show()

    plt.scatter(merged.dt, merged.t_s_rs, c="k", s=1, label="RS")
    plt.scatter(merged.dt, merged.t_s_sn, c="r", s=1, label="SN")
    plt.legend()
    plt.title(f"{loc} Temperature")
    plt.show()
# %% RS-ERA5 comparison
for loc in locs:
    pwv_rs = pwv[loc].kind["RS-PWV"].data
    pwv_era5 = pwv[loc].kind["ERA5-NMR-PWV"].data
    merged = pd.merge(pwv_rs, pwv_era5, on="dt", how="inner", suffixes=["_rs", "_era5"])

    plt.scatter(merged.dt, merged.pwv_rs, c="k", s=1, label="RS")
    plt.scatter(merged.dt, merged.pwv_era5, c="b", s=1, label="ERA5")
    plt.legend()
    plt.title(f"{loc} PWV")
    plt.show()

    plt.scatter(merged.dt, merged.p_s_rs, c="k", s=1, label="RS")
    plt.scatter(merged.dt, merged.p_s_era5, c="b", s=1, label="ERA5")
    plt.legend()
    plt.title(f"{loc} Pressure")
    plt.show()

    plt.scatter(merged.dt, merged.t_s_rs, c="k", s=1, label="RS")
    plt.scatter(merged.dt, merged.t_s_era5, c="b", s=1, label="ERA5")
    plt.legend()
    plt.title(f"{loc} Temperature")
    plt.show()


# %% Correlation Matrix to latex
def histogram(
    df,
    members,
    loc,
    cnt,
    fs,
    fig,
    texts,
    titles,
    col_num,
    row_num,
    ylim_max=600,
    xlim_max=90,
    vlines_max=390,
):
    count = cnt.__next__()
    mean = df.pwv.mean()
    median = df.pwv.median()

    # ax = fig.add_subplot(len(members), len(members), count)
    # n, bins, patches= ax.hist(df.pwv, color='white', ec='black', bins=20,lw=1)
    # ax.set_xlabel('PWV [mm]', fontsize=fs)
    # ax.get_xaxis().set_ticks([0, 20., 40., 60., 80.])
    # ax.yaxis.set_major_locator(ticker.MultipleLocator(100))
    # ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda val, pos: f'{int(val/100)}'))
    # ax.yaxis.get_offset_text().set_visible(False)
    # ax.get_yaxis().set_ticks([0,100., 200., 300., 400., 500.])
    # ax.text(0.1, 1.03, r'$\times 10^{2}$', transform=ax.transAxes,
    #         ha='center', va='bottom', fontsize=fs-6, clip_on=False)
    # ax.tick_params(axis='both', which='major', labelsize=fs)
    # ax.set_ylim([0, ylim_max])
    # ax.set_xlim([0, xlim_max])
    # ax.vlines(mean, 0, vlines_max, color='r', lw=1, label=rf'$\mu$ = {mean:.2f}')
    # ax.vlines(median, 0, vlines_max, color='b', lw=1, label=rf'$\tilde{{x}}$ = {median:.2f}', linestyles='dashed')
    # txt1 = f'$\mu$ = {mean:.2f}'
    # txt2 = f'\n$\\tilde{{x}}$ = {median:.2f}'
    # ax.text(xlim_max*5/9, ylim_max* 7.8/9, txt1, fontsize=fs-2, ha='center', va='center', color='r')
    # ax.text(xlim_max*5/9, ylim_max* 7/9, txt2, fontsize=fs-2, ha='center', va='center', color='b')
    # ax.text(xlim_max*1.1/9, ylim_max*(8/9), f'({texts[count-1]})', fontsize=fs, ha='center', va='center', weight='bold')
    # if count == 1:
    #     ax.set_title(titles[row_num], fontsize=fs)
    #     ax.set_ylabel(f'{titles[col_num]}\n', fontsize=fs)
    #     fig.text(0.047, 0.85, 'Count', fontsize=fs, rotation=90, ha='center', va='center')
    # else:
    #     ax.set_ylabel('Count', fontsize=fs)

    return [loc, row, mean, median]


def scatterplot(
    col_df,
    row_df,
    row,
    col,
    members,
    loc,
    cnt,
    fs,
    fig,
    texts,
    titles,
    row_num,
    ylim_max=90,
    xlim_max=90,
):
    count = cnt.__next__()
    scatter_df = pd.merge(
        row_df, col_df, on="dt", how="inner", suffixes=["_row", "_col"]
    )
    slope, intercept, r, p, sterr = linregress(
        x=scatter_df.pwv_row, y=scatter_df.pwv_col
    )

    # ax = fig.add_subplot(len(members), len(members), count)
    # ax.scatter(scatter_df.pwv_row, scatter_df.pwv_col, s=5, c='k', marker='.')

    # x_diag = np.linspace(0, xlim_max)
    # y_diag = x_diag
    # x_bfl = np.linspace(scatter_df.pwv_row.min() - 5, scatter_df.pwv_row.max() + 5)
    # y_bfl = slope * x_bfl + intercept
    # ax.plot(x_diag, y_diag, 'k--', alpha=0.5)
    # if intercept < 0:
    #     txt = f'y = {slope:.2f}x – {np.abs(intercept):.2f}'
    #     ax.plot(x_bfl, y_bfl, 'r', label=txt)
    # else:
    #     txt = f'y = {slope:.2f}x + {np.abs(intercept):.2f}'
    #     ax.plot(x_bfl, y_bfl, 'r', label=txt)

    # ax.set_ylim([0, ylim_max])
    # ax.set_xlim([0, xlim_max])
    # ax.get_yaxis().set_ticks([0, 20., 40., 60., 80.])
    # ax.get_xaxis().set_ticks([0, 20., 40., 60., 80.])
    # ax.set_ylabel('PWV [mm]', fontsize=fs)
    # ax.set_xlabel('PWV [mm]', fontsize=fs)
    # ax.tick_params(axis='both', which='major', labelsize=fs)
    # ax.text(xlim_max*8.8/9, ylim_max*0.7/9, txt, fontsize=fs-4, ha='right', va='center', color='r')
    # ax.text(xlim_max*1.1/9, ylim_max*8/9, f'({texts[count-1]})', fontsize=fs, ha='center', va='center', weight='bold')
    # if count < len(members) + 1:
    #     ax.set_title(titles[row_num], fontsize=fs)

    return [loc, row, col, slope, intercept]


def r_score(
    col_df, row_df, row, col, members, loc, cnt, fs, fig, titles, col_num, row_num
):
    count = cnt.__next__()

    corr_df = pd.merge(row_df, col_df, on="dt", how="inner", suffixes=["_row", "_col"])
    y_true = corr_df.pwv_row.values
    y_pred = corr_df.pwv_col.values
    r_val, p_val = pearsonr(y_true, y_pred)

    # ax = fig.add_subplot(len(members), len(members), count)
    # ax.text(0.5, 0.5, f'r = {r_val:.4f}', fontsize=fs+2, ha='center', va='center', transform=ax.transAxes)
    # ax.text(1.1/9, 8/9, f'({texts[count-1]})', fontsize=fs, ha='center', va='center', weight='bold')
    # ax.get_xaxis().set_ticks([])
    # ax.get_yaxis().set_ticks([])
    # if col_num == 0:
    #     ax.set_ylabel(f'{titles[row_num]}\n\n', fontsize=fs)

    return [loc, row, col, r_val, p_val]


fs = 18
titles = ["RS-PWV", "SN-GNSS-PWV", "ERA5-GNSS-PWV", "ERA5-PRF-PWV"]
locs_proper = ["Legazpi City", "Mactan, Cebu", "Davao City"]
texts = lc
cnt = count()

hist_lst, scat_lst, r_lst = [], [], []
for i, loc in enumerate(locs):
    # fig, ax = plt.subplots(len(members), len(members), figsize=[16,16])
    fig = 1
    cnt = count(start=1, step=1)
    for col_num, col in enumerate(members):
        col_df = pwv[loc].kind[col].data[["dt", "pwv"]].dropna()
        for row_num, row in enumerate(members):
            row_df = pwv[loc].kind[row].data[["dt", "pwv"]].dropna()

            if col_num == row_num:  # histogram
                hist_lst.append(
                    histogram(
                        col_df,
                        members,
                        loc,
                        cnt,
                        fs,
                        fig,
                        texts,
                        titles,
                        col_num,
                        row_num,
                    )
                )
            elif col_num < row_num:  # scatterplot
                scat_lst.append(
                    scatterplot(
                        col_df,
                        row_df,
                        row,
                        col,
                        members,
                        loc,
                        cnt,
                        fs,
                        fig,
                        texts,
                        titles,
                        row_num,
                    )
                )
            elif col_num > row_num:  # r-score
                r_lst.append(
                    r_score(
                        col_df,
                        row_df,
                        row,
                        col,
                        members,
                        loc,
                        cnt,
                        fs,
                        fig,
                        titles,
                        col_num,
                        row_num,
                    )
                )

hist_df = pd.DataFrame(hist_lst, columns=["Location", "member", "mean", "median"])
scat_df = pd.DataFrame(
    scat_lst, columns=["Location", "Method", "member_y", "slope", "intercept"]
)
scat_df = scat_df.loc[scat_df.member_y == "RS-PWV"][
    ["Location", "Method", "slope", "intercept"]
]
r_df = pd.DataFrame(r_lst, columns=["Location", "member_x", "Method", "r", "p"])
r_df = r_df.loc[r_df.member_x == "RS-PWV"][["Location", "Method", "r"]]

print(hist_df.to_latex(float_format="%.4f"))
print(scat_df.to_latex(float_format="%.4f"))
print(r_df.to_latex(float_format="%.4f"))
# %% PWV Plotting
colors = ["r", "g", "b"]
for loc in locs:
    rs_df = pwv[loc].kind["RS-PWV"].data.dropna()
    for i, member in enumerate(members[1:]):
        df = pwv[loc].kind[member].data.dropna()
        plt.scatter(rs_df.dt, rs_df.pwv, c="k", s=1, label="RS-PWV")
        plt.scatter(df.dt, df.pwv, c="r", s=1, label=member)
        plt.title(loc)
        plt.legend()
        plt.show()
# %% Table of coefficients to latex
coef_df = pd.DataFrame()
total_df = pd.DataFrame()
for loc in locs:
    ref_df = pwv[loc].kind["RS-PWV"].data[["dt", "pwv"]].dropna()
    coef_list = []
    for member in members[1:]:
        target_df = pwv[loc].kind[member].data[["dt", "pwv"]].dropna()
        merged = pd.merge(
            target_df, ref_df, on="dt", how="inner", suffixes=["_target", "_ref"]
        )
        slope, intercept, r, p, sterr = linregress(
            x=merged.pwv_target, y=merged.pwv_ref
        )
        coef_list.append([loc, member, slope, intercept, r, p])
    coef_df = pd.DataFrame(
        coef_list, columns=["Location", "Method", "slope", "intercept", "r", "p"]
    )
    total_df = pd.concat([total_df, coef_df])
total_df = total_df.set_index("Method").sort_index(ascending=False)
print(total_df[["Location", "slope", "intercept"]].to_latex(float_format="%.4f"))
# %% Correlation Matrix Corrected
fs = 18
locs = ["Legazpi City", "Cebu City", "Davao City"]
locs_proper = ["Legazpi City", "Mactan, Cebu", "Davao City"]
fnames = ["Legazpi_Corr", "Mactan_Corr", "Davao_Corr"]
# locs = ['Cebu City']
cols = ["RS-PWV", "SN-NMR-PWV", "ERA5-NMR-PWV", "ERA5-Lv"]
titles = ["RS-PWV", "SN-GNSS-PWV", "ERA5-GNSS-PWV", "ERA5-PRF-PWV"]
texts = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p"]
rows = cols
bounds = 90
for h, loc in enumerate(locs):
    count = 0
    dict_PWV = {col: PWV(col, loc) for col in cols}
    fig = plt.figure(figsize=[12, 12], dpi=100)
    for i, col in enumerate(cols):
        for j, row in enumerate(rows):
            row_df = dict_PWV[row].data[["dt", "pwv"]].dropna()
            col_df = dict_PWV[col].data[["dt", "pwv"]].dropna()

            count += 1
            if col == row:  # Histogram
                col_df.to_parquet(
                    f"/home/kwaynas/Github/Physics Thesis/Data/Lomb-Scargle Parquets/{loc}-{col}.parquet"
                )
                mean = col_df.pwv.mean()
                median = col_df.pwv.median()
                ax = fig.add_subplot(len(cols), len(cols), count)
                n, bins, patches = ax.hist(
                    col_df.pwv, color="white", ec="black", bins=20, lw=1
                )

                hist_max = np.max(n) + 50
                ax.set_xlabel("PWV [mm]", fontsize=fs)
                # ax.ticklabel_format(axis='y', style='scientific', scilimits=(0, 0))
                # ax.get_yaxis().set_ticks([0, 100., 200., 300., 400., 500.])
                ax.get_xaxis().set_ticks([0, 20.0, 40.0, 60.0, 80.0])
                ax.yaxis.set_major_locator(ticker.MultipleLocator(100))

                # Format tick labels by dividing by 100.
                ax.yaxis.set_major_formatter(
                    ticker.FuncFormatter(lambda val, pos: f"{int(val / 100)}")
                )
                ax.yaxis.get_offset_text().set_visible(False)
                ax.get_yaxis().set_ticks([0, 100.0, 200.0, 300.0, 400.0, 500.0])

                # Annotate the multiplier "×10²" on the top of the y-axis.
                ax.text(
                    0.1,
                    1.03,
                    r"$\times 10^{2}$",
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=fs - 6,
                    clip_on=False,
                )
                ax.tick_params(axis="both", which="major", labelsize=fs)
                ax.set_ylim([0, 600])
                ax.set_xlim([0, 90])
                ax.vlines(mean, 0, 390, color="r", lw=1, label=rf"$\mu$ = {mean:.2f}")
                ax.vlines(
                    median,
                    0,
                    390,
                    color="b",
                    lw=1,
                    label=rf"$\tilde{{x}}$ = {median:.2f}",
                    linestyles="dashed",
                )
                # ax.legend(fontsize=fs-5, loc='upper right', fancybox=True, markerfirst=False)
                txt1 = f"$\mu$ = {mean:.2f}"
                txt2 = f"\n$\\tilde{{x}}$ = {median:.2f}"
                ax.text(
                    bounds * 5 / 9,
                    600 * 7.8 / 9,
                    txt1,
                    fontsize=fs - 2,
                    ha="center",
                    va="center",
                    color="r",
                )
                ax.text(
                    bounds * 5 / 9,
                    600 * 7 / 9,
                    txt2,
                    fontsize=fs - 2,
                    ha="center",
                    va="center",
                    color="b",
                )
                ax.text(
                    bounds * 1.1 / 9,
                    600 * (8 / 9),
                    f"({texts[count - 1]})",
                    fontsize=fs,
                    ha="center",
                    va="center",
                    weight="bold",
                )
                if count == 1:
                    ax.set_title(titles[j], fontsize=fs)
                    ax.set_ylabel(f"{titles[i]}\n", fontsize=fs)
                    fig.text(
                        0.047,
                        0.85,
                        "Count",
                        fontsize=fs,
                        rotation=90,
                        ha="center",
                        va="center",
                    )
                else:
                    ax.set_ylabel("Count", fontsize=fs)
                # print(loc, col, f'{mean:.4f}', f'({median:.4f})')
            elif j > i:  # Scatterplot
                scatter_df = pd.merge(
                    row_df, col_df, on="dt", how="inner", suffixes=["_row", "_col"]
                )

                slope, intercept, r, p, sterr = linregress(
                    x=scatter_df.pwv_row, y=scatter_df.pwv_col
                )

                scatter_df["pwv_row"] = scatter_df["pwv_row"] * slope + intercept

                x_diag = np.linspace(0, bounds)
                y_diag = x_diag
                x_bfl = np.linspace(
                    scatter_df.pwv_row.min() - 5, scatter_df.pwv_row.max() + 5
                )
                y_bfl = slope * x_bfl + intercept

                ax = fig.add_subplot(len(cols), len(cols), count)
                ax.scatter(
                    scatter_df.pwv_row, scatter_df.pwv_col, s=5, c="k", marker="."
                )
                ax.plot(x_diag, y_diag, "k--", alpha=0.5)
                if intercept < 0:
                    txt = f"y = {slope:.2f}x – {np.abs(intercept):.2f}"
                    ax.plot(x_bfl, y_bfl, "r", label=txt)
                else:
                    txt = f"y = {slope:.2f}x + {np.abs(intercept):.2f}"
                    ax.plot(x_bfl, y_bfl, "r", label=txt)
                ax.set_ylim([0, bounds])
                ax.set_xlim([0, bounds])
                ax.get_yaxis().set_ticks([0, 20.0, 40.0, 60.0, 80.0])
                ax.get_xaxis().set_ticks([0, 20.0, 40.0, 60.0, 80.0])
                # ax.get_yaxis().set_ticks([0, 40., 80., 120., 160.])
                # ax.get_xaxis().set_ticks([0, 20., 40., 60., 80.])
                # ax.get_xaxis().set_ticks([0, 40., 80., 120., 160.])
                ax.set_ylabel("PWV [mm]", fontsize=fs)
                ax.set_xlabel("PWV [mm]", fontsize=fs)
                ax.tick_params(axis="both", which="major", labelsize=fs)
                # ax.legend(loc='lower right',
                #           fontsize=fs-7,
                #           framealpha=0.1,
                #           markerfirst=False)
                ax.text(
                    bounds * 8.8 / 9,
                    bounds * 0.7 / 9,
                    txt,
                    fontsize=fs - 4,
                    ha="right",
                    va="center",
                    color="r",
                )
                ax.text(
                    bounds * 1.1 / 9,
                    8 / 9 * bounds,
                    f"({texts[count - 1]})",
                    fontsize=fs,
                    ha="center",
                    va="center",
                    weight="bold",
                )
                if count < len(cols) + 1:
                    ax.set_title(titles[j], fontsize=fs)

                # print(loc, row, col, f'{slope:.4f}', f'({intercept:.4f})')
            else:  # Correlation Coefficient
                ax = fig.add_subplot(len(cols), len(cols), count)
                corr_df = pd.merge(
                    row_df, col_df, on="dt", how="inner", suffixes=["_row", "_col"]
                )
                y_true = corr_df.pwv_row.values
                y_pred = corr_df.pwv_col.values
                r_val, p_val = pearsonr(y_true, y_pred)
                # print(row, col, r_val, p_val)
                ax.text(
                    0.5,
                    0.5,
                    f"r = {r_val:.4f}",
                    fontsize=fs + 2,
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.text(
                    1.1 / 9,
                    8 / 9,
                    f"({texts[count - 1]})",
                    fontsize=fs,
                    ha="center",
                    va="center",
                    weight="bold",
                )
                ax.get_xaxis().set_ticks([])
                ax.get_yaxis().set_ticks([])
                if j == 0:
                    ax.set_ylabel(f"{titles[i]}\n\n", fontsize=fs)
    fig.suptitle(locs_proper[h], fontsize=fs + 4)
    fig.set_tight_layout(tight=True)
    fpath = f"/home/kwaynas/Github/Physics Thesis/Results/Correlation Matrix Defense/{fnames[h]}.png"
    # fig.savefig(fpath ,dpi=300, format='png')
    # plt.subplots_adjust(wspace=0.5, hspace=0.5)
    plt.show()

# %% Lomb Scargle Periodogram
for loc in locs:
    for member in members:
        cnt = count()
        a = pwv["Legazpi City"].kind["RS-PWV"].data[["dt", "pwv"]].dropna()
        t = (
            (a.dt - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s") - 1420070400
        ) / 86400
        y = a.pwv
        # Compute the periodogram and detect peaks
        freq, power, peaks_idx, peaks_freq, peaks_power = (
            compute_ls_periodogram_and_peaks(
                t, y, samples_per_peak=100, peak_prominence=0.025
            )
        )

        # Convert frequencies to periods for easier interpretation (period = 1 / frequency)
        periods = 1 / freq
        peak_periods = 1 / peaks_freq

        # Plot the Lomb-Scargle periodogram and mark the detected peaks
        plt.figure(figsize=(10, 6))
        plt.plot(periods, power, "k", label="Lomb-Scargle Power")
        for peak in peak_periods[:2]:
            plt.vlines(
                peak, 0, 1, colors="k", linestyles="dashdot", label=f"{peak:.2f}"
            )
        # plt.scatter(peak_periods, peaks_power, color='red', label='Detected Peaks')
        plt.xlabel("Period (days)")
        plt.ylabel("Power")
        plt.title(f"{loc} {member}")
        plt.legend()
        plt.xlim([10, 730])
        plt.ylim(0, 1)
        # plt.gca().invert_xaxis()  # Optionally invert x-axis so shorter periods are on the right
        plt.show()

        # Print out the peak periods and their corresponding power values
        for period, pwr in zip(peak_periods, peaks_power):
            if cnt.__next__() == 2:
                break
            print(f"Peak at period = {period:.2f} days with power = {pwr:.4f}")


# %% GNSS Stations Map

m = Basemap(
    projection="merc",
    llcrnrlat=5,
    urcrnrlat=25,
    llcrnrlon=115,
    urcrnrlon=135,
    resolution="f",
)

# Draw coastlines and countries
m.drawcoastlines(color="gray")
m.drawcountries()
m.drawmapboundary(fill_color="aqua")
m.fillcontinents(color="lightgreen", lake_color="aqua")
parallels = range(5, 30, 5)
meridians = range(115, 140, 5)
m.drawparallels(
    parallels, labels=[True, False, False, False], fontsize=10, color="gray"
)
m.drawmeridians(
    meridians, labels=[False, False, False, True], fontsize=10, color="gray"
)

lats = [Source("Synoptic", loc).lat_syn for loc in locs]
lons = [Source("Synoptic", loc).lon_syn for loc in locs]
x, y = m(lons, lats)
texts = ["Legazpi City", "Mactan", "Davao City"]
for i, text in enumerate(texts):
    plt.text(x[i] + 40000, y[i], text)
plt.scatter(x, y, c="k", marker="o", zorder=5)
plt.xlabel("Longitude", labelpad=15)
plt.ylabel("Latitude", labelpad=30)
plt.tight_layout()
# Show the map
plt.savefig(
    "/home/kwaynas/Github/Physics Thesis/Results/Stations Map.png",
    dpi=300,
    format="png",
)
plt.show()
# %%

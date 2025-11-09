# 🌦️ PWV Analysis and Visualization in the Philippines  
**Using ERA5, GNSS, and Synoptic Data**

## 📘 Overview
This project focuses on the **visualization and analysis of Precipitable Water Vapor (PWV)** across the Philippines by integrating data from **ERA5 reanalysis**, **GNSS stations**, and **Synoptic weather observations**.  
PWV is a key atmospheric variable influencing weather patterns, rainfall, and climate studies. By combining satellite-derived, ground-based, and model-based datasets, this project aims to provide a comprehensive spatiotemporal view of moisture distribution in the Philippine atmosphere.

---

## 🛰️ Data Sources

| Source | Description | Access Link |
|--------|--------------|-------------|
| **ERA5** | Global reanalysis dataset providing hourly estimates of atmospheric variables. | [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/cdsapp#!/dataset/reanalysis-era5-single-levels) |
| **GNSS** | Ground-based Global Navigation Satellite System data used to derive PWV through tropospheric delay analysis. | [Philippine GNSS Network / IGS Stations](https://www.igs.org/network/) |
| **Synoptic** | Surface meteorological observations (temperature, pressure, humidity) used for validation and correlation. | [PAGASA Synoptic Data](https://bagong.pagasa.dost.gov.ph/) |

---

## 🎯 Objectives
- Extract and preprocess ERA5, GNSS, and Synoptic datasets for the Philippines.
- Derive and compare PWV values from multiple data sources.
- Visualize spatial and temporal trends of PWV across regions.
- Evaluate correlation between GNSS-PWV and ERA5/Synoptic PWV estimates.
- Support atmospheric and hydrometeorological research in the Philippines.

---

## 🧮 Methods

1. **ERA5 Data Extraction**
   - Retrieve total column water vapor (TCWV) and related parameters.
   - Interpolate data to match GNSS station locations.

2. **GNSS PWV Derivation**
   - Convert Zenith Total Delay (ZTD) to PWV using surface temperature and pressure data.
   - Apply station-based calibration and filtering.

3. **Synoptic Data Integration**
   - Use meteorological variables (pressure, temperature, humidity) to compute reference PWV.
   - Validate GNSS- and ERA5-based PWV against observed data.

4. **Visualization & Analysis**
   - Generate time series, correlation plots, and spatial maps.
   - Assess seasonal and regional PWV variability.

---

## 📊 Sample Outputs

- Time series comparison of ERA5, GNSS, and Synoptic PWV  
- Correlation scatter plots between sources  
- Monthly average PWV distribution maps  
- Interactive maps (optional: using Plotly or Folium)

---

## 🧠 Technologies Used

- **Python** (NumPy, Pandas, xarray, matplotlib, cartopy, plotly)
- **Jupyter Notebook** for exploratory analysis
- **CDS API** for ERA5 data retrieval
- **Data visualization:** `matplotlib`, `seaborn`, `plotly`

---

## 📈 Example Visualizations

| Example | Description |
|----------|--------------|
| 🌍 PWV Map | Spatial distribution of PWV across the Philippines |
| 📆 Time Series | PWV variability at selected GNSS stations |
| 📊 Correlation Plot | Comparison between GNSS-PWV and ERA5 PWV |

---

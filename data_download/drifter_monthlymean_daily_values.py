"""Python script to go from monthly climatology to interpolating it to daily values to be used on the Forecasting. 
This assigns the date of 2024 to the dim of time. need to change to differant years or repeat for multiple years.

"""

import xarray as xr
import pandas as pd
import numpy as np
import functions.settings as settings 

ds = xr.open_dataset(settings.DATA_DIR / "drifter_monthlymeans.nc")

# Rename dimension
ds = ds.rename({"ClimatologicalMonth": "time"})

# --- Build multi-year tiled climatology ---
# We tile from 2020 through 2026 to ensure full interpolation coverage
# at both ends of the 2021-2026 target range

year_datasets = []
for year in range(2020, 2027): 
    ds_year = ds.copy()
    # Assign mid-month timestamps for this year
    clim_time = pd.date_range(f"{year}-01-01", periods=12, freq="MS") + pd.Timedelta(days=14)
    ds_year["time"] = clim_time
    year_datasets.append(ds_year)

# Concatenate all years into one continuous dataset
ds_tiled = xr.concat(year_datasets, dim="time")

# Daily target time: 2021-01-01 through 2026-01-01 inclusive
daily_time = pd.date_range("2021-01-01", "2026-01-01", freq="D")

# Interpolate
ds_daily = ds_tiled.interp(time=daily_time)
ds_daily = ds_daily.rename({"U": "uo", "V": "vo"})
ds_daily = ds_daily.transpose('time', 'latitude', 'longitude')

ds_daily.to_netcdf(settings.DATA_DIR / "drifter_climatology_daily_values.nc")




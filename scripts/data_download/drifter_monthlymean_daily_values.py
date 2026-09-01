"""Python script to go from monthly climatology to interpolating it to daily values to be used on the Forecasting. 
This assigns the date of 2024 to the dim of time. need to change to differant years or repeat for multiple years.

"""
import functions.settings as settings

def climatology_to_daily(input_file = settings.CLIMATOLOGY_MONTHLY, output_file = settings.CLIMATOLOGY_DAILY, startdate = '2021-01-01', enddate = '2026-01-01'):
    import xarray as xr
    import pandas as pd
    import numpy as np
    import functions.settings as settings 

    ds = xr.open_dataset(input_file)
    print(f'Loaded file: {input_file}')
    # Rename dimension
    ds = ds.rename({"ClimatologicalMonth": "time"})
    startdate = pd.Timestamp(startdate) 
    enddate = pd.Timestamp(enddate) 
    buffer = pd.Timedelta(365, 'days')
    # --- Build multi-year tiled climatology ---
    # We tile from 2020 through 2026 to ensure full interpolation coverage
    # at both ends of the 2021-2026 target range

    year_datasets = []
    for year in range((startdate - buffer).year, (enddate + buffer).year): 
        ds_year = ds.copy()
        # Assign mid-month timestamps for this year
        clim_time = pd.date_range(f"{year}-01-01", periods=12, freq="MS") + pd.Timedelta(days=14)
        ds_year["time"] = clim_time
        year_datasets.append(ds_year)

    # Concatenate all years into one continuous dataset
    ds_tiled = xr.concat(year_datasets, dim="time")

    # Daily target time: 2021-01-01 through 2026-01-01 inclusive
    daily_time = pd.date_range(startdate, enddate, freq="D")

    # Interpolate
    ds_daily = ds_tiled.interp(time=daily_time)
    ds_daily = ds_daily.rename({"U": "uo", "V": "vo"})
    ds_daily = ds_daily.transpose('time', 'latitude', 'longitude')

    ds_daily.to_netcdf(output_file)
    print(f'Saved interpolated Daily values to { output_file}')
    print(f"time: {ds_daily.time.values.min()} to {ds_daily.time.max().values}")
    for var in ds_daily.data_vars:
        n_nans = ds_daily[var].isnull().sum().item()
        print(f"{var}: {n_nans} NaNs")

if __name__ == '__main__':
    import argparse
    args = argparse.ArgumentParser(description= 'Interpolates monthly climatology values onto daily values')
    args.add_argument('--input', help="Input monthly climatology file", default=settings.CLIMATOLOGY_MONTHLY)
    args.add_argument('--output', help="Output daily climatology file", default=settings.CLIMATOLOGY_DAILY)
    args.add_argument('--startdate', help="Output daily climatology file", default='2021-01-01')
    args.add_argument('--enddate', help="Output daily climatology file", default='2026-01-01')
    args = args.parse_args()

    climatology_to_daily(input_file= args.input , output_file= args.output, startdate = args.startdate , enddate= args.enddate)
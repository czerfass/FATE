import numpy as np 
import pandas as pd 
import geopandas as gpd
import functions.funcs as funcs 
import functions.output_functions as opf
import xarray as xr
import os
import functions.settings as settings
import tomllib
import sys 

"""Genrates Regression for forecast errors. Error(qauntile, leadtime, initial_speed_dif, latitude)
"""



def calc_quantile_regression(fc:pd.DataFrame, ds:gpd.GeoDataFrame, output_location,use_var=True, 
                                     use_lat=True, use_speed_dif=True,
                                     maxdate = None):
    fc["Time"] = pd.to_datetime(fc["Time"])
    fc['error_km'] = funcs.haversine_df(fc, "lat_true", "lon_true", "lat_forcast", "lon_forcast")

    ## Unpacking True dFAD data into one list
    longlist = pd.DataFrame({})
    longlist["Time"] = funcs.Column_to_List(ds, "TimeStamp", idlist = False)
    longlist["lats"], longlist["lons"] = funcs.list_of_latlon(ds, False)
    longlist["x_speed"] = funcs.Column_to_List(ds, "x_speed", idlist = False)
    longlist["y_speed"] = funcs.Column_to_List(ds, "y_speed", idlist = False)
    longlist["v_mapped"], longlist["BuoyID"]  =funcs.Column_to_List(ds, "mapped_v", idlist = True)
    longlist["v_mapped_OSCAR"], longlist["BuoyID"]  =funcs.Column_to_List(ds, "mapped_v_oscar", idlist = True)
    longlist["u_mapped"] = funcs.Column_to_List(ds, "mapped_u", idlist = False)
    longlist["u_mapped_OSCAR"] = funcs.Column_to_List(ds, "mapped_u_oscar", idlist = False)
    longlist.Time = pd.to_datetime(longlist.Time)

    merged = opf.merge_forecast_true(fc, longlist)
    merged = opf.add_starttime(merged)
    merged["speed"] = np.sqrt(merged.x_speed**2 + merged.y_speed**2)
    merged = opf.calc_intial_speed_dif(merged)
    merged = opf.calc_iniial_lat(merged)
    merged = opf.calc_intial_dFAD_var(merged, longlist, window = 30 , center = False)
    if maxdate is not None: 
        maxdate = pd.Timestamp(maxdate)
        merged = merged[merged.Time <= maxdate].reset_index(drop= True)
    output = opf.quantile_regression(merged, use_var=use_var, 
                                     use_lat=use_lat, use_speed_dif=use_speed_dif)
    output.to_netcdf(output_location)
    print(f'saved qunatile regression to {output_location}')
#### Write quantile regression tests to quantify errors

if __name__ == '__main__':
    import argparse

    config_files_dir = settings.CORE_DIR / 'scripts' / 'forecasts' / 'config_files'
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--suffix', default= '', type = str)
    parser.add_argument('--no_var', action= 'store_false')
    parser.add_argument('--no_lat', action= 'store_false',)
    parser.add_argument('--no_speed_dif', action= 'store_false')
    parser.add_argument('--config_name', type= str, 
                        default='config_cmems_bias_pers_meanremoved.toml')
    parser.add_argument('--max_date', default= None, type=str)

    args = parser.parse_args()
    for a, v in vars(args).items():
        print(f'{a}: {v}')

    with open(config_files_dir / args.config_name, 'rb') as f:
        config = tomllib.load(f)

    ds = gpd.read_parquet(settings.dFAD_DATA) 
    fc = pd.read_csv(settings.FORECAST_DIR / (config['output_name'] + '.csv'))
    output_loc = (settings.DATA_DIR / 
                  f'regression_quantiles_leadtimes_{config['output_name']}{args.suffix}.nc')
    
    calc_quantile_regression(fc, ds, output_loc, 
                             args.no_var, 
                             args.no_lat, 
                             args.no_speed_dif, 
                             args.max_date)




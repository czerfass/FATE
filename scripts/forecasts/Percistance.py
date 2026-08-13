import geopandas as gpd 
import numpy as np 
import pandas as pd 
import sys 
from pathlib import Path
import functions.settings as settings
import functions.funcs as fad
from functions.parcels.Dataloader_alligner import Dataloader
import shapely as sp

# Create the persistence model
def persistence_model(starttime, forecast_length, lat_i, lon_i, x_speed_prev, y_speed_prev, observed_times, observed_lats, observed_lons):
    """Generate persistence, for the inital points and the previous speeds. 
    observed times, lats and lons are all observed times for that dFAD not just within that forecast window"""
    end_time = starttime +pd.Timedelta(forecast_length, unit= 'days')
    df = pd.DataFrame({'Time':observed_times, 'lat_true': observed_lats, 'lon_true': observed_lons})
    df = df[(df.Time >= starttime) & (df.Time <=end_time)]
    df['leadtime_s'] = (df.Time - starttime).dt.total_seconds()
    df['leadtime'] = df['leadtime_s']/3600
    df['delx_km'] = df['leadtime_s']*x_speed_prev/1000
    df['dely_km'] = df['leadtime_s']*y_speed_prev/1000
    df['lon_forcast'] = lon_i + df['delx_km']/(np.cos(np.radians(lat_i))*111)
    df['lat_forcast'] = lat_i + df['dely_km']/111
    return df[['Time', 'lat_true', 'lon_true', 'lat_forcast', 'lon_forcast', 'leadtime']]

def generate_peristence_forecasts(dfADs, startdate:pd.Timestamp, enddate:pd.Timestamp, forecast_length = 7,monthindex = 0):
    loader = Dataloader(dfADs)
    loader.Firstposstions_multidays(startdate=startdate, enddate=enddate, window_length= pd.Timedelta(1, unit='day'))
    all_dFADs = loader.dFADs.reset_index(drop=True)
    all_dFADs["TimeStamp"] = pd.to_datetime(all_dFADs["TimeStamp"])
    all_dFADs["_date"] = all_dFADs["TimeStamp"].dt.normalize()
    dssave_list = []
    print(f"Total dFADs: {len(all_dFADs)} subprocess: {monthindex}")

    for i in range(len(all_dFADs)):
        BuoyID = all_dFADs.at[i, "BuoyName"]
        starttime = all_dFADs.at[i, "TimeStamp"]
        dFAD = dfADs.query(f"BuoyName == @BuoyID").reset_index(drop=True)
        l = fad.generate_longlist(dFAD)
        
        forecast_df = persistence_model(starttime=starttime,forecast_length=forecast_length, lat_i=all_dFADs.lat[i],lon_i= all_dFADs.lon[i],
                                        x_speed_prev= all_dFADs.x_speed_prev[i], y_speed_prev=all_dFADs.y_speed_prev[i],
                                        observed_times = l.Time, observed_lats= l.lats, observed_lons= l.lons
                                         )
        forecast_df["BuoyID"] = [BuoyID]*len(forecast_df)

        dssave_list.append(forecast_df)
        if i%1000 == 0:
            print(f" {i}/{len(all_dFADs)}, subprocess: {monthindex}")
    dssave = pd.concat(dssave_list, ignore_index=True)
    output = settings.CORE_DIR / 'scripts' / 'forecasts'/ 'output' / f'Forecast{[monthindex]}.csv'
    dssave.to_csv(output)
    print(f'Saved Persistence Forecasts to {output}')
if __name__ == '__main__':
    import argparse
    import multiprocessing as mp
    from combine_outputs import combine_outputs_csv

    parser = argparse.ArgumentParser(description= 'Generates persistence forecast for parquet file')
    parser.add_argument('--startdate', type=str, default='2022-01-01')
    parser.add_argument('--enddate', type=str, default='2026-01-01')
    parser.add_argument('--ncores', type = int, default= 1)
    args = parser.parse_args()

    ds = gpd.read_parquet(settings.dFAD_DATA)

    totalstartdate = pd.Timestamp(args.startdate)
    totalenddate = pd.Timestamp(args.enddate)
    n_cores = args.ncores

    daterange = pd.date_range(totalstartdate, totalenddate, freq="D")
    chunks = [c for c in np.array_split(daterange, n_cores*3) if len(c) > 0]

    inputs = [
        (ds, chunk[0], chunk[-1], 7, idx)
        for idx, chunk in enumerate(chunks)
    ]

    with mp.Pool(processes=n_cores) as pool:
        pool.starmap(generate_peristence_forecasts, inputs)

    combine_outputs_csv(filename='Persistence')


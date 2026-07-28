"""
Goal: Combine drifters into the same dataformat as the main dFAD ds. 
parquet where each trajecotry is its own row. Locations are stored as polylines
1) Columns needed. BuoyName, MinOfTimes, MaxOfTimes, TimeStamp, geometry, 
x_deg, y_deg, x_km, y_km, xy_km, x_speed, y_speed, xy_speed
"""

import pandas as pd
from pathlib import Path
import geopandas as gpd
import numpy as np
import shapely as sp 

import functions.funcs as funcs
import functions.Cleaning_functions as cleaning
import functions.settings as settings
from functions.Autocorrelation import Trajectory, dFAD_trajectry, merge_trajs, trajectry_dataframe_row

def rename_columns(data:pd.DataFrame):
    return data.rename(columns={'CommID': 'BuoyName', 'DateTime': 'Timestamp'})

def combine_all_drifter_files(dir = settings.DATA_DIR / 'Drifters'):
    files = list(dir.glob('*.csv'))
    header = pd.read_csv(files[0]).columns
    output = pd.DataFrame(columns= header)
    print(f'Found {len(files)} files')

    loaded_datasets = []
    for file in files:
        a = pd.read_csv(file)
        loaded_datasets.append(a)

    output = pd.concat(loaded_datasets)
    output = rename_columns(output)
    output.to_csv(settings.DATA_DIR / 'Drifters_2026_06.csv')
    return output

def speed_columns_zeros(data:gpd.GeoDataFrame):
    """Addes placehold columns for speeds both x & y, Filled with zeros"""
    x_speeds = []
    y_speeds = []
    for r in range(len(data)): 
        rlen = len(data.at[r, 'TimeStamp'])
        x_speeds.append(np.zeros(rlen))
        y_speeds.append(np.zeros(rlen))
    data['x_speed'] = x_speeds
    data['y_speed'] = y_speeds
    return data

def csv_parquet(data:pd.DataFrame, 
                outout_location: Path = settings.DATA_DIR / 'Drifter_cleaned_2026_06.parquet', 
                add_min_max_times = True, Geofenced_box= False,
                resample_dt: None|int = None ) -> gpd.GeoDataFrame:
    data = data.copy()
    data['Timestamp'] = pd.to_datetime(data['Timestamp'])
    data['Longitude'] = data['Longitude'] - 360
    if add_min_max_times: 
        data["MinOfTimes"] = data.groupby(["BuoyName"])['Timestamp'].transform("min")
        data["MaxOfTimes"] = data.groupby(["BuoyName"])['Timestamp'].transform("max")

    if Geofenced_box:
        data = data.rename(columns= {'Latitude': 'lats', 'Longitude': 'lons', 'Timestamp': 'Time'})
        data = funcs.Query_longlist(dFADs_ds= data, 
                                    Time1 = '2022-01-01' , Time2 = '2026-01-01', 
                                    lat = [4.5, 7.75], lon = [-163.75, -160.6667])
        data = data.rename(columns = {'lats' : 'Latitude' , 'lons' : 'Longitude', 'Time': 'Timestamp'})
    Latitude_list = data.groupby("BuoyName")["Latitude"].apply(list)
    Longitude_list = data.groupby("BuoyName")["Longitude"].apply(list)
    times_list = data.groupby("BuoyName")["Timestamp"].apply(list)
    date_enter = data.groupby("BuoyName")["MinOfTimes"].apply(np.minimum.reduce)
    date_exit = data.groupby("BuoyName")["MaxOfTimes"].apply(np.minimum.reduce)
    BuoyNames = data["BuoyName"].unique()

    #makes Geometry lines from Lat, lons 
    lines = []
    for n in range(len(Latitude_list)):
        line = sp.linestrings(Longitude_list.iloc[n],Latitude_list.iloc[n])
        lines.append(line)

    newdata = gpd.GeoDataFrame(
        {"BuoyName":BuoyNames, "MinOfDate":date_enter, 
         "MaxOfDate": date_exit, "TimeStamp": times_list,
        "geometry": lines}, index= None)
    newdata = newdata.reset_index(drop = True)
    data = newdata
    if resample_dt is not None: 
        data = speed_columns_zeros(data)
        for row in range(len(data)): 
            traj = dFAD_trajectry(data, row)
            ## split into multiple trajectories
            ## interpolate
            ## recombine into one traj
            trajs : list[Trajectory] = traj.splice_dt_toolarge(maxdt=26) ## might need to check if len is 1, breaks this. 
            for i, t in enumerate(trajs):
                t = t.normalize_t(dt = resample_dt)
                trajs[i] = t
            traj = merge_trajs(trajs)
            data = trajectry_dataframe_row(data, traj,row)
        data = data.drop(columns=['x_speed', 'y_speed'])

    data, _delx, _dely = funcs.add_distance_collumns(data)
    data = funcs.add_delta_time_collums(data)
    data = cleaning.Add_x_y_speed_collums_TimeStamp(data)
    # remove initial(first point) point from the columns TimeStamp , geometry,
    Timestamp_list  = []
    lines = []
    drop_idx = []
    for n in range(len(data)):
        line = data.at[n,'geometry']
        remaining_coords = line.coords[1:]
        # a LineString needs 0 or >=2 points, so drop trajectories that
        # collapse to a single remaining point (e.g. duplicate timestamps)
        if len(remaining_coords) < 2:
            drop_idx.append(n)
            continue
        timestamp = data.at[n, 'TimeStamp']
        Timestamp_list.append(timestamp[1:])
        new_line = sp.geometry.LineString(remaining_coords)
        lines.append(new_line)
    if drop_idx:
        print(f'Dropping {len(drop_idx)} trajectories with < 2 points remaining after trimming: {[data.at[i, "BuoyName"] for i in drop_idx]}')
        data = data.drop(index=drop_idx).reset_index(drop=True)
    data['TimeStamp'] = Timestamp_list
    data['geometry'] = lines
    data.to_parquet( outout_location)
    print(f'Saved to: {outout_location}\n\twith Geofenced: {Geofenced_box} Interpolated: {resample_dt} hr')
    return data


if __name__ == '__main__':
    ds = combine_all_drifter_files(settings.DATA_DIR / 'Drifters')
    csv_parquet(ds, outout_location= settings.DRIFTER_DATA)
    csv_parquet(ds, outout_location= settings.DRIFTER_INTERP_DATA, resample_dt= 4)
    csv_parquet(ds, outout_location= settings.DRIFTER_GEOFENCED_DATA_UNMAPPED , Geofenced_box= True)
    csv_parquet(ds, outout_location= settings.DRIFTER_GEOFENCED_INTERP_DATA_UNMAPPED , Geofenced_box= True, resample_dt= 4)

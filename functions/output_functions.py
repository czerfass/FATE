import pandas as pd 
import numpy as np 
import statsmodels.formula.api as smf 
import geopandas as gpd
from functions.Autocorrelation import Trajectory

def add_starttime(fc):
    fc = fc.copy()
    fc['Time'] = pd.to_datetime(fc['Time'])
    fc['leadtime_dt'] = pd.to_timedelta(fc['leadtime'], unit= 'hours')
    fc["starttime"] = (fc["Time"] - fc["leadtime_dt"]).dt.round("min")
    return fc

def haversine_df(df, lat1='lat1', lon1='lon1', lat2='lat2', lon2='lon2', radius=6371):
    """
    Compute the Haversine distance between two points for every row of a DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing latitude/longitude columns
    lat1, lon1 : str
        Names of the first point's latitude/longitude columns
    lat2, lon2 : str
        Names of the second point's latitude/longitude columns
    radius : float
        Earth radius in meters (default is 6371000 m)

    Returns
    -------
    pandas.Series
        Distance (meters) for each row.
    """

    # Convert degrees → radians
    lat1_r = np.radians(df[lat1].values)
    lon1_r = np.radians(df[lon1].values)
    lat2_r = np.radians(df[lat2].values)
    lon2_r = np.radians(df[lon2].values)

    # Differences
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    # Haversine formula
    a = np.sin(dlat / 2)**2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2)**2
    c = 2 * np.arcsin(np.sqrt(a))

    return radius * c

def haversine_df_with_negetive(df, lat1='lat1', lon1='lon1', lat2='lat2', lon2='lon2', radius=6371):
    """
    Compute signed zonal (dx) and meridional (dy) displacement in km.

    Each component is computed by isolating one axis at a time using the
    Haversine formula, then applying the sign of the coordinate difference:
      - dx: positive = eastward,  negative = westward
      - dy: positive = northward, negative = southward

    Parameters
    ----------
    df : pandas.DataFrame
    lat1, lon1, lat2, lon2 : str
        Column names for start and end coordinates (degrees)
    radius : float
        Earth radius in km (default 6371 km)

    Returns
    -------
    dx, dy : tuple of numpy.ndarray
        Signed zonal and meridional displacements in km
    """
    lat1_r = np.radians(df[lat1].values)
    lon1_r = np.radians(df[lon1].values)
    lat2_r = np.radians(df[lat2].values)
    lon2_r = np.radians(df[lon2].values)

    # dy: meridional — vary latitude only, hold longitude fixed
    dlat = lat2_r - lat1_r
    a_y = np.sin(dlat / 2)**2
    dy = radius * 2 * np.arcsin(np.sqrt(a_y)) * np.sign(df[lat2].values - df[lat1].values)

    # dx: zonal — vary longitude only, hold latitude fixed at lat1
    dlon = lon2_r - lon1_r
    a_x = np.cos(lat1_r)**2 * np.sin(dlon / 2)**2
    dx = radius * 2 * np.arcsin(np.sqrt(a_x)) * np.sign(df[lon2].values - df[lon1].values)

    return dx, dy

def calculate_rmse(group, column = 'error_km'):
    """Calcuates RMSE, 
    USE:  ds.groupby('leadtime', observed = False).appy(calculate_rmse)"""
    rmse = np.sqrt((group[column]**2).mean())
    return rmse 

def interpolate_data(group, dt = 4):
    "intepolates the forecast data "

    lead_col = 'leadtime'
    bins = np.linspace(0, 8*24, 2*24 + 1)  # every 4 hours

    g = group.copy()
    g = g.set_index(lead_col).sort_index()

    # If there are duplicate leadtime values, remove them before interpolating
    if g.index.duplicated().any():
        g = g[~g.index.duplicated(keep='first')]
    
    maxleadtime = g.index.max()
    bins_shortened = bins[bins < maxleadtime]
    new_index = pd.Index(bins_shortened, name=lead_col)

    # include existing points so interpolation has anchors, then interpolate
    combined_index = new_index.union(g.index)
    g = g.reindex(combined_index).sort_index()
    cols = ['Time','lat_true', 'lon_true','lat_forcast', 'lon_forcast']
    g = g[cols].interpolate(method='linear', limit_direction='both')

    # keep only the rows at the bin locations
    out = g.reindex(new_index).reset_index()
    return out

def dtrue(group): 
    "calcuates the displacement of each timestep of the true data"
    group['dlat_true'] = group['lat_true'].diff()
    group['dlon_true'] = group['lon_true'].diff()
    return group


def calc_initial_lat_lon(ds):
    ds_sorted = ds.sort_values(['leadtime'])
    ds_sorted['lati'] = ds_sorted.groupby(['BuoyID', 'starttime'])['lat_true'].transform('first')
    ds_sorted['loni'] = ds_sorted.groupby(['BuoyID', 'starttime'])['lon_true'].transform('first')
    return ds_sorted

def calc_skillscore(dslist):
    singleinput = not isinstance(dslist, (list,tuple))
    if singleinput: 
        dslist = [dslist]
    for i, dsi in enumerate(dslist):  
        dsi = add_starttime(dsi)
        dsi = calc_initial_lat_lon(dsi)
        dsi['displacement'] = haversine_df(dsi, 'lati', 'loni', 'lat_forcast', 'lon_forcast')
        dsi['skillscore'] = 1 - (dsi.error_km/dsi.displacement)
        dsi['skillscore'] = dsi.skillscore.clip(lower = 0)
        dslist[i] = dsi
    return dslist[0] if singleinput else dslist

def merge_forecast_true(fc, longlist):
    """Combines Forecast data with the true dFAD data merging them into one data frame. """
    merged = pd.merge_asof(
    fc.sort_values('Time'),
    longlist.sort_values('Time'),
    on='Time',
    by='BuoyID',
    tolerance=pd.Timedelta(minutes=1),
    direction='nearest'
    )
    return merged

def calc_projection_initial_angle(merged, sufix = None):
    """Must be used after merge_forecast_true"""
    projection = "projection"
    angle = "angle"
    u = "u_mapped"
    v = "v_mapped"
    if sufix is not None:
        projection +=sufix
        angle +=sufix
        u += sufix
        v+= sufix 
    merged[projection] = (merged.y_speed * merged[v])+ (merged.x_speed * merged[u])
    merged[projection]  = merged[projection]/(merged.x_speed**2 +merged.y_speed**2 )**(1/2)
    merged[angle] = merged[projection]/(merged[u]**2 +merged[v]**2 )**(1/2)
    merged[angle] = np.arccos(merged[angle])*180/np.pi
    merged = merged.sort_values("leadtime")
    merged["initial_"+angle] =  merged.groupby(["BuoyID", "starttime"],  observed=False)[angle].transform("first")
    merged["initial_"+projection] = merged.groupby(["BuoyID", "starttime"],  observed=False)[projection].transform("first")
    return merged

def calc_intial_speed_dif(merged, sufix= None):
    """Must be used after merge_forecast_true"""
    initial_speed_dif_mag = "initial_speed_dif_mag" 
    speed_dif_mag = "speed_dif_mag"
    u = "u_mapped"
    v = "v_mapped"
    if sufix is not None:
        initial_speed_dif_mag +=sufix
        speed_dif_mag +=sufix
        u += sufix
        v+= sufix 
    merged[speed_dif_mag] = np.sqrt((merged.x_speed - merged[u])**2 + (merged.y_speed - merged[v])**2)
    merged[initial_speed_dif_mag] = merged.groupby(["BuoyID", "starttime"],  observed=False)[speed_dif_mag].transform("first")
    return merged

def calc_iniial_lat(merged):
    """Must be used after merge_forecast_true"""
    merged = merged.sort_values("leadtime")
    merged["initial_lat"] = merged.groupby(["BuoyID", 'starttime'])["lat_true"].transform("first")
    return merged

def inital_current_var(merged,sufix = None):
    """Must be used after merge_forecast_true"""
    import xarray as xr
    cmems = xr.open_dataset(r"Data\cmems.nc")
    varu = cmems.sel(latitude = slice(4.5, 7.5), depth = 15.81007).uo.var(dim = ["latitude", "longitude"])
    varv = cmems.sel(latitude = slice(4.5, 7.5), depth = 15.81007).vo.var(dim = ["latitude", "longitude"])
    varts = pd.DataFrame({"startday": varu.time.values, "varu": varu.values, "varv": varv.values})
    varts["var"] = varts.varu + varts.varv
    varts['startday'] = varts.startday.dt.date
    #merged["startday"] = merged.starttime.dt.date
    merged["startday"] = merged.groupby(['BuoyID', 'starttime'], observed= False)['starttime'].transform('first')
    merged['startday'] = merged['startday'].dt.date
    mergedvar = pd.merge(merged, varts, how = "left",on =  "startday")
    return mergedvar

def calc_intial_dFAD_var(merged:pd.DataFrame, dFADs_longlist:pd.DataFrame, window = 30, center = False):
    from functions.funcs import calc_varts
    varts = calc_varts(dFADs_longlist=dFADs_longlist, window = window, center = center)
    merged = merged.copy()
    merged['startday'] = merged['starttime'].dt.normalize()
    varts = varts.rename(columns={'day': 'startday'})
    merged = pd.merge(merged, varts[['startday', 'var', 'var_rolling']], on='startday', how='left')
    return merged

def calc_pinball_loss(y_actual, y_pred, q):
    """Calculate pinball (quantile) loss: rho_q(u) = u * (q - I(u<0))
    where u = y_actual - y_pred"""
    residuals = y_actual - y_pred
    # Pinball loss: q * max(u, 0) + (1-q) * max(-u, 0)
    pinball = q * np.maximum(residuals, 0) + (1 - q) * np.maximum(-residuals, 0)
    return pinball.mean()

def quantile_regreession_oneleatime_and_q(data, q, use_var=False, use_lat=True, use_speed_dif=True):
    """Data is at one specific leadtiem, q is what quantile (0-1)"""
    terms = []
    if use_speed_dif:
        terms.append('initial_speed_dif_mag')
    if use_lat:
        terms.append('initial_lat')
    if use_var:
        terms.append('var_rolling')
    formula = 'error_km ~ ' + ' + '.join(terms) if terms else 'error_km ~ 1'
    model = smf.quantreg(formula, data)
    model = model.fit(q=q)
    return model


def quantile_regression_one_leadtime(data, qrange=np.arange(0,1,0.1)[1:], use_var=False, use_lat=True, use_speed_dif=True):
    """ Calcuates all q for within that range. 
    Data has to already be filtered to one leadtime"""
    rows = []
    for q in qrange:
        model = quantile_regreession_oneleatime_and_q(data, q, use_var=use_var, use_lat=use_lat, use_speed_dif=use_speed_dif)
        model_params = model.params.to_frame().T
        model_params["q"] = q
        model_params["prsquared"] = model.prsquared
        # Calculate pinball loss from fitted values
        y_pred = model.fittedvalues
        y_actual = data['error_km'].values
        pinball_loss = calc_pinball_loss(y_actual, y_pred, q)
        model_params["pinball"] = pinball_loss
        rows.append(model_params)
    output = pd.concat(rows, ignore_index=True)
    return output

def quantile_regression(data, qrange=np.arange(0,1,0.1)[1:], timerange = [0,24*7], timestep=4, use_var=False, use_lat=True, use_speed_dif=True):
    """calcs regression based on initial speed differance and latitude from forecasts
    Used 'Generate_qunatiles.py' and to make fig 5 in the paper
    use_var: if True, includes var_rolling as an additional predictor
    """
    import xarray as xr

    timerange = np.arange(timerange[0],timerange[1],timestep )
    data['lead_bin'] = pd.cut(data.leadtime, timerange)
    # get the ordered bin intervals from the categorical produced by pd.cut when possible
    bins = timerange[:-1]+ np.diff(timerange)/2  ### this should be centered. 
    binlist = data.lead_bin.unique().sort_values().dropna()
    # match the qrange used in quantile_regression_one_leadtime (skip 0)

    # store actual leadtime hours (upper edge of each bin) as the coordinate
    # so that outputs.sel(leadtime=72) correctly finds the 72-hour bin
    # var_rolling is always written (0 when use_var=False) so the netCDF schema is stable
    op = xr.Dataset(
        {
            "Intercept": (["leadtime", "q"], np.full((len(bins), len(qrange)), np.nan)),
            "initial_speed_dif_mag": (["leadtime", "q"], np.zeros((len(bins), len(qrange)))),  # 0 when use_speed_dif=False
            "initial_lat": (["leadtime", "q"], np.zeros((len(bins), len(qrange)))),
            "var_rolling": (["leadtime", "q"], np.zeros((len(bins), len(qrange)))),
            "prsquared": (["leadtime", "q"], np.full((len(bins), len(qrange)), np.nan)),
            "pinball": (['leadtime', 'q'], np.full((len(bins), len(qrange)), np.nan)),
        },
        coords={"leadtime": bins.astype(float), "q": qrange}
    )

    for bin in binlist:
        # use bin.mid to find the correct position in the bins array,
        # bins now stores bin centers so we match against the midpoint
        bin_idx = np.where(np.isclose(bins, bin.mid))[0]
        if len(bin_idx) == 0:
            continue
        bin_idx = bin_idx[0]
        print(bin)
        lt_bin = data.query('lead_bin == @bin')
        output = quantile_regression_one_leadtime(lt_bin, qrange=qrange, use_var=use_var, use_lat=use_lat, use_speed_dif=use_speed_dif)
        for _, row in output.iterrows():
            q_idx = np.where(qrange == row["q"])[0][0]
            op["Intercept"].values[bin_idx, q_idx] = row["Intercept"]
            op["prsquared"].values[bin_idx, q_idx] = row["prsquared"]
            op["pinball"].values[bin_idx, q_idx] = row["pinball"]
            if use_speed_dif:
                op["initial_speed_dif_mag"].values[bin_idx, q_idx] = row["initial_speed_dif_mag"]
            if use_lat:
                op["initial_lat"].values[bin_idx, q_idx] = row["initial_lat"]
            if use_var:
                op["var_rolling"].values[bin_idx, q_idx] = row["var_rolling"]

    return op

def Projection_binning(merged: pd.DataFrame, label:str, binindex : int):
    from functions.output_functions import calculate_rmse 
    bins = np.linspace(0,8*24,2*24+1)
    merged["lead_bins"] = pd.cut(merged["leadtime"], bins)
    binlist = merged["lead_bins"].unique().sort_values()
    a  =binlist[binindex] ## list of bin intervals 
    mergedhr = merged.groupby("lead_bins",  observed=False).get_group(a).copy()
    ##now group by speeds and take a mean.
    speedbins = np.linspace(mergedhr[label].min(),mergedhr[label].max(),20)
    mergedhr["projection_bin"] = pd.cut(mergedhr[label], speedbins)
    binned_errors = mergedhr.groupby("projection_bin",  observed=False).apply(calculate_rmse, include_groups=False)
    return speedbins, binned_errors

def merged_dataframe_add_all_columns(forecast:pd.DataFrame, dFAD:gpd.GeoDataFrame):
    """Combine a forecast dataset with the dFADs using merge_fore_cast_true() 
    then adds the columns of starttime, initial_lat and inital_speed_dif """
    from functions.funcs import generate_longlist
    longlist = generate_longlist(dFAD, extra_columns= ['mapped_u', 'mapped_v'])
    longlist = longlist.rename(columns = {'mapped_u':'u_mapped', 'mapped_v': 'v_mapped'})
    forecast["Time"] = pd.to_datetime(forecast["Time"])
    merged  = merge_forecast_true(forecast, longlist)
    merged =  add_starttime(merged)
    merged["speed"] = np.sqrt(merged.x_speed**2 + merged.y_speed**2)
    merged =  calc_iniial_lat(merged)
    merged =  calc_intial_speed_dif(merged)
    merged = calc_intial_dFAD_var(merged, longlist)
    merged = merged.sort_values(['BuoyID', 'starttime', 'Time']).reset_index(drop = True)

    return merged

def RMSE_one_leadtime(dataset, leadtimes_hours: int, dt = 2):
    lowerbound = leadtimes_hours - dt
    upperbound = leadtimes_hours + dt
    forecasts_leadtime = dataset.query('leadtime > @lowerbound').query('leadtime < @upperbound').reset_index(drop = True)
    forecasts_leadtime['error_km'] = haversine_df(forecasts_leadtime, "lat_true", "lon_true", "lat_forcast", "lon_forcast")
    return calculate_rmse(forecasts_leadtime) 

def Prime_forecast_dataframe(fc:pd.DataFrame, bins = np.linspace(0,8*24,2*24+1)):
    fc['Time'] = pd.to_datetime(fc['Time'])
    fc = add_starttime(fc)
    fc['error_km'] = haversine_df(fc, "lat_true", "lon_true", "lat_forcast", "lon_forcast")
    fc['startday'] = fc['starttime'].dt.date
    fc['lead_bins'] = pd.cut(fc['leadtime'], bins, right = True)
    return fc 

def forecast_csv_parquet(fc: pd.DataFrame):
    import shapely as shp
    from functions.funcs import Add_x_y_speed_collums_TimeStamp, add_distance_collumns, add_delta_time_collums
    from functions.Cleaning_functions import Add_x_y_speed_collums_TimeStamp
    fc = fc.copy()
    fc = fc.sort_values(['BuoyID', 'starttime', 'leadtime'])
    fc['lat_forcast'] = fc['lat_forcast'].fillna(fc['lat_true'])
    fc['lon_forcast'] = fc['lon_forcast'].fillna(fc['lon_true'])



    def _Forecasts_linestring(group):
        finalerror = group['error_km'].iloc[-1]
        forecast_length = group['leadtime'].iloc[-1] 
        loni = group.lon_true.iloc[0]
        lati = group.lat_true.iloc[0]
        buoy_id   = group.name[0]  
        starttime = group.name[1]
        if len(group) <= 1:
            return pd.Series({'BuoyID': buoy_id, 'starttime': starttime,
                              'geometry': None, 'observed': None, 'TimeStamp': None, 
                              'forecast_length' : forecast_length, 'final_error' : finalerror,
                              'loni': loni, 'lati' : lati})

        forecasts = shp.geometry.LineString(zip(group.lon_forcast, group.lat_forcast))
        observed  = shp.geometry.LineString(zip(group.lon_true, group.lat_true))
        timestamp = group['Time'].to_list()

        return pd.Series({ 'BuoyID':     buoy_id, 
                           'starttime':  starttime,
                           'geometry':   forecasts, 'observed':   observed, 
                           'TimeStamp':  timestamp, 
                           'forecast_length' : forecast_length, 'final_error' : finalerror,
                           'loni': loni, 'lati' : lati})

    result = fc.groupby(['BuoyID', 'starttime'], sort=False).apply(_Forecasts_linestring, include_groups = False).reset_index(drop=True)  # group keys already captured in the Series )
    result = result.reset_index(drop = False, names  = 'BuoyName')
    return result

def traj_from_dFAD_startdate(forecast_df:pd.DataFrame, BuoyName: str, starttime:pd.Timestamp|int ) ->Trajectory:
    from shapely.geometry import LineString 
    from functions.Autocorrelation import Trajectory, dFAD_trajectry
    from functions.funcs import Add_x_y_speed_collums_TimeStamp, add_distance_collumns, add_delta_time_collums
    forecast_df = forecast_df[forecast_df.BuoyID == BuoyName]
    if type(starttime) is int: 
        starttimes = forecast_df.starttime.sort_values().unique()
        starttime  = starttimes[starttime]
    forecast_df = forecast_df[forecast_df.starttime == starttime]
    if len(forecast_df) <= 1:
        print(f'length of Forecast less than 2 points')
        return None
    df_parquet = forecast_csv_parquet(forecast_df)
    df_parquet,_, _ = add_distance_collumns(df_parquet)
    df_parquet = add_delta_time_collums(df_parquet)
    df_parquet = Add_x_y_speed_collums_TimeStamp(df_parquet)
    traj = dFAD_trajectry(df_parquet, 0, geometry= 'geometry')
    # pad traj u,v with an extra time 
    u0  = np.array([traj.u[0]])
    v0  = np.array([traj.v[0]])
    traj.u = np.concat([u0, np.array(traj.u)])
    traj.v = np.concat([v0, np.array(traj.v)])
    return traj

def Select_dFAD(dFADs: gpd.GeoDataFrame, index: int):
    """Selects BuoyID via user input"""
    max_index = dFADs.index.max()
    valid_index = False
    i = 0
    while not valid_index:
        if index is None:
            index = input(f'Select which dFAD index\n choose 0-{max_index}\n')
        index = int(index)
        if not (0 <= index <= max_index):
            print(f'index {index} is out of range')
            index = None
        else:
            dFAD = dFADs.iloc[index]
            valid_index = True
            if len(dFAD) == 0:
                print(f'dFAD with index {index} is missing')
                index = None
                valid_index = False                      
        i += 1
        if i > 100:
            raise ValueError("Too many attempts, couldn't find dFAD")
    return index

def Select_starttime(forecasts: pd.DataFrame, BuoyName: int, starttime: int | None = None, starttimes: list | None = None):
    if starttimes is None:
        fc_dFAD = forecasts[forecasts.BuoyID == BuoyName]
        starttimes = fc_dFAD[fc_dFAD.leadtime == 0].starttime.to_list()

    n_starttimes = len(starttimes) - 1
    valid_starttime = False
    while not valid_starttime:
        if starttime is None:
            for i, time in enumerate(starttimes):
                print(f'{i}) {time}')
            starttime = input(f'Select which starttime \n choose 0-{n_starttimes} \n')
            starttime = int(starttime)
        if not (0 <= starttime <= n_starttimes):
            print(f'Starttime {starttime} is out of range')
            starttime = None
        else:
            valid_starttime = True
    return starttime

def Querry_IDs_startdates(dFADs: gpd.GeoDataFrame, forecasts: pd.DataFrame, index: int | None = None, starttime: int | None = None):
    """Selects BuoyID and startdate based on user inputs or predetermined values"""
    has_starttimes = False
    while not has_starttimes:
        index = Select_dFAD(dFADs, index)

        dFAD = dFADs.iloc[index]
        BuoyName = dFAD.BuoyName
        print(f'Selected: {BuoyName}')

        fc_dFAD = forecasts[forecasts.BuoyID == BuoyName]
        starttimes = fc_dFAD[fc_dFAD.leadtime == 0].starttime.to_list()

        if len(starttimes) == 0:
            print(f'No starttimes found for dFAD {BuoyName}, please select another.')
            index = None     
            starttime = None 
            continue          

        has_starttimes = True
        starttime = Select_starttime(forecasts, BuoyName, starttime=starttime, starttimes=starttimes)

        print(f'Chosen dFAD: {BuoyName}')
        print(f'Chosen starttime: {starttime}) {starttimes[starttime]}')

    return index, starttime


def filter_forecastdata_regression_bin(forecast_file, 
                                       leadtime: float, leadtime_window_size:float = 4, 
                                       initial_lat = None, inital_speed_dif_mag = None, var_rolling = None, 
                                       initial_lat_window_size= 0.5, initial_speed_dif_window = 0.2, var_rolling_window = 0.05):
    if leadtime is not None: 
        min_leadtime = leadtime - leadtime_window_size/2
        max_leadtime = leadtime + leadtime_window_size/2
        forecast_file = forecast_file[(forecast_file.leadtime >= min_leadtime) & (forecast_file.leadtime <= max_leadtime)]

    if initial_lat is not None:
        min_lat = initial_lat - initial_lat_window_size/2 
        max_lat = initial_lat + initial_lat_window_size/2 
        forecast_file = forecast_file[(forecast_file.initial_lat >= min_lat) & (forecast_file.initial_lat <= max_lat)]

    if inital_speed_dif_mag is not None:
        min_speed = inital_speed_dif_mag - initial_speed_dif_window/2
        max_speed = inital_speed_dif_mag + initial_speed_dif_window/2
        forecast_file = forecast_file[(forecast_file.initial_speed_dif_mag >= min_speed) & (forecast_file.initial_speed_dif_mag <= max_speed)]

    if var_rolling is not None:
        min_var = var_rolling - var_rolling_window/2
        max_var = var_rolling + var_rolling_window/2
        forecast_file = forecast_file[(forecast_file.var_rolling >= min_var) & (forecast_file.var_rolling <= max_var)]
        
    return forecast_file.copy()
    
def filter_forecastdata_month(forecast_file, month_index):
    forecast_file['month'] = forecast_file.starttime.dt.month
    return forecast_file[forecast_file['month'] == month_index]
    
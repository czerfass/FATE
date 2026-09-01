"""
script to download and prep all public data. (Climatology, GLORYs, ERA5).

1) check if all data is already downloaded via settings.py
    -finds missing data (entire files)
    - finds missing "chunks" of data 
        - This could be date ranges missing or lat lon bounds missing. 
        - only tested with missing date ranges so goodluck otherwise .... 

2) download data. 
    - GLORYs
    - ERA5 
    - Climatology 
3) combines with previous data you already have 
4) renames to standard conventions in this project 
    - (time, latitude, longitude, depth)
    - (uo, vo, ust , vst, )

"""

import xarray as xr 
import pandas as pd
import numpy as np

import functions.settings as settings
import functions.project_constants as const
from functions.parcels.Dataloader_alligner import load_file_if_exists, check_dims_and_variables

FILE_DICT = {'GLORYs': settings.GLORYS_FILE, 'ERA5' : settings.ERA5_FILE, 'climatology' : settings.CLIMATOLOGY_MONTHLY}

## Known alternate spellings/conventions -> canonical name expected by check_dims_and_variables
DIM_ALIASES = {
    'latitude': ('lat', 'lats', 'y'),
    'longitude': ('lon', 'lons', 'long', 'x'),
    'time': ('t', 'times', 'valid_time'),
}
VARIABLE_ALIASES = {
    'uo': ('u', 'U', 'u10'),
    'vo': ('v', 'V', 'v10'),
    'ust': ('u_stokes', 'Ust'),
    'vst': ('v_stokes', 'Vst'),
}

## Tolerance for edge-of-range comparisons: grid spacing/timestamp quantization means
## a fully-downloaded dataset's actual min/max rarely lines up exactly with the target bounds.
DIM_TOLERANCE = {
    'latitude': 0.25,
    'longitude': 0.25,
    'time': pd.Timedelta(days=2),
}

ERA5_GRID_RESOLUTION = 0.25 ## matches the 10m wind native grid; stokes drift (0.5 deg) gets interpolated up to it

def _build_target_grid(grid_resolution=0.25, freq=1, dtype=np.float32):
    """Canonical lat/lon/time grid. Coords are built with integer arithmetic so that
    values are the nearest `dtype` representation of k/n (matching how source files
    store their float32 coords) -- avoids epsilon-level out-of-bounds in .interp()."""
    n = int(round(1.0 / grid_resolution))
    if not np.isclose(n * grid_resolution, 1.0):
        raise ValueError(f"grid_resolution {grid_resolution} is not 1/integer")

    def _axis(vmin, vmax):
        lo = int(np.ceil((vmin - const.padding) * n))
        hi = int(np.floor((vmax + const.padding) * n))
        return (np.arange(lo, hi + 1, dtype=np.int64) / n).astype(dtype)

    lat = _axis(const.lat_min, const.lat_max)
    lon = _axis(const.lon_min, const.lon_max)
    time = pd.date_range(pd.Timestamp(const.time_min),
                         pd.Timestamp(const.time_max),
                         freq=pd.Timedelta(freq, "hour"))
    return np.round(lat,4), np.round(lon,4), time



def _merge_fill_nans(datasets: list):
    """Sequentially combine_first's datasets already on the same grid, so each later dataset fills the
    NaN gaps left by earlier ones. Unlike combine_by_coords this only needs aligned coords, not a
    strictly monotonic/non-overlapping index, so overlapping time ranges are handled for free."""
    merged = None
    for ds in datasets:
        merged = ds if merged is None else merged.combine_first(ds)
    return merged


def _round_coords(patch:xr.Dataset, decimals =4): 
    patch = patch.assign_coords( 
        latitude=patch.latitude.values.round(decimals),
        longitude=patch.longitude.values.round(decimals),
        depth=patch.depth.values.round(decimals))
    patch = patch.where((patch.depth < 30)| (patch.depth > 55), drop = True)
    patch = patch.where((patch.depth < 56)| (patch.depth > 109), drop = True)
    patch = patch.interpolate_na(dim = 'latitude').interpolate_na(dim = 'longitude')
    return patch

def rename_dim_vars(ds: xr.Dataset, required_dims, required_variables):
    """Renames common dim/variable naming conventions (e.g. lat -> latitude, u -> uo) to match required names."""
    renames = {}
    for canonical in required_dims:
        if canonical in ds.dims:
            continue
        for alias in DIM_ALIASES.get(canonical, ()):
            if alias in ds.dims:
                renames[alias] = canonical
                break
    for canonical in required_variables:
        if canonical in ds.data_vars:
            continue
        for alias in VARIABLE_ALIASES.get(canonical, ()):
            if alias in ds.data_vars:
                renames[alias] = canonical
                break
    return ds.rename(renames) if renames else ds

def check_dataset_exits(file_dic: dict, file_key: str, required_dims = ['time', 'latitude', 'longitude'], 
                  required_variables = ['uo', 'vo'], depth_check= False, stokes = False, ):
    ds = load_file_if_exists(file_dic, file_key, return_empty=True)
    if ds is None: ## File not found or couldnt load it 
        return 'No_file'
    if depth_check:
        depth = True if len(const.GLORYS_DEPTHS) > 1 else False
    else:
        depth = False
    if (set(required_dims) - set(ds.dims)) or (set(required_variables) - set(ds.data_vars)):
        ds = rename_dim_vars(ds, required_dims, required_variables)
    ds = check_dims_and_variables(ds, required_dims= required_dims , required_variables= required_variables, depth = depth, stokes = stokes , return_empty= True)
    if ds is None: ## if its missing one variable the entire dataset has to be redownloaded
        return 'bad_dims_vars'  
    return ds  

def _missing_slice_dataset(target_range: dict, missing_dim: str, low, high):
    """Empty xr.Dataset describing a bounding-box slice to download: `missing_dim` spans [low, high],
    every other dim spans its full target range padded by its tolerance (rectangle assumption: only
    one dim missing at a time)."""
    coords = {}
    for dim, (t_min, t_max) in target_range.items():
        tol = DIM_TOLERANCE.get(dim, 0)
        if dim == missing_dim:
            coords[dim] = [low -tol, high +tol ]
        else:
            coords[dim] = [t_min - tol, t_max + tol]
    return xr.Dataset(coords=coords)

def _target_range(depth_check = False, ignore_time = False, month_range = False):
    """Geofenced region (+ padding) and time range from project_constants, keyed by dim name."""
    target_range = {
        'time': (pd.Timestamp(const.time_min), pd.Timestamp(const.time_max)),
        'latitude': (const.lat_min - const.padding, const.lat_max + const.padding),
        'longitude': (const.lon_min - const.padding, const.lon_max + const.padding),
    }
    if ignore_time:
        target_range.pop('time')
    if depth_check:
        target_range['depth'] = (min(const.GLORYS_DEPTHS), max(const.GLORYS_DEPTHS))
    if month_range:
        target_range['ClimatologicalMonth'] = (0, 11) ## full annual cycle, always required for climatology
    return target_range

def check_dataset_range(ds: xr.Dataset, depth_check = False, ignore_time = True, month_range = False):
    """Checks ds covers the geofenced region (+ padding) and time range from project_constants.
    Returns an empty list if complete, otherwise a list of empty xr.Datasets - one per missing edge slice
    (e.g. a missing latitude band spanning the full time/longitude range)."""
    target_range = _target_range(depth_check= depth_check, ignore_time= ignore_time, month_range= month_range)

    missing_slices = []
    for dim, (target_min, target_max) in target_range.items():
        if dim not in ds.dims:
            missing_slices.append(_missing_slice_dataset(target_range, dim, target_min, target_max))
            continue
        actual_min, actual_max = ds[dim].min().item(), ds[dim].max().item()
        if dim == 'time':
            actual_min, actual_max = pd.Timestamp(actual_min), pd.Timestamp(actual_max)
        tol = DIM_TOLERANCE.get(dim, 0)
        # Interpolation onto the standard grid tolerates downloading a bit extra, so pad the
        # requested slice by tol on the side that overlaps existing data.
        if actual_min - tol > target_min:
            missing_slices.append(_missing_slice_dataset(target_range, dim, target_min, actual_min + tol))
        if actual_max + tol < target_max:
            missing_slices.append(_missing_slice_dataset(target_range, dim, actual_max - tol, target_max))
    return missing_slices

def split_slice_years(missing_slice: xr.Dataset):
    """Splits a time-bounded missing slice into per-calendar-year chunks (full years in the middle,
    clipped to the actual start/end at the edges) so each ERA5 request stays within a single year."""
    start, end = pd.Timestamp(missing_slice.time.min().values), pd.Timestamp(missing_slice.time.max().values)
    slices = []
    for year in range(start.year, end.year + 1):
        year_start = max(start, pd.Timestamp(year=year, month=1, day=1))
        year_end = min(end, pd.Timestamp(year=year, month=12, day=31, hour=23, minute=59, second=59))
        slices.append(missing_slice.assign_coords(time=[year_start, year_end]))
    return slices


def check_glorys():
    return check_dataset_exits(FILE_DICT, 'GLORYs', depth_check=True)
def check_ERA5():
    return check_dataset_exits(FILE_DICT, 'ERA5', stokes=True)
def check_clim():
    return check_dataset_exits(FILE_DICT, 'climatology', required_dims= ['ClimatologicalMonth', 'longitude', 'latitude'],  required_variables= ['U', 'V', 'eU', 'eV'])

## Downloaded_dataset API Calls
def GLORYs_download(dataset:xr.Dataset, output_filename: str, username = const.GLORYS_USERNAME, password = const.GLORYS_PASSWORD):
    import copernicusmarine
    output_directory = settings.DATA_DIR/ 'temp-data-dir'
    copernicusmarine.subset(
    dataset_id="cmems_mod_glo_phy_my_0.083deg_P1D-m", #daily cmems_mod_glo_phy_my_0.083deg_P1D-m  # monthly cmems_mod_glo_phy_my_0.083deg_P1M-m
    variables=["uo", "vo"],
    minimum_longitude=  dataset.longitude.min().item(),
    maximum_longitude=  dataset.longitude.max().item(),
    minimum_latitude=   dataset.latitude.min().item(),
    maximum_latitude=   dataset.latitude.max().item(),
    start_datetime=     pd.Timestamp(dataset.time.min().values),
    end_datetime=       pd.Timestamp(dataset.time.max().values),
    minimum_depth=      dataset.depth.min().item(),
    maximum_depth=      dataset.depth.max().item(),
    output_directory= output_directory,
    output_filename= output_filename, # name the download; saved as output_directory/output_filename
    overwrite= True,
    username= username,
    password=password,
    )
    return output_directory / output_filename

def download_and_merge_glorys(missing_slices: list):
    """Downloads each missing GLORYs slice and merges the patches into the existing on-disk file."""
    existing_ds = load_file_if_exists(FILE_DICT, 'GLORYs', return_empty=True)
    lat_grid, lon_grid, time_grid = _build_target_grid(grid_resolution= 1/12, freq=24)
    regridded = []
    if existing_ds is not None:
        existing_ds = existing_ds.load()
        existing_ds.close()
        src = existing_ds.longitude.values.astype("float64")
        print(repr(src[0]),  repr(float(lon_grid[0])),  src[0] - lon_grid[0])
        print(repr(src[-1]), repr(float(lon_grid[-1])), src[-1] - lon_grid[-1])
        print("below min:", lon_grid[0] < src[0], "| above max:", lon_grid[-1] > src[-1])
        regridded.append(existing_ds.interp(latitude=lat_grid, longitude=lon_grid, time = time_grid ))

    for i, missing_slice in enumerate(missing_slices):
        file_path = GLORYs_download(missing_slice, output_filename=f'GLORYs_patch_{i}.nc')
        file_path = settings.DATA_DIR/ 'temp-data-dir' / f'GLORYs_patch_{i}.nc'
        file = xr.open_dataset(file_path).load()
        file  = rename_dim_vars(file, required_dims=['latitude','longitude','time'], required_variables= ['uo','vo'])
        file = _round_coords(file)
        # file = _drop_overlapping_coords(file, existing_ds)
        regridded.append(file.interp(latitude =lat_grid, longitude = lon_grid, time = time_grid))

    merged = _merge_fill_nans(regridded)
    print(merged.isnull().sum())
    #merged.to_netcdf(settings.GLORYS_FILE)
    print(f'saved fixed file to {settings.GLORYS_FILE}')
    return merged

def ERA5_download(dataset: xr.Dataset, output_filename: str):
    """Downloads an ERA5 wind + stokes drift slice via the CDS API (all 4 variables, full hourly resolution)."""
    import cdsapi
    output_directory = settings.DATA_DIR / 'temp-data-dir'
    start, end = pd.Timestamp(dataset.time.min().values), pd.Timestamp(dataset.time.max().values)
    request = {
        "product_type": ["reanalysis"],
        "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind",
                     "u_component_stokes_drift", "v_component_stokes_drift"],
        "year":  [f'{y}' for y in range(start.year, end.year+1)],
        "month": [f'{m:02d}' for m in range(start.month, end.month+1)],
        "day":   [f'{d:02d}' for d in range(1, 32)],
        "time":  [f'{h:02d}:00' for h in range(24)],
        "data_format": "grib",
        "download_format": "unarchived",
        "area": [float(dataset.latitude.max().values)+0.25, float(dataset.longitude.min().values-0.25),
                  float(dataset.latitude.min().values-0.25), float(dataset.longitude.max().values+0.25)], # [north, west, south, east]
    }
    output_path = output_directory / output_filename
    client = cdsapi.Client()
    client.retrieve("reanalysis-era5-single-levels", request).download(target=str(output_path)) # names the download
    return output_path

def download_and_merge_era5(missing_slices: list):
    """Downloads each missing ERA5 slice and merges the patches into the existing on-disk file.
    Wind (0.25 deg) and stokes drift (0.5 deg) share no common grid, so every dataset gets interpolated
    onto one canonical lat/lon grid first (introducing NaNs outside its own coverage), then the
    interpolated datasets are combined by filling each other's NaN gaps."""
    existing_ds = load_file_if_exists(FILE_DICT, 'ERA5', return_empty=True)
    if existing_ds is not None:
        existing_ds = existing_ds.load()
        existing_ds.close() ## release the file handle before overwriting settings.ERA5_FILE below

    lat_grid, lon_grid, time_grid = _build_target_grid()
    regridded = []
    if existing_ds is not None:
        regridded.append(existing_ds.interp(latitude=lat_grid, longitude=lon_grid, time = time_grid ))

    for i, missing_slice in enumerate(missing_slices):
        year_slices = split_slice_years(missing_slice=missing_slice)
        for j, missing_slicei in enumerate(year_slices):
            file_path = ERA5_download(missing_slicei, output_filename=f'ERA5_patch_{i}_{j}.nc')
            file_path = settings.DATA_DIR / 'temp-data-dir' / f'ERA5_patch_{i}_{j}.nc'
            u10 = xr.open_dataset(file_path, engine= "cfgrib", backend_kwargs={"filter_by_keys": {'shortName': "10u"}}).sortby('latitude')
            v10 = xr.open_dataset(file_path, engine= "cfgrib", backend_kwargs={"filter_by_keys": {'shortName': "10v"}}).sortby('latitude')
            ust = xr.open_dataset(file_path, engine= "cfgrib", backend_kwargs={"filter_by_keys": {'shortName': "ust"}}).sortby('latitude')
            vst = xr.open_dataset(file_path, engine= "cfgrib", backend_kwargs={"filter_by_keys": {'shortName': "vst"}}).sortby('latitude')
            u10 = u10.interp(latitude = lat_grid, longitude = lon_grid, time = time_grid)
            v10 = v10.interp(latitude = lat_grid, longitude = lon_grid, time = time_grid)
            ust = ust.interp(latitude = lat_grid, longitude = lon_grid, time = time_grid)
            vst = vst.interp(latitude = lat_grid, longitude = lon_grid, time = time_grid)

            patch = xr.merge([u10,v10,ust,vst], compat='override')
            patch = patch.drop_vars(['expver', 'number'], errors='ignore') ## non-dimension coords ERA5 sometimes attaches
            patch = rename_dim_vars(patch, required_dims=['latitude', 'longitude', 'time'], required_variables=['uo', 'vo', 'ust', 'vst'])
            regridded.append(patch.interp(latitude=lat_grid, longitude=lon_grid, time = time_grid))
    
    merged = _merge_fill_nans(regridded)

    merged.to_netcdf(settings.ERA5_FILE)
    print(f'saved ERA5 file to {settings.ERA5_FILE}')
    return merged

def CLIM_download(dataset: xr.Dataset, output_filename: str):
    dataset = dataset[0]
    """Downloads a climatology slice via the ERDDAP griddap API (drifter_monthlymeans, U/V/eU/eV)."""
    import urllib.request, urllib.parse
    dim_order = ['ClimatologicalMonth', 'longitude', 'latitude'] # order expected by the griddap query
    dim_slices = ''.join(f'[({dataset[dim].min().item()}):1:({dataset[dim].max().item()})]' for dim in dim_order)
    query = ','.join(f'{var}{dim_slices}' for var in ['U', 'V', 'eU', 'eV'])
    url = f'https://erddap.aoml.noaa.gov/gdp/erddap/griddap/drifter_monthlymeans.nc?{urllib.parse.quote(query, safe="(),:.-")}'
    output_path = settings.DATA_DIR / 'temp-data-dir' / output_filename
    urllib.request.urlretrieve(url, output_path) # names the download
    return output_path

def download_and_merge_clim(missing_slice: list):
    dataslice = _target_range(ignore_time=True)

    dataslice = _missing_slice_dataset(dataslice, missing_dim='latitude', low = const.lat_min, high = const.lat_max ) ## release the file handle before overwriting settings.CLIMATOLOGY_MONTHLY below
    dataslice = dataslice.assign_coords(latitude = [const.lat_min_clim, const.lat_max_clim], longitude = [const.lon_min_clim, const.lon_max_clim])
    file_path = CLIM_download(missing_slice, output_filename=f'CLIM_patch.nc')
    patch = xr.open_dataset(file_path).load()
    patch = rename_dim_vars(patch, required_dims=['ClimatologicalMonth', 'latitude', 'latitude'], required_variables=['uo', 'vo', 'eU', 'eV'])
        


    patch.to_netcdf(settings.CLIMATOLOGY_MONTHLY)
    return patch

def print_slices_to_download(download_slices): 
    if len(download_slices) == 0: 
        print('No data to download GLORYs, ERA5, and Climatology are all complete')
    for key, slices in download_slices.items():
        print(f'{key} : {len(slices)} slices to download')
    for key, slices in download_slices.items():
        for s in slices:
            print(key)
            for dim in s.dims:
                print(dim, s[dim].min().values, s[dim].max().values)
            
def print_download_confermation(ds: xr.Dataset): 
    print('Range of Final Dataset')
    for dim in ds.dims:
        print(f'{dim}: {ds[dim].min().values} -> {ds[dim].max().values}')
    print('Number of Nans')
    for var in ds.data_vars:
        print(f'{var}:{ds[var].isnull().sum().item()}')

if __name__ =='__main__':
    glorys_check = check_glorys()
    era5_check = check_ERA5()
    clim_check = check_clim()

    download_entire_file = set([])
    download_slices = {}
    complete_files = set([])
    files = {'GLORYs': glorys_check, 'ERA5' : era5_check,'CLIM' :clim_check}
    for key, file in files.items(): 
        if isinstance(file, str) and file in ('No_file', 'bad_dims_vars'):
            download_entire_file.add(key)
            target_range = _target_range(depth_check= (key == 'GLORYs'), ignore_time= (key == 'CLIM'), month_range= (key == 'CLIM'))
            missing_dim = next(iter(target_range)) ## just grabs first 
            download_slices[key] = [_missing_slice_dataset(target_range, missing_dim, *target_range[missing_dim])]
        else:
            missing_slices = check_dataset_range(file, depth_check= (key == 'GLORYs'), ignore_time= (key =='CLIM'), month_range= (key == 'CLIM'))
            if not missing_slices:
                download_slices[key] = []
                complete_files.add(key)
            else:
                download_slices[key] = missing_slices
            file.close() ## release the lazy file handle so it doesn't lock the file when we overwrite it below

    print_slices_to_download(download_slices)

    ##first GLORYs 
    if download_slices.get('GLORYs'):
        GLORYs = download_and_merge_glorys(download_slices['GLORYs'])
        print_download_confermation(GLORYs)
    ## then ERA5
    if download_slices.get('ERA5'):
        ERA5 = download_and_merge_era5(download_slices['ERA5'])
        print_download_confermation(ERA5)
    # then climatology
    if download_slices.get('CLIM'):
        CLIM = download_and_merge_clim(download_slices['CLIM'])
        print_download_confermation(CLIM)
    

# Foreacsting of Drifting Fish Aggrogating Devices 

This repository has code to repoduce the results from Zerfass et al. 2026 (DOI). 
The project consists of scripts to **combine and clean** dFAD data from Satlink and Marine instrument, a tool kit (package) to **work with trajectories** stored in a Geopandas DataFrame, a **Lagrangian forecasting** script built on the Oceans Parcels package, **Analysis and uncertainty quantifications** of Forecast outputs, and **all figures** used in Zerfass et al., 2026. 

## Directory Structure
Map of directory, with a few important files/scripts highlighted (not all files included in map).
```text
functions/               # Definitions used through the repository
├── settings.py          # Points to Data locations, Output paths... 
├── parcels/ 
├─────── # functions used for forecasting 
scripts/
├── data_download/        # Downloads GLORYS, ERA5, Drifter Climatology 
├── FIG1_4.py             # Figures without Forecasting 
└── FIG5_9.py             # Figures that need forecast data
└── forecasts/            # All forecast methods 
├─────── Run_model_parallel.py # Generates Forecasts.
├─────── config_files/    # forecast config files 
```
## Creating an Environment and setup
Create and activate the environment: 

    conda env create -f environment.yml
    conda activate parcels
    python setup.py     # creates needed data and output directories

## Data and setup
settup.py creates a Data and Figure folder at `../Data/` and `../Figures/`. 
### Raw dFAD and drifter data -> cleaned datasets .
Place the raw Satlink and Marine Instruments data at `../Data/Palmyra_Data_CSV/Satlink` and `../Data/Palmyra_Data_CSV/MI`, respectively. Also, place raw drifter data in `../Data/Drifters`

To combine and clean this data into a singualar dFAD and Drifter file usesd in the rest of the directory:

    python scripts/Combine_clean_alldata.py           # dFAD data
    python scripts/Combine_process_drifter_data.py    # Drifter Data
 
These scripts save the dFADs into in a standard GeoPandas DataFrame saved as a .parquet. Each dFAD has its own row within the DataFrame. 

### Downloading GLORYS, ERA5, Drifter Climatology 
To download the Global model data from the Copurnicous marine store and NOAA. These all are saved in as NetCDF files (.nc) with Dimentions of (time, latitude, longitude) and variables of (uo, vo) for zonal and meridional velocities. If region is interest is not Palmyra change coords in `core\functions\project_constants.py`

    # Downloads data
    python scripts/data_download/download_alldata.py 
    # Interpolates climatology to Daily values
    python scripts/data_download/drifter_monthlymean_daily_values.py 
    # Interpolates Models to dFAD locations 
    python scripts/Pointwise_map_speed.py

## Generating Forecasts
```Text 
scripts/forecasts
└── No_forcast.py           # generates 'No Forecst' 
└── Percistance.py          # generates Persistence Forecasts
└── Run_model_parallel.py   # run Forecast though a velocity Field
``` 
To generate forecast first modify the config file with your target paramters. Within the config file you can change particle type (dFADs or drifters), velocity field, output name, number of threads for parallization, etc. 

    python scripts/forecasts/Run_model_parallel.py config_test.toml
    # Warning: this is computationally expensive. (4 years of forecasts with ~ 1 hour on 16 cores)

## Uncutainty Calculations - Qunatile Regression 
    python scripts/Generate_quantiles.py 

## Reproduce Figures 
    python scripts/FIG1_4.py    # Figures that do not need forecast data
    python scripts/FIG5_9.py    # Figures that rely on forecast data
    # schematic Figure
    python methods-schematic/Forecasting_methods.py 
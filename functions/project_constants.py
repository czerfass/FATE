""" File to hold project constants such as latitude, longitude box"""

## Geofenced region
lat_min = 4.4 
lat_max = 7.9

lon_min = -163.83334
lon_max = -160.41667175

padding = 0 ## extra room outside of geofenced region to download within 

## Time region 
time_min = '2021-06-27'
time_max ='2026-01-01'

# GLORYS 
GLORYS_DEPTHS  = [ 0.494 ,   1.5414,   2.6457,   3.8195,   5.0782,   6.4406,
         7.9296,   9.573 ,  11.405 ,  13.4671,  15.8101,  18.4956,
        21.5988,  25.2114,  29.4447,  55.7643, 109.7293]
GLORYS_USERNAME = None
GLORYS_PASSWORD = None


## clim goes from 0, 11
lat_min_clim = 0
lat_max_clim = 11
lon_min_clim = -165
lon_max_clim = -155
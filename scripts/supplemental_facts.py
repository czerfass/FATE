import pandas as pd 
import geopandas as gpd
import numpy as np 
import shapely as sp 
import matplotlib.pyplot as plt 
import pathlib 
import xarray as xr


import functions.settings as settings
import functions.funcs as funcs
import functions.output_functions as opf

def log_results(results:str, 
                file: pathlib.Path = (settings.FIGURES_PAPER_DIR / 'Supplemental_facts.txt')):
    with open(file,'a') as file:
        file.write(results+'\n\n')
    return 
    
def make_clear_outputfile(output_file:pathlib.Path):
    if output_file.exists():
        output_file.write_text('')
        print(f'cleared output in {output_file}')
    else:
        output_file.touch()
        print(f'created file at {output_file}')
    return output_file

def most_active_dFADs(l): 
    l['day'] = l.Time.dt.date
    most_dFADs_day = l.groupby('day')['BuoyID'].nunique().idxmax()
    text = f'Most unqiue dFAds active on one day: {most_dFADs_day} '
    log_results(text)

def days_no_dFADs(l):
    l['day'] = l.Time.dt.date
    active_days = pd.to_datetime(l['day'].unique())
    full_range = pd.date_range(l['day'].min(), l['day'].max(), freq='D')
    missing_days = full_range.difference(active_days).sort_values()

    if len(missing_days) == 0:
        text = f'No days without active dFADs between {full_range.min().date()} and {full_range.max().date()}'
        log_results(text)
        return

    # collapse consecutive missing days into contiguous ranges
    gaps = missing_days.to_series().diff().dt.days.fillna(1)
    group_ids = (gaps != 1).cumsum()
    ranges = missing_days.to_series().groupby(group_ids).agg(['first', 'last'])

    lines = [f'Days with no active dFADs (from {full_range.min().date()} to {full_range.max().date()}):']
    for start, end in zip(ranges['first'], ranges['last']):
        if start == end:
            lines.append(f'  {start.date()}')
        else:
            lines.append(f'  {start.date()} - {end.date()}')
    log_results('\n'.join(lines))

def residence_time(l:pd.DataFrame): 
    l = l.sort_values('Time')
    l['entertime'] = l.groupby('BuoyID')['Time'].transform('first')
    l['exittime'] = l.groupby('BuoyID')['Time'].transform('last')
    l = l.drop_duplicates('BuoyID', keep='first')
    l['res_time'] = l['exittime'] - l['entertime']
    mean_res_time = l['res_time'].mean()
    text = f'Residence Time (mean): {mean_res_time}'
    log_results(text)
    return l

def dFAD_density(l):
    l = l[l.Time > pd.Timestamp('2022-01-01')]
    time_range = (l.Time.max() - l.Time.min()).total_seconds()
    nobservation = len(l)
    sample_period = 3600*4 # 4 hours [s]
    density = (nobservation/time_range) * (sample_period) * (1/3**2)
    text = f'Density of dFADs: {density:0.2f} dFADs/ 1x1 degress'
    log_results(text)

def Reviewer1_3(merged, qdata, qempty, target_leadtimes = [24,72,5*24,7*24]):
    from FIG5_9 import _plot_reliability_diagram
    import xarray as xr
    # q_empty = opf.quantile_regression(merged, 
    #                                   timerange= [min(target_leadtimes) -8,max(target_leadtimes) +8], 
    #                                   use_var=False, use_lat=False,  use_speed_dif=False) #timerange= [64,80]
    merged = merged[merged.Time >= '2025-01-01']
    def plot_calibration_row(merged, qempty, qdata, ax0, ax1, fig, target_leadtime):
        filtered = opf.filter_forecastdata_regression_bin(merged, target_leadtime)
        for i in range(1, 13):
            filter_month = opf.filter_forecastdata_month(filtered.copy(), i)
            fig, ax0 = _plot_reliability_diagram(filter_month, qempty.sel(leadtime = target_leadtime, method = 'nearest'),
                                                label=i, fig=fig, ax=ax0, plot_diagonal=False,
                                                subtitle= rf'$Error_{{q,{target_leadtime}}} ()$')
            fig, ax1 = _plot_reliability_diagram(filter_month, qdata.sel(leadtime=target_leadtime, method='nearest'),
                                    label=i, fig=fig, ax=ax1, plot_diagonal=False,
                                    subtitle= rf'$Error_{{q,{target_leadtime}}}' + r'(U_{error}, lat, Var_{30day})$')
            ax0.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
            ax1.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
            handles, labels = ax1.get_legend_handles_labels()
        return ax0, ax1
    fig, axs = plt.subplots(4,2, figsize = (5,10))
    for t, axsi in zip(target_leadtimes, axs):
        axa, axb = axsi
        plot_calibration_row(merged,qempty, qdata, axa, axb, fig, t)
    fig.tight_layout()
    return fig

if __name__ == '__main__':
    ds = gpd.read_parquet(settings.dFAD_DATA) 
    Forecast_data = settings.FORECAST_DIR / 'cmems_bias_pers_meanremoved_2026.csv'
    fc = pd.read_csv(Forecast_data)
    output_data = settings.DATA_DIR / 'regression_quantiles_leadtimes_cmems_bias_pers_meanremoved_2026_holdout_2025.nc'
    qempty_data = settings.DATA_DIR / 'regression_quantiles_leadtimes_cmems_bias_pers_meanremoved_2026_empty_holdout_2025.nc'
    plot_outputpath = settings.FIGURES_PAPER_DIR 

    fc["Time"] = pd.to_datetime(fc["Time"])
    fc['error_km'] = funcs.haversine_df(fc, "lat_true", "lon_true", "lat_forcast", "lon_forcast")
    ## Unpacking True dFAD data into one list
    longlist = funcs.generate_longlist(ds, extra_columns=['mapped_v', 'mapped_v_oscar', 'mapped_u', 'mapped_u_oscar'])
    longlist = longlist.rename(columns={'mapped_v': 'v_mapped', 'mapped_v_oscar': 'v_mapped_OSCAR',
                                        'mapped_u': 'u_mapped', 'mapped_u_oscar': 'u_mapped_OSCAR'})

    merged = opf.merged_dataframe_add_all_columns(fc, ds)
    qdata =  xr.load_dataset(output_data)
    qempty = xr.load_dataset(qempty_data)
    # output_path = settings.FIGURES_PAPER_DIR 
    # output_file = output_path / 'Supplemental_facts.txt'

    # make_clear_outputfile(output_file)

    # most_active_dFADs(longlist)
    # days_no_dFADs(longlist)
    # residence_time(longlist)
    # dFAD_density(longlist)

    fig = Reviewer1_3(merged = merged, qdata=qdata, qempty = qempty)
    fig_name = plot_outputpath /'Reviewer1_3.jpg'
    fig.savefig(fig_name)
    print(f'Figure saved to {fig_name}')
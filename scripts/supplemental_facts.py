import pandas as pd 
import geopandas as gpd
import numpy as np 
import shapely as sp 
import matplotlib.pyplot as plt 
import pathlib 

import functions.settings as settings
import functions.funcs as funcs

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

if __name__ == '__main__':
    dFADs = gpd.read_parquet(settings.dFAD_DATA)
    longlist = funcs.generate_longlist(dFADs, extra_columns= ['mapped_u','mapped_v',])

    output_path = settings.FIGURES_PAPER_DIR 
    output_file = output_path / 'Supplemental_facts.txt'

    make_clear_outputfile(output_file)

    most_active_dFADs(longlist)
    days_no_dFADs(longlist)
    residence_time(longlist)
    dFAD_density(longlist)


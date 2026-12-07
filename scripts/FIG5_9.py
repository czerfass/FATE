

import numpy as np 
import pandas as pd 
import geopandas as gpd
import functions.funcs as funcs 
import functions.output_functions as opf
import xarray as xr
import os
import functions.settings as settings
from FIG1_4 import label_subplots

"""Genrates Regression for forecast errors. Error(qauntile, leadtime, initial_speed_dif, latitude)
"""



## loading the data
ds = gpd.read_parquet(settings.dFAD_DATA) 
Forecast_data = settings.FORECAST_DIR / 'cmems_bias_pers_meanremoved_2026.csv'
fc = pd.read_csv(Forecast_data)
output_data = settings.DATA_DIR / 'regression_quantiles_leadtimes_cmems_bias_pers_2026.nc'
plot_outputpath = settings.FIGURES_PAPER_DIR 


fc["Time"] = pd.to_datetime(fc["Time"])
fc['error_km'] = funcs.haversine_df(fc, "lat_true", "lon_true", "lat_forcast", "lon_forcast")
## Unpacking True dFAD data into one list
longlist = funcs.generate_longlist(ds, extra_columns=['mapped_v', 'mapped_v_oscar', 'mapped_u', 'mapped_u_oscar'])
longlist = longlist.rename(columns={'mapped_v': 'v_mapped', 'mapped_v_oscar': 'v_mapped_OSCAR',
                                    'mapped_u': 'u_mapped', 'mapped_u_oscar': 'u_mapped_OSCAR'})

merged = opf.merged_dataframe_add_all_columns(fc, ds)

import matplotlib.pyplot as plt 
import matplotlib.gridspec as gridspec
from matplotlib.ticker import PercentFormatter

FILE_FORMAT = 'jpg'  # default output format, overridden via --png CLI flag

# FIG 4
def FIG5():
    data= {
        'No Forecast':     ['No_forecast', 'forestgreen'],
        'Climatology':      ['climatology_2026', 'dodgerblue'],
        'Persistence':      ['persistence', 'blueviolet'],
        'GLORYs':             ['CMEMS_2026', 'orange'],
        'GLORYs+bias' :       ['cmems_bias_meanremoved_2026', 'red'],
        'GLORYs+bias+Persistence' : ['cmems_bias_pers_meanremoved_2026', 'black'],
    }

    # Access all colors
    colors = [v[1] for v in data.values()]

    dslist  = []
    filenames = []
    for key, item in data.items(): 
        ds = pd.read_csv( settings.FORECAST_DIR / (item[0]+'.csv'))
        dslist.append(ds)
        filenames.append(item[0])



    bins = np.arange(0,7*24+1,4)
    bins[0] = 0.1
    skill_score = True ## False: does not interpolate 
    recalc_skill_score = True  #(True: takes a 5-10 minutes to run)
    #Outputs to be plotted
    ltes = []
    stds = []
    stds_low = []
    sss = []
    dslist_notinterp = []

    for i, dsi in enumerate(dslist):
        dsi = opf.add_starttime(dsi)
        dsi.loc[dsi["leadtime"] == 0, ["lat_forcast", "lon_forcast"]] = np.nan
        dsi['error_km'] = opf.haversine_df(dsi, "lat_true", "lon_true", "lat_forcast", "lon_forcast")
        dsi["lead_bins"] = pd.cut(dsi["leadtime"], bins, right= True)
        dslist_notinterp.append(dsi) 

        ltei = dsi.groupby("lead_bins", observed=False).apply(opf.calculate_rmse, include_groups=False).to_numpy()
        pad = np.array([0])
        ltei  = np.concat([pad, ltei])
        ltes.append(ltei)
        
        stdi = dsi.groupby("lead_bins", observed=False)["error_km"].quantile(0.9)
        stdi = np.concat([pad, stdi])
        stds.append(stdi)
        stdi_low = dsi.groupby("lead_bins", observed=False)["error_km"].quantile(0.3)
        stdi_low = np.concat([pad, stdi_low])
        stds_low.append(stdi_low)

        if recalc_skill_score: 
            ##Interpolates Data onto regular intervals, caching to disk so it's only computed once
            interp_dir = settings.FORECAST_DIR / 'skill_score_interpolated'
            # interp_dir.mkdir(parents=True, exist_ok=True)
            interp_path = interp_dir / f'{filenames[i]}_interp.csv'
            if interp_path.exists():
                print(f'loading cached interpolated skill score {list(data.keys())[i]}')
                dsi = pd.read_csv(interp_path)
            else:
                print(f'Interpolating dataset {list(data.keys())[i]}')
                dsi = opf.add_starttime(dsi)
                dsi = dsi.groupby(['BuoyID','starttime'], observed= False).apply(opf.interpolate_data, include_groups = False).reset_index(level=['BuoyID', 'starttime']).reset_index(drop=True)
                dsi.to_csv(interp_path, index=False)
            print(f'calcuating skill score {list(data.keys())[i]}')
            dsi = dsi.groupby(['BuoyID','starttime'], observed= False).apply(opf.dtrue, include_groups = False).reset_index(level=['BuoyID', 'starttime']).reset_index(drop=True)
            dsi['dlat_true_km'] = dsi['dlat_true']*110
            dsi['dlon_true_km'] =dsi['dlon_true']*110
            dsi["lead_bins"] = pd.cut(dsi["leadtime"], bins, right= True)
            # Calc Error_km and RMSE of displacement 
            dsi['error_km'] = opf.haversine_df(dsi, "lat_true", "lon_true", "lat_forcast", "lon_forcast")
            dsi["lead_bins"] = pd.cut(dsi["leadtime"], bins, right= True)

            n_tol = 1.0  
            dsi = dsi.sort_values(['BuoyID', 'starttime', 'leadtime']).reset_index(drop=True)
            g = dsi.groupby(['BuoyID', 'starttime'], observed=False)

            # dl_i -> l_o,i -> sum(l_o,i)
            dsi['d']       = np.hypot(dsi['dlat_true_km'], dsi['dlon_true_km'])  # dl_i
            dsi['dcum']    = g['d'].transform('cumsum')        # l_o,i
            dsi['l_o_sum'] = g['dcum'].transform('cumsum')     # denominator

            # d_i -> sum(d_i)
            dsi['error_cum'] = g['error_km'].transform('cumsum')   # numerator

            # s(N), evaluated at every N
            dsi['s'] = np.where(dsi['l_o_sum'] > 0,
                                dsi['error_cum'] / dsi['l_o_sum'],
                                np.nan)
            dsi['skillscore'] = (1 - dsi['s'] / n_tol).clip(lower=0)
            ### printing d/l for each method. 
            leadbins = dsi.lead_bins.unique()
            dsi_7 = dsi[dsi.lead_bins == leadbins[-1]]
            print(f'd/l : {dsi.dcum.mean()/dsi.error_km.mean():0.2f}')
            ss = dsi.groupby("leadtime", observed=False)['skillscore'].mean()
            ss = ss.reindex(bins).to_numpy()  # align to full bins so all datasets stack to the same shape
            sss.append(ss)
            dslist[i] = dsi
        # saving so doesnt have to recalulate
    
    if recalc_skill_score:
        sss_df = pd.DataFrame(np.stack(sss).T, index=bins, columns=list(data.keys()))
        sss_df.index.name = 'leadtime_hrs'
        sss_df.to_csv(settings.DATA_DIR / 'skill_scores.csv')
        print(f'saved skill scores to {settings.DATA_DIR / 'skill_scores.csv'}')

    sss_df = pd.read_csv(settings.DATA_DIR / 'skill_scores.csv', index_col='leadtime_hrs')
    sss = [sss_df[col].to_numpy() for col in sss_df.columns]

    errorbars = True
    fig = plt.figure(figsize=(10,10), dpi = 400)
    gs = gridspec.GridSpec(3, 2, width_ratios=[3,3], height_ratios= [5,5,3])
    labels = list(data.keys())
    #bins = np.linspace(0,8*24,2*24+1)
    if skill_score == True: 
        ax0 = fig.add_subplot(gs[:2,0])
        ax1 = fig.add_subplot(gs[:2,1])
        ax2 = fig.add_subplot(gs[2,:])
        #ax3 = fig.add_subplot(gs[2,1])
    else:     
        ax0 = fig.add_subplot(gs[:,0])
        ax1 = fig.add_subplot(gs[:,1])

    for i in range(len(dslist)):
        # asymmetric error bars: 30th quantile below, 70th quantile above RMSE
        yerr0 = [np.maximum(ltes[i][:13] - stds_low[i][:13], 0), np.maximum(stds[i][:13] - ltes[i][:13], 0)]
        yerr1 = [np.maximum(ltes[i][:] - stds_low[i][:], 0), np.maximum(stds[i][:] - ltes[i][:], 0)]
        alpha = 1
        ls = '-'
        if labels[i] in ['No Forecast', 'Climatology']:
            yerr0 = None
            yerr1 =  None
            alpha = 0.5
            ls = '--'
        if errorbars: 
            ax0.errorbar(bins[0:13], ltes[i][:13], lw = 2, yerr = yerr0, color = colors[i],
                        capsize = 6  , errorevery=4, elinewidth= 0.5, mew = 3, alpha = alpha, ls = ls)
            ax1.errorbar(bins[:]/24, ltes[i][:], lw =2, yerr = yerr1 , label = labels[i],  color =  colors[i],
                        capsize = 6  , errorevery=9, elinewidth= 0.5, mew = 3, alpha =  alpha, ls = ls)
        if not errorbars: 
            ax0.plot(bins[0:13], ltes[i][:13], lw = 2,  color = colors[i], alpha = alpha, ls = ls)
            ax1.plot(bins[:]/24, ltes[i][:], lw = 2,  color = colors[i], alpha = alpha, ls = ls)

        if skill_score == True: 
            ax2.plot(sss_df.index / 24, sss_df.iloc[:, i], color=colors[i], lw=2, ls = ls, alpha =  alpha)

    #limits
    ax0.set_xticks(np.linspace(0,52,14))
    ax0.set_xlim(0,50)
    ax0.set_ylim(0,75)
    #ax0.set_ylim(0,150)
    ax1.set_xlim(0,7.1)
    ax1.set_ylim(0,240)
    ax1.set_xticks(np.linspace(0,7,8))

    ax0.set_ylabel("Displacement error (RMSE) (km)")
    ax0.set_xlabel("Lead Time (hrs)")
    ax1.set_xlabel("Lead Time (days)")
    ax0.grid(alpha = 0.1)
    ax1.grid(alpha = 0.1)

    # Draw on ax1 the same data-window shown in ax0 (ax0 x is hours, ax1 x is days)
    x0_hr, x1_hr = ax0.get_xlim()
    y0, y1 = ax0.get_ylim()

    zoom_box = plt.Rectangle((x0_hr / 24.0, y0), (x1_hr - x0_hr) / 24.0, y1 - y0,
                            fill=False, edgecolor="black", linestyle="--", linewidth=1.5, zorder=10)
    ax1.add_patch(zoom_box)
    if skill_score == True:
        ax2.set(xlim = [0,7.15],ylim = [-0.1,1], ylabel = 'Skill Score', xlabel ='days')
        ax2.grid(alpha = 0.1)

    fig.legend(loc='upper center', bbox_to_anchor=(3.2/7, 0.08),
            fancybox=True, shadow=True, ncol=3)
    fig.suptitle("Forecasting Position Errors by method \n dFADs 2022/01 - 2026/01")
    ax0, ax1, ax2 = label_subplots([ax0, ax1, ax2])

    fig.tight_layout()
    plt.subplots_adjust(bottom=0.1)
    fig.savefig( settings.FIGURES_PAPER_DIR /  f"FIG5.{FILE_FORMAT}", format=FILE_FORMAT)
    print(f'Figure 4 saved to: {settings.FIGURES_PAPER_DIR / f"FIG5.{FILE_FORMAT}"} ')

def table1(): # table1 
    from functions.corrections import Calc_Z, calc_R_anything, Regression, regression_u
    ds = gpd.read_parquet(settings.dFAD_DATA) 
    # table of wind corrilations at depths 1,5,15,30 
    # and forecast errors at 24, 7 days

    ##loading the data
    data = {      
        '1m' :       'cmems_2026_1m',
        '5m' :       'cmems_2026_5m', 
        '15m' :      'cmems_2026', 
        '30m' :      'cmems_2026_30m', 
        '55m' :      'cmems_2026_55m', 
        '110m' :     'cmems_2026_110m', 
        'Stokes':    'cmems_2026_stokes',   
        'Wind' :     False,
        '1m_bias' :  'cmems_2026_1m_bias_meanremoved', 
        '5m_bias' :  'cmems_2026_5m_bias_meanremoved', 
        '15m_bias' : 'cmems_bias_meanremoved_2026', 
        '30m_bias' : 'cmems_2026_30m_bias_meanremoved',
        '55m_bias' : 'cmems_2026_55m_bias_meanremoved',
        '110m_bias' :'cmems_2026_110m_bias_meanremoved',
        'Stokes_bias':'cmems_2026_stokes_bias_meanremoved', 
        'Wind_bias': 'cmems_bias_wind_meanremoved_2026', 
    } 
    windll = funcs.generate_longlist(ds, extra_columns = ['mapped_u', 'mapped_v', 
                                                            'mapped_u_winds', 'mapped_v_winds',
                                                            'mapped_u_1', 'mapped_v_1',
                                                            'mapped_u_5', 'mapped_v_5',
                                                            'mapped_u_30', 'mapped_v_30',
                                                            'mapped_u_55', 'mapped_v_55',
                                                            'mapped_u_110', 'mapped_v_110', 
                                                            'mapped_u_stokes', 'mapped_v_stokes'])
    windll['Time']   = pd.to_datetime(windll.Time)
    windll['U']      = windll.x_speed       + 1j*windll.y_speed
    windll['Uo_W']      = windll.mapped_u_winds + 1j*windll.mapped_v_winds
    windll['Uo_1m']   = windll.mapped_u_1     + 1j*windll.mapped_v_1
    windll['Uo_5m']   = windll.mapped_u_5     + 1j*windll.mapped_v_5
    windll['Uo_15m']     = windll.mapped_u       + 1j*windll.mapped_v
    windll['Uo_30m']  = windll.mapped_u_30    + 1j*windll.mapped_v_30
    windll['Uo_55m']  = windll.mapped_u_55    + 1j*windll.mapped_v_55
    windll['Uo_110m']  = windll.mapped_u_110    + 1j*windll.mapped_v_110
    windll['Uo_stokes'] = windll.mapped_u_stokes + 1j*windll.mapped_v_stokes


    ## make table to fill 
    Longlist_inx =      ['1m' , '5m' , '15m', '30m', '55m', '110m', 'stokes', 'W']
    depths =            ['1m' , '5m' , '15m', '30m', '55m', '110m', '15m', '15m']
    Model_names =       ['Currents 1m', 'Currents 5m','Currents 15m','Currents 30m','Currents 55m','Currents 110m', 'Currents 15m + Stokes', 'Currents 15m + Wind'] 

    table = pd.DataFrame(columns= [ 'Eq',
                                     r'$\lvert R \rvert$', 
                                     r'$\lvert Z_1 \rvert$', 'phase $(Z_1)$',  
                                     r'$\lvert Z_2 \rvert$', 'phase $(Z_2)$', 
                                     # r'$\lvert Z_3 \rvert$', 'phase $(Z_3)$', 
                                    #'Error 1 Day' , 'Bias Error 1 Day',
                                    'Error 7 Day' , 'Bias Error 7 Day'],
                         index= Model_names)
    d0 = ''
    # d1 = r'$U = Z_1 * U^{\prime})$'
    eq1 = '8a'
    eq2 = '8b'
    Eqs = [ eq1, eq1, eq1, eq1, eq1, eq1, eq2, eq2, eq2]

    table.index.name = 'Model (m)'
    for n, i, in enumerate(Model_names): ## calcs corrilation 
        if Eqs[n] == eq1: 
            Z = Calc_Z( windll['Uo_' + Longlist_inx[n]], windll.U)
            windll['Urecon'] = Z*windll['Uo_'+Longlist_inx[n]]
            R = calc_R_anything(windll['U'], windll['Urecon'])
            table.at[i, r'$\lvert Z_1 \rvert$'] = np.abs(Z)
            table.at[i, 'phase $(Z_1)$'] = np.angle(Z,deg  = True)
            table.at[i, 'phase $(Z_2)$'] = ''
            table.at[i, r'$\lvert Z_2 \rvert$'] = ''
        if Eqs[n] == eq2: 
            coefficients = Regression(windll, U = "U", W =  'Uo_'+ Longlist_inx[n], Uo= 'Uo_15m')
            print(coefficients)
            windll_recon = regression_u(windll, coefficients, Uo = 'Uo_15m', W = 'Uo_'+Longlist_inx[n], suffix = "recon" )
            R = calc_R_anything(windll_recon['U'], windll_recon['Ureg_recon'])
            table.at[i, r'$\lvert Z_1 \rvert$'] = np.abs(coefficients[0])
            table.at[i, 'phase $(Z_1)$'] = np.angle(coefficients[0],deg  = True)
            table.at[i, r'$\lvert Z_2 \rvert$'] =  np.abs(coefficients[1])
            table.at[i, 'phase $(Z_2)$'] = np.angle(coefficients[1], deg = True )
    
        table.at[i, r'$\lvert R \rvert$'] = np.abs(R)


    for n, i in enumerate(Model_names): 
        table.at[i, 'Eq'] = Eqs[n]
        file = list(data.values())[n]  
        if file:
            forecasts = pd.read_csv(settings.FORECAST_DIR / (file + '.csv'))
            # errors1 = opf.RMSE_one_leadtime(forecasts, 1*24)
            # table.at[i, 'Error 1 Day'] = errors1
            errors7 = opf.RMSE_one_leadtime(forecasts, 7*24 -2)
        else: 
            errors7 = ''
        table.at[i, 'Error 7 Day'] = errors7

        file = data[(list(data.keys())[n] + '_bias' )]
        if file: 
            forecasts_bias = pd.read_csv(settings.FORECAST_DIR / ( file + '.csv'))
            errors1 = opf.RMSE_one_leadtime(forecasts_bias, 1*24)
            errors7 = opf.RMSE_one_leadtime(forecasts_bias, 7*24 -2)
            # table.at[i, 'Bias Error 1 Day'] = errors1
        else: 
            errors7 = ''
        table.at[i, 'Bias Error 7 Day'] = errors7

    output_name = settings.FIGURES_PAPER_DIR / 'Table1.tex'
    # table.to_csv(output_name, float_format='%.4f')
    table.reset_index().to_latex(output_name,
    index=False,
    escape=False, 
    float_format='%.4f'  # IMPORTANT
)
    # import dataframe_image as dfi
    # # Export table image with floats rounded to 3 decimal places
    # table = table.style.format(precision=3)
    # dfi.export(table, settings.FIGURES_PAPER_DIR / 'Table1.png', use_mathjax=True)  
    # print(f'Table1 Saved to: {output_name}')

def table2():
    from functions.corrections import Calc_Z, calc_R_anything, Regression, regression_u, calc_pearson
    ds = gpd.read_parquet(settings.dFAD_DATA) 
    windll = funcs.generate_longlist(ds, extra_columns = ['mapped_u', 'mapped_v', 
                                                          'mapped_u_clim', 'mapped_v_clim'
                                                        ])
    windll['Time']   = pd.to_datetime(windll.Time)
    windll['U']      = windll.x_speed       + 1j*windll.y_speed
    windll['Uo_15m'] = windll.mapped_u      + 1j*windll.mapped_v
    windll['U_clim'] = windll.mapped_u_clim + 1j*windll.mapped_v_clim


    Methods = [ r'$U - \langle U \rangle$', 
                r'$U - U_{clim}(t,\mathrm{lat})$',
                r'$\bar{U_i}$', 
                r'$U - \bar{U_i}$']
    model_names = ['Currents 15m'] * len(Methods)
    table = pd.DataFrame(columns=['Method', r'$\lvert R \rvert$', 'arg(R)', r'$r_u$', r'$r_v$'])

    def calc_row(U, W, mean, method_name, mean_w=None):
        row = []
        row.append(method_name)
        if mean_w is None:
            mean_w = mean
        if isinstance(mean, str):
            mean_real = 'mean'
            mean_imag = 'mean'
        else:
            mean_real = np.real(mean)
            mean_imag = np.imag(mean)
        if isinstance(mean_w, str):
            mean_w_real = 'mean'
            mean_w_imag = 'mean'
        else:
            mean_w_real = np.real(mean_w)
            mean_w_imag = np.imag(mean_w)

        R = calc_R_anything(U, W, mean, mean_w)
        r_u = calc_pearson(np.real(U), np.real(W), mean=mean_real, mean_w=mean_w_real)
        r_v = calc_pearson(np.imag(U), np.imag(W), mean=mean_imag, mean_w=mean_w_imag)
        row.append(np.abs(R))
        row.append(np.angle(R, deg=True))
        row.append(r_u)
        row.append(r_v)
        return row

    def calc_row_segment_means(dFADs, method_name):
        import functions.Autocorrelation as auto 
        dFAD_trajs = auto.get_trajectories(dFADs, segment_length=7, maxdt=48, dt =4)
        model_trajs = auto.get_trajectories(dFADs, 7, 48, 4, u= 'mapped_u', v ='mapped_v')
        dFAD_umeans = np.array(dFAD_trajs.Umeans)
        model_umeans = np.array(model_trajs.Umeans)
        return calc_row(dFAD_umeans, model_umeans,mean = 'means', method_name = method_name)
    
    def calc_row_within_segment(dFADs, method_name): 
        import functions.Autocorrelation as auto
        ## Could try to calc num and denominator independently
        dFAD_trajs = auto.get_trajectories(dFADs, segment_length=7, maxdt=48, dt =4)
        model_trajs = auto.get_trajectories(dFADs, 7, 48, 4, u= 'mapped_u', v ='mapped_v')
        row =[]
        Us = []
        U_means= []
        model_Us = []
        model_U_means = []
        Rs = []

        for dFAD_traj, model_traj in zip(dFAD_trajs, model_trajs):
            Us.extend(dFAD_traj.U)
            traj_length = len(dFAD_traj.U)
            U_means.extend([dFAD_traj.Umean]*traj_length)
            model_Us.extend(model_traj.U)
            traj_length = len(model_traj.U)
            model_U_means.extend([model_traj.Umean]*traj_length)
            Rs.append(calc_R_anything(dFAD_traj.U, model_traj.U, ) )
            ## another way of calcuating the mean R of each segments
        print(f'Mean segment R {np.abs(np.mean(Rs))}, arg(R) {np.mean(np.angle(Rs, deg = True))}')
        return calc_row(np.array(Us), np.array(model_Us), mean = np.array(U_means),
                        mean_w = np.array(model_U_means), method_name= method_name)

    row0 = calc_row(windll.U,windll.Uo_15m, mean= 'mean', method_name =Methods[0] )
    row1 = calc_row(windll.U, windll.Uo_15m, windll.U_clim, method_name =Methods[1])
    row2 = calc_row_segment_means(dFADs = ds, method_name = Methods[2])
    row3 = calc_row_within_segment(ds, method_name = Methods[3])
    table.loc[0] = row0
    table.loc[1] = row1
    table.loc[2] = row2
    table.loc[3] = row3

    output_name = settings.FIGURES_PAPER_DIR / 'Table2.tex'
    table.to_latex(output_name,
                   index=False,
                   escape=False,
                   float_format='%.4f')
    print(f'saved Table 2: {output_name}')


def FIG6(): # FIG 6
    """ 
    Makes three plots 
    1) showing errors as a function of speed_error and the latitude 
    2) Showing the regression (predicted errors on the same data)
    """
    ##________________________________
    ## FIG5
    fig = plt.figure(figsize=(10,5), dpi = 400)
    gs = gridspec.GridSpec(3, 2, width_ratios= [2,1])
    ax = fig.add_subplot(gs[0,1]) # dFAD speed hist
    ax2 = fig.add_subplot(gs[2,1]) # Initial speed diff hist
    ax3 = fig.add_subplot(gs[1,1]) # model speed hist
    ax1 = fig.add_subplot(gs[:,0])
    cmap = plt.cm.inferno
    ofset = 6## ofsets in 4 hour incruments  # this is the start time if ofset = 6, first time plotted with 24hr. 
    timerange = 18
    variable = "initial_speed_dif_mag"
    for i in range(timerange):
        if i % 2 == 1:
            continue
        speedbins, binned_errors = opf.Projection_binning(merged,variable, i*2+ofset)
        ax1.scatter(speedbins[binned_errors.index.codes], binned_errors, label=f"{round((i*2+ofset)*4/24,1)}-{round((i*2+ofset+1)*4/24, 1)} days", color=cmap(i/timerange))
    ax1.set_ylabel("Forecast Positions Error km")
    ax1.set_xlabel(r'Initial speed error $ |\mathbf{u_{FAD}} - \mathbf{u_{GLORYS}}|$')
    ax1.set_xlim(0,0.8)
    ax1.set_ylim(0,155)
    ax1.set_title(
    "Initial speed error "
    r"$|\mathbf{u}_{FAD} - \mathbf{u}_{GLORYS}|$"
    "\nvs displacement errors\n")
    ax1.grid(alpha = 0.25)
    ax1.legend()

    ## plotting Innitial speed error Histogram
    bins = np.linspace(0,1, 20)
    counts, bin_edges = np.histogram(merged[variable].dropna(), bins=bins)
    ax2.bar(bin_edges[:-1], counts / counts.sum() * 100, width=np.diff(bin_edges), align='edge', alpha=0.7)
    ax2.yaxis.set_major_formatter(PercentFormatter())
    # ax2.set_ylabel("Initial speed error $ |\mathbf{u_{FAD}} - \mathbf{u_{GLORYS}}|$")
    ax2.set_xlabel(r'Initial speed error $ |\mathbf{u_{FAD}} - \mathbf{u_{GLORYS}}|$' '\n [$m s^{-1}$]')
    ax2.set_xlim(0,1)

    # ## plotting Initial_dFAD_speed
    merged['speed_xy'] = (merged.x_speed**2 + merged.y_speed**2)**(1/2)
    merged['inital_dFAD_speed'] = merged.groupby(["BuoyID", "starttime"],  observed=False)['speed_xy'].transform("first")
    merged['model_speed'] = (merged.u_mapped**2 + merged.v_mapped**2)**(1/2)
    merged['initial_model_speed']=  merged.groupby(["BuoyID", "starttime"],  observed=False)['model_speed'].transform("first")
    print(merged.inital_dFAD_speed.min(), merged.inital_dFAD_speed.max())
    nbins = 20
    counts, bin_edges = np.histogram(merged['inital_dFAD_speed'].dropna(), bins=bins)
    ax.bar(bin_edges[:-1], counts / counts.sum() * 100, width=np.diff(bin_edges), align='edge', alpha=0.7)
    ax.yaxis.set_major_formatter(PercentFormatter())
    # ax.set_ylabel("Initial speed error $ |\mathbf{u_{FAD}} - \mathbf{u_{GLORYS}}|$")
    ax.set_xlabel('Initial dFAD Speeds [$m s^{-1}$]')
    ax.set_xlim(0,1)

    nbins = 20
    counts, bin_edges = np.histogram(merged['initial_model_speed'].dropna(), bins=bins)
    ax3.bar(bin_edges[:-1], counts / counts.sum() * 100, width=np.diff(bin_edges), align='edge', alpha=0.7)
    ax3.yaxis.set_major_formatter(PercentFormatter())
    # ax3.set_ylabel("Initial speed error $ |\mathbf{u_{FAD}} - \mathbf{u_{GLORYS}}|$")
    ax3.set_xlabel('GLORYs Initial Speeds [$m s^{-1}$]')
    ax3.set_xlim(0,1)

    fig.tight_layout()
    ax1, ax, ax2, ax3 = label_subplots([ax1, ax, ax3, ax2])
    output_name  = plot_outputpath / f'FIG6.{FILE_FORMAT}'
    fig.savefig(output_name, format=FILE_FORMAT)
    print(f'Figure6 Saved to: {output_name}')

def FIG7(): #produces figure 7
    import matplotlib.gridspec as gridspec
    ## loading the data
    ds = gpd.read_parquet(settings.dFAD_DATA) 
    Forecast_data = settings.FORECAST_DIR / 'cmems_bias_pers_meanremoved_2026.csv'
    fc = pd.read_csv(Forecast_data)
    output_data = settings.DATA_DIR / 'regression_quantiles_leadtimes_cmems_bias_pers_2026_vars.nc'

    fc["Time"] = pd.to_datetime(fc["Time"])
    fc['error_km'] = funcs.haversine_df(fc, "lat_true", "lon_true", "lat_forcast", "lon_forcast")
    ## Unpacking True dFAD data into one list
    longlist = funcs.generate_longlist(ds, extra_columns=['mapped_v', 'mapped_v_oscar', 'mapped_u', 'mapped_u_oscar'])
    longlist = longlist.rename(columns={'mapped_v': 'v_mapped', 'mapped_v_oscar': 'v_mapped_OSCAR',
                                        'mapped_u': 'u_mapped', 'mapped_u_oscar': 'u_mapped_OSCAR'})

    merged = opf.merge_forecast_true(fc, longlist)
    merged = opf.add_starttime(merged)
    merged["speed"] = np.sqrt(merged.x_speed**2 + merged.y_speed**2)
    merged = opf.calc_intial_speed_dif(merged)
    merged = opf.calc_iniial_lat(merged)
    merged = opf.calc_intial_dFAD_var(merged, longlist, window = 30, center = False)
    # Data setup for figures 7+ (binned error analysis)
    outputs = xr.load_dataset(output_data)

    angle_var = "initial_angle"
    speed_var = "initial_speed_dif_mag"
    lat_var  = "initial_lat"
    target_leadtime = 24*3
    target_quantile = 0.7

    merged = merged.sort_values(by = "leadtime")
    target_leadtime_lower = target_leadtime - 4
    merged_start = merged.query("leadtime > @target_leadtime_lower").drop_duplicates(subset = ["BuoyID", "starttime"])
    target_leadtime_upper = target_leadtime + 4
    merged_start = merged_start.query("leadtime < @target_leadtime_upper")

    # Create 2D bins
    speed_bins = np.linspace(0, 1, 8)
    lat_bins = np.arange(4.5,7.75,0.5)
    #speed_bins = np.delete(speed_bins, [-3,-2])

    merged_start["speed_bin"] = pd.cut(merged_start[speed_var], speed_bins)
    merged_start["lat_bin"] = pd.cut(merged_start["initial_lat"], lat_bins)

    # need to to get the larget intercelts from the regression
    q  = outputs.sel(leadtime = target_leadtime, q=target_quantile,  method = 'nearest')      

    X,Y = np.meshgrid( lat_bins, speed_bins)

    # Each subplot covers a range of 30-day rolling dFAD velocity variance,
    # represented in the background contour by a single representative value.
    var_ranges = [(0, 0.06), (0.06, 0.16)]
    var_reps = [0.05, 0.1]
    fig = plt.figure(figsize = (12,6), dpi = 400)
    gs = gridspec.GridSpec(2,5, width_ratios = [0.3,1,1,0.3,0.05], height_ratios = [1,0.25])
    ax0 = fig.add_subplot(gs[0,0:2])
    ax1 = fig.add_subplot(gs[0,2:4])
    cax = fig.add_subplot(gs[0,4])
    hax = fig.add_subplot(gs[1,1:3])
    

    # box plot
    # hax.hist(merged_start.var_rolling, bins = 20)
    hax.boxplot(merged_start.var_rolling, orientation='horizontal', widths =0.75 )
    hax.spines['bottom'].set_visible(False)
    hax.spines['right'].set_visible(False)
    hax.spines['left'].set_visible(False)
    hax.tick_params(labelleft=False)
    hax.set_yticks([])
    hax.set_yticklabels([])
    hax.xaxis.tick_top()
    hax.set_title(r'Distribution of $\sigma^2_{30day}$',bbox=dict(facecolor='white', pad=0.5,edgecolor = 'none'))
    hax.text(-0.01, 0.8, r'$\sigma^2_{30day}$', rotation = 90,transform=hax.transAxes, 
             bbox = dict(facecolor ='white',edgecolor = 'k', lw = 1))
    hax.axvline(var_reps[0], color ='grey', lw =0.8)
    hax.axvline(var_reps[1], color ='grey', lw =0.8)
    axs = [ax0, ax1]
    for ax, (var_lo, var_hi), var_rep in zip(axs, var_ranges, var_reps):
        error_values = (q.Intercept.values + q.initial_lat.values*X
                        + q.initial_speed_dif_mag.values*Y + q.var_rolling.values*var_rep)
        cbar = ax.contourf(X,Y,error_values, levels = 40, cmap='RdYlBu_r', vmin=30, vmax=100)

        subset = merged_start.query("var_rolling >= @var_lo and var_rolling < @var_hi")
        grouped = subset.groupby(["lat_bin", "speed_bin"], observed=False)['error_km']
        binned = grouped.quantile(target_quantile).rename('error_km').reset_index()
        counts = grouped.size().rename('count').reset_index()
        binned = pd.merge(binned, counts, on = ['lat_bin', 'speed_bin'], how = 'left')
        binned = binned[binned['count'] > 0]

        # Simple bin center (midpoint of the interval), not the data-weighted center
        binned['initial_lat'] = binned['lat_bin'].apply(lambda iv: iv.mid).astype(float)
        binned['initial_speed_dif_mag'] = binned['speed_bin'].apply(lambda iv: iv.mid).astype(float)
        binned['predicted_errors'] = (q.Intercept.values
                                       + q.initial_speed_dif_mag.values*binned['initial_speed_dif_mag']
                                       + q.initial_lat.values*binned['initial_lat']
                                       + q.var_rolling.values*var_rep)

        sizes = binned['count'] / 1000 * 100
        scatter = ax.scatter(binned['initial_lat'], binned['initial_speed_dif_mag'], s = sizes,
                   facecolor = 'none', edgecolor = 'black', linewidth = 1.2,alpha = 0.75)

        ax.set(xlim = [4.5,7.5])
        ax.set_xlabel("Initial latitude")
        ax.set_ylabel("Initial Speed Difference")
        #ax.set_title(f"var_rolling: [{var_lo:.2f}, {var_hi:.2f})\nz = {q.Intercept:.2f} +{q.initial_lat:.3f}* lat + {q.initial_speed_dif_mag:.2f} *" + r"$u_{error}$" + f" + {q.var_rolling:.2f}*{var_rep}", fontsize = 9)
        ax.set_title(r'$\sigma^2_{30day}$:' f' {var_rep}')
        R_s = 1 - np.sum((binned.error_km - binned.predicted_errors)**2)/np.sum((binned.error_km - np.mean(binned.error_km))**2)
        print(f'Corrilation between regression qunatile and observed quantile for var_rolling [{var_lo}, {var_hi}): {R_s:.2f}')

    # Dot-size key, placed to the right of the colorbar
    handles, labels = scatter.legend_elements(prop="sizes", num=5, func = lambda x : x*10, markerfacecolor= 'none')
    ax0.legend(handles, labels, title="# of forecasts", loc="upper right")
    

    fig.suptitle(
    r"Predicted Error Based off $u_{error}$, $lat$ and $\sigma^2_{30day}$"
    f"\n$E_{{{target_quantile}, {target_leadtime}}}(u_{{error}}, lat, \\sigma^2_{{30day}}) = {{{ q.Intercept.values:0.2f}}} + {{{ q.initial_speed_dif_mag.values:0.2f}}}*u_{{error}} {{{q.initial_lat.values:0.2f}}}*lat + {{{q.var_rolling.values:0.2f}}}*\\sigma^2_{{30day}}$"
                )
    #fig.suptitle(r"Predicted Error Based off $y_{error}$, $lat_i$ and $\sigma^2_{30day}$" f"\nQuantile: {target_quantile:.2f} at lead time: {target_leadtime} hr.\nDot size scaled by sample count per bin")
    fig.colorbar(cbar, cax = cax, label = "Error (km)")
    fig.tight_layout()
    from matplotlib.patches import Polygon
    for ax, var_rep in zip(axs, var_reps):
        apex = fig.transFigure.inverted().transform(hax.get_xaxis_transform().transform((var_rep, 1)))
        top_left = fig.transFigure.inverted().transform(ax.transAxes.transform((0, 0)))
        top_right = fig.transFigure.inverted().transform(ax.transAxes.transform((1, 0)))
        triangle = Polygon([apex, top_left, top_right], closed=True, transform=fig.transFigure,
                            facecolor='lightgrey', edgecolor='grey', linewidth=0.8,
                            alpha=0.3, zorder=0, clip_on=False)
        fig.add_artist(triangle)
    ax0 ,ax1, hax = label_subplots([ax0 ,ax1, hax])
    output_name = plot_outputpath / f'FIG7.{FILE_FORMAT}'
    fig.savefig(output_name, format=FILE_FORMAT)
    print(f'Figure7 saved to: {output_name}')

def FIG8():  ## produces figure 8
    import functions.draw_forecast_cones as cones
    fc0 = pd.read_csv(settings.FORECAST_DIR / 'cmems_bias_pers_meanremoved_2026.csv')
    dFADs = gpd.read_parquet(settings.dFAD_DATA)
    qdata = xr.load_dataset(settings.DATA_DIR / 'regression_quantiles_leadtimes_cmems_bias_pers_2026_vars.nc')

    fc0.Time = pd.to_datetime(fc0.Time)

    merged_fc0 = opf.merged_dataframe_add_all_columns(fc0, dFADs)

    fig , axs = plt.subplots(1,2, figsize = (10,5), dpi = 400)
    ax0 , ax1 = axs.flatten()
    cones.plot_Forecast_from_dFAD_index([merged_fc0], dFADs, qdata, 255, 2, fig, ax0)
    cones.plot_Forecast_from_dFAD_index([merged_fc0], dFADs, qdata, 278, 1, fig, ax1)
    ax0, ax1 = label_subplots([ax0,ax1])
    output_name = plot_outputpath / f'FIG8.{FILE_FORMAT}'
    fig.savefig(output_name, format=FILE_FORMAT)
    print(f'Figure7: saved to: {output_name}')

def FIG9():
     #_________________________________
    cmems = xr.open_dataset(settings.DATA_DIR / 'cmems_monthly.nc')
    dFADs = gpd.read_parquet(settings.dFAD_DATA)
    longlist = funcs.generate_longlist(dFADs)
    Forecast_data = settings.FORECAST_DIR / 'cmems_bias_pers_meanremoved_2026.csv'
    fc = pd.read_csv(Forecast_data)
    fc = opf.Prime_forecast_dataframe(fc)
    merged = opf.merged_dataframe_add_all_columns(fc, dFADs)
    qdata = xr.load_dataset(settings.DATA_DIR / 'regression_quantiles_leadtimes_cmems_bias_pers_2026_vars.nc')

    from matplotlib.gridspec import GridSpec
    # loading data
    merged["startday"] = merged.groupby(['BuoyID', 'starttime'], observed= False)['starttime'].transform('first')
    merged['startday'] = merged['startday'].dt.date
    
    bins = np.linspace(0,8*24,2*24+1)
    merged["lead_bins"] = pd.cut(merged["leadtime"], bins)
    binlist = merged["lead_bins"].unique()
    a  =binlist[18] #72 hours
    fclt =  merged.groupby('lead_bins', observed= False).get_group(a).copy() 
    fclt_daily = fclt.groupby('startday', observed= False)['error_km'].median()
    fclt_daily = fclt_daily.to_frame(name ='error_km').reset_index()
    fclt_daily['error30day'] = fclt_daily['error_km'].rolling(30,1,).median()
    ##calcuating expected error at 72 hours 
    def reconstruct_errors(fclt,qdata, leadtime_label = '72', qlabel = '2'):
        fclt[f'error_km_{leadtime_label}_{qlabel}']= (qdata.Intercept.values 
                                                     + qdata.initial_speed_dif_mag.values*fclt['initial_speed_dif_mag'] 
                                                     + qdata.initial_lat.values*fclt['initial_lat'] 
                                                     + qdata.var_rolling.values*fclt['var_rolling'])
        return fclt
    qdata72 = qdata.sel(leadtime = 70, q= 0.7, method = 'nearest')
    fclt = reconstruct_errors(fclt, qdata72, leadtime_label='72', qlabel ='75')
    qdata72 = qdata.sel(leadtime = 70, q= 0.5, method = 'nearest')
    fclt = reconstruct_errors(fclt, qdata72, leadtime_label='72', qlabel ='50')
    qdata72 = qdata.sel(leadtime = 70, q= 0.25, method = 'nearest')
    fclt = reconstruct_errors(fclt, qdata72, leadtime_label='72', qlabel ='25')
    
    
    # Compute daily expected values for all quantiles
    fclt_daily_expect_75 = fclt.groupby('startday', observed= False)['error_km_72_75'].mean()
    fclt_daily_expect_75 = fclt_daily_expect_75.to_frame(name = 'error_km_72_75').reset_index()
    fclt_daily_expect_75['error_km_72_75_30day'] = fclt_daily_expect_75['error_km_72_75'].rolling(30,1,).mean()
    
    fclt_daily_expect_50 = fclt.groupby('startday', observed= False)['error_km_72_50'].mean()
    fclt_daily_expect_50 = fclt_daily_expect_50.to_frame(name = 'error_km_72_50').reset_index()
    fclt_daily_expect_50['error_km_72_50_30day'] = fclt_daily_expect_50['error_km_72_50'].rolling(30,1,).mean()
    
    fclt_daily_expect_25 = fclt.groupby('startday', observed= False)['error_km_72_25'].mean()
    fclt_daily_expect_25 = fclt_daily_expect_25.to_frame(name = 'error_km_72_25').reset_index()
    fclt_daily_expect_25['error_km_72_25_30day'] = fclt_daily_expect_25['error_km_72_25'].rolling(30,1,).mean()
    
    # Merge all quantile expectations
    fclt_daily_expect = fclt_daily_expect_50.copy()
    fclt_daily_expect['error_km_72_75_30day'] = fclt_daily_expect_75['error_km_72_75_30day']
    fclt_daily_expect['error_km_72_25_30day'] = fclt_daily_expect_25['error_km_72_25_30day']

    fclt_daily['starttime'] = pd.to_datetime(fclt_daily.startday)
    fclt_daily['month'] = fclt_daily.starttime.dt.month
    fclt_daily['day'] = fclt_daily.starttime.dt.day

    #Calc Poofiles
    longlist['year'] = longlist.Time.dt.year
    longlist['month'] = longlist.Time.dt.month
    month_bins = np.array([1,4,7,10,13])
    longlist['season'] = pd.cut(longlist['month'], month_bins, right = False) # makes it [a,b) months 1-3, 4-6,7-9, 10-12
    lat_bins = np.arange(4.5,7.76, 0.25)
    longlist['lat_bin'] = pd.cut(longlist.lats, lat_bins, right = False)


    ##calc Cross over point of SEC/NECC (ZERO crossing)
    cmems = cmems.sel(latitude = slice(4.5, 7.75))
    uo_profile = cmems.sel(depth=15.81007, method='nearest').mean(dim='longitude').uo
    ## calc dFAD profiles, 
    
    def calc_lat_profile_errors(longlist, lat_bins = np.arange(4.5,8.01, 0.50)):
        longlist = longlist.copy()
        lat_centers = lat_bins[:-1] + np.diff(lat_bins)/2 
        longlist['lat_bin'] = pd.cut(longlist.lats, lat_bins, right = False)
        longlist['day'] = longlist.Time.dt.date
        longlist.sort_values('lat_bin')
        profile = longlist.groupby('lat_bin', observed=False)['x_speed'].mean()
        profile_var = longlist.groupby('lat_bin', observed = False)['x_speed'].std()
        profile_dFAD_days = longlist.groupby('lat_bin', observed = False)['day'].nunique()
        profile_error = profile_var.values/np.sqrt(profile_dFAD_days.values)
        return lat_centers, profile.values, profile_error
    
    longlist = longlist.sort_values(['year', 'month'])
    monthly_groups =  longlist.groupby(['year', 'month'], observed = False)
    profiles = np.zeros((len(lat_bins) -1, monthly_groups.ngroups))
    profiles_error = profiles.copy()
    groups = list(monthly_groups.groups)
    time_list = []
    for i in range(len(groups)): 
        month = monthly_groups.get_group(groups[i])
        lat_centers, profile, profile_error = calc_lat_profile_errors(month, lat_bins)
        profiles[:,i] = profile
        profiles_error[:,i] = profile_error
        time_list.append(pd.Timestamp(f'{month.year.iloc[0]} - {month.month.iloc[0]}'))
    time_list = np.array(time_list) + pd.Timedelta(15, 'Days')
    dFADs_maxs = np.nanargmax(profiles, axis= 0 )

    def calc_var(group):
        return group.x_speed.var() + group.y_speed.var()
    longlist['day'] = longlist.Time.dt.date
    varts = longlist.groupby('day', observed = False).apply(calc_var, include_groups=False).reset_index(name = 'var')
    varts = varts.rename(columns = {'day': 'startday'})
    varts['var30day'] = varts['var'].rolling(30,10, ).mean()
    varts['var90day'] = varts['var'].rolling(90,10,).mean()


    fig= plt.figure(figsize=(10,10), dpi=500)
    gs = GridSpec(4, 4, height_ratios=[0.75, 1, 1, 0.05])
    ax22 = fig.add_subplot(gs[1,:])
    ax0 = fig.add_subplot(gs[0,:])
    ax3 = fig.add_subplot(gs[2,:])
    #ax4 = fig.add_subplot(gs[3,:])
    cax3 = fig.add_subplot(gs[3,:])

    ## Top pannel - Var left axis, Forecast errors right axis
    ax0b = ax0.twinx()
    ax0.plot(varts.startday, varts.var30day , label = r'Daily dFAD $\sigma^2_{30day}$')
    ax0b.plot(fclt_daily.startday, fclt_daily.error30day, color = 'k', label = 'Daily Mean Forecast Error (observed)')
    # Plot predicted error envelope with quantiles
    startday = fclt_daily_expect.startday
    ax0b.fill_between(startday, 
                      fclt_daily_expect['error_km_72_25_30day'], 
                      fclt_daily_expect['error_km_72_75_30day'],
                      alpha=0.1, color='g', label='Daily 25th-75th percentile (predicted)')
    ax0b.plot(startday, fclt_daily_expect['error_km_72_50_30day'], 
              color='g', linewidth=2, label='Daily 50th percentile (predicted)')
    ax0.set(ylabel = r'$\sigma ^2$',xlim = [pd.Timestamp('2022-01-01'), pd.Timestamp('2026-01-01')])
    
    for d in pd.to_datetime(['2022-01-01', '2023-01-01', '2024-01-01', '2025-01-01']):
        ax0.axvline(d, color='k', lw=0.8)
    ax0b.set_ylabel('72hr Forecast error (km)')
    ax0.legend(loc='lower left')
    ax0b.legend(loc='lower right')
    ## pannel 2 and 3. GLORYS velocity dFAD velocities
    # custom color bar 
    from matplotlib.colors import LinearSegmentedColormap

    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('gray')
    vmax = float(np.nanpercentile(np.abs(uo_profile.values), 98))
    pcm = ax22.pcolormesh(uo_profile.time.values +pd.Timedelta(15, 'Days'), uo_profile.latitude.values,
                          uo_profile.values.T,
                          cmap=cmap, vmin=-vmax, vmax=vmax, shading='auto')

    #plots Max speeds 
    ax22.scatter(uo_profile.time.values +pd.Timedelta(15, 'Days') , uo_profile.idxmax(dim = 'latitude').values, s = 20, c = 'k')
    ax22.set_ylabel('Latitude')
    ax22.set_xlim(pd.Timestamp('2022-01-01'), pd.Timestamp('2026-01-01'))
    ax22.set_ylim(4.5,7.75)
    ax22.set_title('GLORYs Mean Zonal Velocity')
    ax3.pcolormesh(time_list, lat_centers, profiles, 
                   cmap=cmap, vmin=-vmax, vmax=vmax, shading='auto')
    ax3.scatter(time_list, lat_centers[dFADs_maxs], s = 20, c= 'k')
    ax3.set_xlim(pd.Timestamp('2022-01-01'), pd.Timestamp('2026-01-01'))
    ax3.set_ylim(4.5,7.75)
    ax3.set_title('dFAD Mean Zonal Velocity')
    ax3.set_ylabel('Latitude')

    # ax4.pcolormesh(time_list, lat_centers, profiles_error, 
    #                cmap=cmap, vmin=-vmax, vmax=vmax, shading='auto')
    # ax4.set_xlim(pd.Timestamp('2022-01-01'), pd.Timestamp('2026-01-01'))
    # ax4.set_ylim(4.5,7.75)
    # ax4.set_title('Zonal Velocity Standard Error')
    # ax3.set_ylabel('Latitude')
    for d in pd.to_datetime(['2022-01-01', '2023-01-01', '2024-01-01', '2025-01-01']):
        ax22.axvline(d, color='k', lw=0.8)
        ax3.axvline(d, color ='k' , lw = 0.8)
    fig.colorbar(pcm, cax=cax3, label='Zonal Velocity (m/s)', orientation='horizontal')

    # shared x-label for the top-row profile panels
    ax0.set_title(r'Daily $\sigma^2_{30day}$ and Forecast Error ')
    fig.suptitle(r'Yearly Variations in Currents and Errors')
    fig.tight_layout()
    ax0, ax22, ax3 = label_subplots([ax0, ax22, ax3])

    ## calculating Pattern corrilation
    model_patern = uo_profile.interp(latitude = lat_centers, time = time_list).transpose('latitude', 'time').to_numpy().flatten()
    dFAD_pattern = profiles.flatten()
    mask = ~(np.isnan(model_patern) | np.isnan(dFAD_pattern))
    pattern_corr = np.corrcoef(model_patern[mask], dFAD_pattern[mask])[0,1]
    print(f'Pattern Correilation {pattern_corr:0.2f}')
    output_name = plot_outputpath / f'FIG9.{FILE_FORMAT}'
    fig.savefig(output_name, format=FILE_FORMAT, bbox_inches='tight')
    print(f'Figure8 saved to: {output_name}')

    # calc corrilaton between Variance rolling mean and dFAD forecast errors
    # means STD error of zonal velocity profile 0.0429 m s-1, std erorr 0.016
    fclt_varts = fclt_daily.merge(varts, how = 'left', on = 'startday')
    print('corrilation between 30 day forecast errors and 30 day variance:')
    print(fclt_varts['error30day'].corr(fclt_varts['var30day'].shift(3)))

def FIG10():
    ## Spead and calibration of regregression vs no model. 
    import matplotlib.gridspec as gridspec
    def plot_reliability_diagram(merged, q_data, fig=None, ax=None, label=None, plot_diagonal=True, subtitle = None): 
        """Plots a reliability diagram with forecast probability (q value based on the initial conditions from the observed displacement error)
        vs frequency on the y axis. 
        merged has already been filtered to one leadtime window"""
        if fig is None: 
            fig, ax = plt.subplots()
        qs = q_data.q.values
        observed_frequencies = np.zeros_like(qs)

        for i, q in enumerate(qs):
            q_i = q_data.sel(q=q)
            # Compute the predicted error threshold for each observation given its initial conditions
            predicted_threshold = (q_i.Intercept.values
                                + q_i.initial_speed_dif_mag.values * merged['initial_speed_dif_mag']
                                + q_i.initial_lat.values * merged['initial_lat']
                                + q_i.var_rolling.values * merged['var_rolling'])
            # Fraction of actual errors below the predicted threshold
            observed_frequencies[i] = (merged['error_km'] < predicted_threshold).mean()

        ax.plot(qs, observed_frequencies, marker='o', label=label)
        if plot_diagonal:
            ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
        ax.set_xlabel('Forecast quantile', fontsize=12)
        ax.set_ylabel('Observed frequency', fontsize=12)
        title = ''
        if subtitle is not None:
            title += subtitle
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        return fig, ax

    filtered = opf.filter_forecastdata_regression_bin(merged, leadtime=24*4, leadtime_window_size=2, initial_lat=7, initial_lat_window_size=1, 
                                                inital_speed_dif_mag=0.6, initial_speed_dif_window=0.3, 
                                                var_rolling= 0.1, var_rolling_window=0.1)
    qdata = xr.load_dataset(settings.DATA_DIR / 'regression_quantiles_leadtimes_cmems_bias_pers_2026_vars.nc')
    q_empty = opf.quantile_regression(merged, timerange= [64,80], use_var=False, use_lat=False,  use_speed_dif=False)
    fig = plt.figure(figsize= (8,8), dpi  =400)
    gs = gridspec.GridSpec(3,2, height_ratios=[1,0.2,0.8])
    ax0 = fig.add_subplot(gs[0,0])
    ax1 = fig.add_subplot(gs[0,1])
    lax = fig.add_subplot(gs[1,:])
    ax2 = fig.add_subplot(gs[2,:])
    filtered = opf.filter_forecastdata_regression_bin(merged, 72)
    for i in range(1, 13):
        filter_month = opf.filter_forecastdata_month(filtered.copy(), i)
        fig, ax0 = plot_reliability_diagram(filter_month, q_empty.sel(leadtime = 72, method = 'nearest'),
                                            label=i, fig=fig, ax=ax0, plot_diagonal=False,
                                            subtitle= r'$Error_{q,72} ()$')
        fig, ax1 = plot_reliability_diagram(filter_month, qdata.sel(leadtime=72, method='nearest'),
                                label=i, fig=fig, ax=ax1, plot_diagonal=False,
                                subtitle= r'$Error_{q,72} (U_{error}, lat, Var_{30day})$')
                                #subtitle= r'$Error_{q,t_l} (U_{error}, lat)$')
                                #subtitle= r'$Error_{q,t_l} (U_{error}, Var_{30day})$')
    ax0.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    ax1.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    handles, labels = ax1.get_legend_handles_labels()
    lax.legend(handles, labels, title='Month', loc='center', ncol=7)
    lax.axis('off')

    ## plotting spread 
    def plot_distribution_of_errors(merged_forecast, q_data, fig = None , ax = None, lower_pred = [20,40], upper_pred = [60,80], nbins = 20, leadtime = 72, q = 0.7):
        q_data = q_data.sel(q = q, leadtime = leadtime, method = 'nearest')
        if (fig or ax) is None: 
            fig, ax = plt.subplots()
        merged_forecast['predicted'] = (q_data.Intercept.values
                        + q_data.initial_speed_dif_mag.values * merged_forecast['initial_speed_dif_mag'].values
                        + q_data.initial_lat.values * merged_forecast['initial_lat'].values
                        + q_data.var_rolling.values * merged_forecast['var_rolling'].values)
        #print(merged_forecast['predicted'].describe())
        merged_lower = merged_forecast[(merged_forecast.predicted >= lower_pred[0]) & (merged_forecast.predicted <= lower_pred[1] )]
        merged_upper = merged_forecast[(merged_forecast.predicted >= upper_pred[0]) & (merged_forecast.predicted <= upper_pred[1] )]
        print(len(merged_lower))
        print(len(merged_upper))

        ax.hist(merged_upper['error_km'], bins = nbins, density=True, facecolor= 'none', edgecolor ='b', label = f'[{upper_pred[0]}, {upper_pred[1]}]')
        ax.hist(merged_lower['error_km'], bins = nbins, density=True, facecolor= 'none', edgecolor ='g', label = f'[{lower_pred[0]}, {lower_pred[1]}]')

        lower_q = merged_lower['error_km'].quantile(0.7)
        upper_q = merged_upper['error_km'].quantile(0.7)
        delta_median = upper_q - lower_q
        ax.axvline(lower_q, color='g', linestyle='--', linewidth=1.5, alpha =0.7)
        ax.axvline(upper_q, color='b', linestyle='--', linewidth=1.5, alpha =0.7)
        y_annot = ax.get_ylim()[1] * 0.9
        ax.annotate('', xy=(upper_q, y_annot), xytext=(lower_q, y_annot),
                    arrowprops=dict(arrowstyle='<->', color='k'))
        ax.text((lower_q + upper_q) / 2, y_annot*0.83, f'$\\Delta$0.7 quantile \n{delta_median:.1f} km',
                ha='center', va='bottom', fontsize=9)

        ax.legend(title= f'Predicted error q: {q}')
        ax.set_xlabel('Observed Forecast displacement error (km)')
        ax.set_ylabel('Fequancy')
        title = 'Observed Errors Binned by Predicted Errors' + f'\n $leadtime: {{{leadtime}}}$'
        ax.set_title(title,fontweight='bold')
        return fig, ax 

    filtered = opf.filter_forecastdata_regression_bin(merged, leadtime=24*3, leadtime_window_size=2)

    fig, ax2 = plot_distribution_of_errors(filtered, qdata, lower_pred=[10,30], upper_pred=[60, 80], nbins=30, fig= fig, ax= ax2)
    fig.suptitle('Calibration', fontweight ='bold')
    fig.tight_layout()
    ax0, ax1, ax2 = label_subplots([ax0, ax1, ax2])
    output_name = plot_outputpath / f'FIG10.{FILE_FORMAT}'
    fig.savefig(output_name, format=FILE_FORMAT)
    print(f'Figure10: saved to: {output_name}')

def table3():
    """Shows Paramaters from qunatile regression at a few key leadtimes and variables.
    x = leadtimes [6,24,72,7*24 ]
    y = q [0.25, 0.5, 0.75, 0.9]
    """
    qs = xr.open_dataset(settings.DATA_DIR / 'regression_quantiles_leadtimes_cmems_bias_pers_2026_vars.nc')
    table = pd.DataFrame(columns =  [6,24,72,160], index= [0.25, 0.5, 0.75, 0.9])
    table.index.name = 'qunatiles'
    table.columns.name= 'leadtimes' 
    for q in table.index.values:
         for l in table.columns.values:
            abcd = []
            qi = qs.interp(q = q, leadtime = l)
            abcd.append(qi.Intercept.values)
            abcd.append(qi.initial_speed_dif_mag.values)
            abcd.append(qi.initial_lat.values)
            abcd.append(qi.var_rolling.values)
            result_string = ", ".join(f"{x:.2f}" for x in abcd)
            table.at[q,l] = result_string
    
    table.index = pd.Index([f'{float(q):.2f}' for q in table.index], name=table.index.name)

    output_name = settings.FIGURES_PAPER_DIR / 'Table3.tex'
    table.to_latex(output_name,
                    index=True,
                    escape=False,
                    float_format='%.2f')
    print(f'saved Table 3: {output_name}')

def FIG11():
    """Test Figure: Plot of the regression slopes as a function of lead time (t_l)
     How IQR of the regression for all paramters."""  
    qs = xr.open_dataset(settings.DATA_DIR / 'regression_quantiles_leadtimes_cmems_bias_pers_2026_vars.nc')
    qs = qs.interp(q =[0.1, 0.3, 0.5, 0.7, 0.9])
    qs = qs.assign_coords(leadtime = qs.leadtime/24)
    fig, axs = plt.subplots(4, 1, sharex=True, figsize=(8, 8), dpi=300)
    fig.subplots_adjust(hspace=0)
    ax0, ax1, ax2, ax3 = axs.flatten()
    leadtimes = qs.leadtime.values

    def plot_var(qs, variable, fig, ax, color='k'):
        ax.plot(leadtimes, qs.sel(q=0.5)[variable].values, color=color)
        ax.fill_between(leadtimes, qs.sel(q=0.3)[variable].values,
                        qs.sel(q=0.7)[variable].values, color=color, alpha=0.5)
        ax.fill_between(leadtimes, qs.sel(q=0.1)[variable].values,
                        qs.sel(q=0.9)[variable].values, color=color, alpha=0.15)
        return fig, ax
    def label_units(ax, label): 
        ax.text(0.01, 0.5, label, transform = ax.transAxes, 
                ha='left', va='center',rotation=90, fontsize = 10)
        return ax
    fig, ax0 = plot_var(qs, 'Intercept', fig, ax0, color='k')
    ax0.set_ylabel('Intercept', )
    ax0 = label_units(ax0, r'[km]')

    fig, ax1 = plot_var(qs, 'initial_speed_dif_mag', fig, ax1, color = 'r')
    ax1.set_ylabel(r'$u_{error}$',)
    ax1 = label_units(ax1, r'[km s m$^{-1}$]')

    fig, ax2 = plot_var(qs, 'initial_lat', fig, ax2, color = 'b')
    ax2.set_ylabel('lat', )
    ax2 = label_units(ax2, r'[km deg$^{-1}$]')

    fig, ax3 = plot_var(qs, 'var_rolling', fig, ax3, color = 'g')
    ax3.set_ylabel(r'$\sigma^2_{30day}$', )
    ax3 = label_units(ax3, r'[km s$^2$ m$^{-2}$]')

    for ax in axs:
        ax.set_xlabel('Leadtime')
    ax0.set_title(r'Parameters a,b,c,d from $E_{t_l,q}(u_{error}, lat, \sigma^2_{30day})$', fontsize = 14)
    label_subplots([ax0, ax1,ax2,ax3], outside= False)

    output_name = settings.FIGURES_DIR/f'FIG11_test.{FILE_FORMAT}'
    fig.savefig(output_name, format = FILE_FORMAT )
    print(f'Saved fig to: {output_name}')
    
if __name__ =='__main__': 
    import argparse

    all_targets = [ 'table1','table2', 'FIG5', 'FIG6', 'FIG7', 'FIG8', 'FIG9', 'FIG10','table3', 'FIG11']
    func_map = {
        'table1': table1,
        'table2': table2,
        'FIG5':   FIG5,
        'FIG6':   FIG6,
        'FIG7':   FIG7,
        'FIG8':   FIG8,
        'FIG9' : FIG9,
        'FIG10' : FIG10, 
        'table3': table3, 
        'FIG11' : FIG11,
    }

    parser = argparse.ArgumentParser(description='Generate figures and tables for the dFAD forecasting paper.')
    parser.add_argument(
        'targets',
        nargs='*',
        choices=all_targets,
        metavar='TARGET',
        help=f'Figures/tables to produce. Choices: {all_targets}. Defaults to all if omitted.',
    )
    parser.add_argument('--png', action='store_true',
                        help='Save figures as PNG instead of PDF (default: PDF).')
    args = parser.parse_args()
    FILE_FORMAT = 'png' if args.png else 'jpg'

    targets = args.targets if args.targets else all_targets
    for target in targets:
        print(f'starting {target}')
        func_map[target]()
from manim import * 
import numpy as np
import geopandas as gpd
import pandas as pd 
from functions.output_functions import Prime_forecast_dataframe , Querry_IDs_startdates
import xarray as xr
import argparse 

import functions.settings as settings
from Plot_tools import Plottools
from Plot_state import PlotState

class CreatePlot(Scene):
    def construct(self):
        self.camera.background_color = WHITE
        state = PlotState()
        tools = Plottools(state)
        tools.state.reset()
        plane1 = tools.plot_everything_subplot(dFADs, dFAD_index, [ persistence, no_forecast] , starttime = starttime, forecast_length = pd.Timedelta(4, 'days'), location= DOWN )
        
        plane2 = tools.plot_everything_subplot(dFADs, dFAD_index, climatology, starttime = starttime , forecast_length = pd.Timedelta(4, 'days'),
                                               currents_dataset= clim)
        plane3 = tools.plot_everything_subplot( dFADs, dFAD_index, fc_glorys, starttime = starttime , forecast_length = pd.Timedelta(4, 'days'),
                                               currents_dataset= GLORYs)
        plane4 = tools.plot_everything_subplot(dFADs, dFAD_index, [fc_glorys_bias, fc_glorys_bias_pers], starttime = starttime , forecast_length = pd.Timedelta(4, 'days'),
                                               currents_dataset= GLORYs, bias_correction= True)
        row1 = VGroup(plane1, plane2)
        row2 = VGroup(plane3, plane4)
        row1.arrange(RIGHT, buff=1)
        row2.arrange(RIGHT, buff=1)
        group = VGroup(row1, row2).arrange(DOWN)
        
        scene_legend = Plottools.build_legend(state.legend_items) if state.legend_items else None
        if scene_legend:
            scene_legend.next_to(group, DOWN, buff=0.3)
            group.add(scene_legend)
        text_main = Tex(f'Forecasting Methods',color=BLACK, font_size=50)
        starttime_str = pd.Timestamp(state.starttime_str).date().strftime('%Y-%m-%d')
        text_sub = Tex(f'4 Day Forecasts for {state.dFAD_name} on {starttime_str}', color=BLACK, font_size=30) #.next_to(text_main, DOWN, buff = 0.3)
        text_group = VGroup(text_main, text_sub).arrange(DOWN, buff = 0.3)
        text_group.next_to(group, UP, buff=0.5)  
        group.add(text_group)
        group = Plottools.fit_to_screne(group)
        self.add(group)

        # self.play(AnimationGroup(FadeIn(plane1), FadeIn(plane2), lag_ratio=0.4), run_time=2)
        # self.play(AnimationGroup(FadeIn(plane3), FadeIn(plane4), lag_ratio=0.4), run_time=2)
        # if scene_legend:
        #     self.play(FadeIn(scene_legend), run_time=1)
        # self.wait(1)
        # return super().construct()


class CreatePlotAnimated(Scene):
    def construct(self):
        self.camera.background_color = WHITE
        state = PlotState()
        tools = Plottools(state)
        state.reset()
        fl = pd.Timedelta(4, 'days')

        s1, a1, t0_1, hrs_1, p1 = tools.setup_subplot(
            dFADs, dFAD_index, [persistence, no_forecast],
            starttime=starttime, forecast_length=fl, location=DOWN)
        s2, a2, t0_2, hrs_2, p2 = tools.setup_subplot(
            dFADs, dFAD_index, climatology,
            starttime=starttime, forecast_length=fl, currents_dataset=clim)
        s3, a3, t0_3, hrs_3, p3 = tools.setup_subplot(
            dFADs, dFAD_index, fc_glorys,
            starttime=starttime, forecast_length=fl, currents_dataset=GLORYs)
        s4, a4, t0_4, hrs_4, p4 = tools.setup_subplot(
            dFADs, dFAD_index, [fc_glorys_bias, fc_glorys_bias_pers],
            starttime=starttime, forecast_length=fl,
            currents_dataset=GLORYs, bias_correction=True)

        row1 = VGroup(s1, s2).arrange(RIGHT, buff=1)
        row2 = VGroup(s3, s4).arrange(RIGHT, buff=1)
        group = VGroup(row1, row2).arrange(DOWN)

        scene_legend = Plottools.build_legend(state.legend_items) if state.legend_items else None
        if scene_legend:
            scene_legend.next_to(group, DOWN, buff=0.3)
            group.add(scene_legend)
        text_main = Tex('Forecasting Methods', color=BLACK, font_size=50)
        starttime_str = pd.Timestamp(state.starttime_str).date().strftime('%Y-%m-%d')
        text_sub = Tex(f'4 Day Forecasts for {state.dFAD_name} on {starttime_str}',
                       color=BLACK, font_size=30)
        text_group = VGroup(text_main, text_sub).arrange(DOWN, buff=0.3)
        text_group.next_to(group, UP, buff=0.5)
        group.add(text_group)
        group = Plottools.fit_to_screne(group)
        self.add(group)

        # Single tracker drives all four panels in lockstep
        t0_np = t0_1
        total_hours = max(hrs_1, hrs_2, hrs_3, hrs_4)
        tracker = ValueTracker(0)

        # Add always_redraw live paths AFTER fit_to_screne so planes are in final positions
        for anim_data, plane in [(a1, p1), (a2, p2), (a3, p3), (a4, p4)]:
            for item in anim_data:
                self.add(Plottools.make_live_path(
                    plane, item['traj'], item['color'], tracker, t0_np))

        leadtime_label = always_redraw(
            lambda: Tex(f'Leadtime: {tracker.get_value():.0f} hrs', color=BLACK, font_size=28)
                .to_corner(DR, buff=0.4)
        )
        self.add(leadtime_label)

        self.play(tracker.animate.set_value(total_hours), run_time=10, rate_func=linear)

        # Post-animation: fade in final dots + labels across all panels
        fade_ins = []
        for anim_data, plane in [(a1, p1), (a2, p2), (a3, p3), (a4, p4)]:
            for item in anim_data:
                traj  = item['traj']
                color = item['color']
                label = item['label']
                loc   = item['dot_location']
                points = Plottools.points_on_traj(plane, traj, color=color,
                                                  points_every=24, radius=0.08)
                if item['is_dFAD']:
                    labels = Plottools.label_dots(points, label_every=1, dt=24, location=loc)
                elif label == 'Persistence':
                    labels = Plottools.label_dots(points, label_every=1, dt=24, color=color,
                                                  buff=0.55, location=UL,
                                                  persistence_label=True, traj=traj)
                elif label == 'No Forecast':
                    labels = Plottools.label_dots(points, label_every=1, dt=24, color=color,
                                                  location=UP, no_forecast_label=True)
                else:
                    labels = VGroup()
                fade_ins.append(FadeIn(VGroup(points, labels)))

        if fade_ins:
            self.play(AnimationGroup(*fade_ins, lag_ratio=0.1), run_time=2)
        self.wait(2)

class GLORYS_Bias_animation(Scene):
    def construct(self):
            self.camera.background_color = WHITE
            state = PlotState()
            tools = Plottools(state)
            state.reset()
            fl = pd.Timedelta(4, 'days')
    
            s1, a1, t0_1, hrs_1, p1 = tools.setup_subplot(
                dFADs, dFAD_index, [fc_glorys_bias_pers],
                starttime=starttime, forecast_length=fl, currents_dataset=GLORYs)
            
    
            row1 = VGroup(s1,).arrange(RIGHT, buff=1)
        
            group = VGroup(row1).arrange(DOWN)
    
            scene_legend = Plottools.build_legend(state.legend_items) if state.legend_items else None
            if scene_legend:
                scene_legend.next_to(group, DOWN, buff=0.3)
                group.add(scene_legend)
            text_main = Tex('Forecasting Methods', color=BLACK, font_size=50)
            starttime_str = pd.Timestamp(state.starttime_str).date().strftime('%Y-%m-%d')
            text_sub = Tex(f'4 Day Forecasts for {state.dFAD_name} on {starttime_str}',
                           color=BLACK, font_size=30)
            text_group = VGroup(text_main, text_sub).arrange(DOWN, buff=0.3)
            text_group.next_to(group, UP, buff=0.5)
            group.add(text_group)
            group = Plottools.fit_to_screne(group)
            self.add(group)
    
            # Single tracker drives all four panels in lockstep
            t0_np = t0_1
            total_hours = hrs_1
            tracker = ValueTracker(0)
    
            # Add always_redraw live paths AFTER fit_to_screne so planes are in final positions
            for anim_data, plane in [(a1, p1)]:
                for item in anim_data:
                    self.add(Plottools.make_live_path(
                        plane, item['traj'], item['color'], tracker, t0_np))
    
            leadtime_label = always_redraw(
                lambda: Tex(f'Leadtime: {tracker.get_value():.0f} hrs', color=BLACK, font_size=28)
                    .to_corner(DR, buff=0.4)
            )
            self.add(leadtime_label)
    
            self.play(tracker.animate.set_value(total_hours), run_time=10, rate_func=linear)
    
            # Post-animation: fade in final dots + labels across all panels
            fade_ins = []
            for anim_data, plane in [(a1, p1), ]:
                for item in anim_data:
                    traj  = item['traj']
                    color = item['color']
                    label = item['label']
                    loc   = item['dot_location']
                    points = Plottools.points_on_traj(plane, traj, color=color,
                                                      points_every=24, radius=0.08)
                    if item['is_dFAD']:
                        labels = Plottools.label_dots(points, label_every=1, dt=24, location=loc)
                    elif label == 'Persistence':
                        labels = Plottools.label_dots(points, label_every=1, dt=24, color=color,
                                                      buff=0.55, location=UL,
                                                      persistence_label=True, traj=traj)
                    elif label == 'No Forecast':
                        labels = Plottools.label_dots(points, label_every=1, dt=24, color=color,
                                                      location=UP, no_forecast_label=True)
                    else:
                        labels = VGroup()
                    fade_ins.append(FadeIn(VGroup(points, labels)))
    
            if fade_ins:
                self.play(AnimationGroup(*fade_ins, lag_ratio=0.1), run_time=2)
            self.wait(2)
if __name__ == '__main__': 
    ##
    args = argparse.ArgumentParser()
    args.add_argument('--dFAD', help= 'dFAD index, row of dFAD in dFAD dataset', type= int,  default= None)
    args.add_argument('--starttime', help= 'forecast you want to plot, 0 would be first forecast for dFAD',type= int,  default= None)
    args.add_argument('-r', help = 'repeats promt to select a dFAD index after making each plot', default = False, action='store_true')
    args.add_argument('--animate', help='render animated version (Level 2)', default=False, action='store_true')

    args = args.parse_args()

    config.pixel_height = 1920*4
    config.pixel_width = 1920*4
    ## ___________________________________________
    ## loading all Data
    dFADs = gpd.read_parquet(settings.dFAD_DATA)

    no_forecast = pd.read_csv(settings.FORECAST_DIR/'No_forecast.csv')
    persistence = pd.read_csv(settings.FORECAST_DIR/'persistence.csv')
    climatology = pd.read_csv(settings.FORECAST_DIR/'climatology_2026.csv')
    fc_glorys = pd.read_csv(settings.FORECAST_DIR/'cmems_2026.csv')
    fc_glorys_bias = pd.read_csv(settings.FORECAST_DIR/'cmems_bias_meanremoved_2026.csv')
    fc_glorys_bias_pers = pd.read_csv(settings.FORECAST_DIR/'cmems_bias_pers_meanremoved_2026.csv')

    no_forecast = Prime_forecast_dataframe(no_forecast)
    persistence = Prime_forecast_dataframe(persistence)
    climatology = Prime_forecast_dataframe(climatology)
    fc_glorys = Prime_forecast_dataframe(fc_glorys )
    fc_glorys_bias = Prime_forecast_dataframe(fc_glorys_bias)
    fc_glorys_bias_pers = Prime_forecast_dataframe(fc_glorys_bias_pers)

    clim = xr.open_dataset(settings.CLIMATOLOGY_DAILY)
    GLORYs  = xr.open_dataset(settings.GLORYS_FILE)

## main plotting loop so don't have to reload the datesets
##____________________________________________
### selecting dFAD trajectory 
    max_index = len(dFADs) -1
    continue_plotting = True 
    while continue_plotting:
        
        dFAD_index , starttime = Querry_IDs_startdates(dFADs, fc_glorys_bias_pers, args.dFAD, args.starttime ) #1006 #265 #264 # arbatrary to index in dFADs


        with tempconfig({
            "quality": "high_quality",
            "preview": False,
        }):
            
            SceneClass = GLORYS_Bias_animation if args.animate else CreatePlot
            Scene = SceneClass()
            Scene.render()
            if not args.r: 
                break
            print('q to quit')
            print(f'Previous dFAD was {dFAD_index} at starttime {starttime}')
            args.dFAD = None 
            args.starttime = None 
            args.dFAD =  input(f'Select which dFAD index\n choose 0-{max_index}\n')
            if args.dFAD == 'q':
                continue_plotting = False
                continue 
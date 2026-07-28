from manim import * 
import numpy as np
import geopandas as gpd
import pandas as pd 
from functions.Autocorrelation import Trajectory, dFAD_trajectry
from functions.output_functions import Prime_forecast_dataframe , traj_from_dFAD_startdate, Querry_IDs_startdates
import xarray as xr

from Plot_state import PlotState

class Plottools: 
    def __init__(self, state:PlotState): 
        self.state = state
    @staticmethod
    def fit_to_screne(group:VGroup, margins = 0.1):
            max_width = config.frame_width - margins
            max_height = config.frame_height - margins
        
            scale_x = max_width / group.width
            scale_y = max_height / group.height
            scale_factor = min(scale_x, scale_y)
            
            group.scale(scale_factor)
            group.move_to(ORIGIN)
            return group

    @staticmethod
    def build_legend(entries, n_cols=3):
        rows = VGroup()
        row = VGroup()
        column = 0
        for entry in entries:
            row.add(entry)
            column += 1
            if column == n_cols:
                rows.add(row.arrange(RIGHT))
                column = 0
                row = VGroup()
        if column != n_cols: 
            rows.add(row.arrange(RIGHT))
        legend = rows.arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        bg = SurroundingRectangle(legend, color=BLACK, buff=0.12, stroke_width=1,
                                    fill_color=WHITE, fill_opacity=0.85)
        return VGroup(bg, legend)

    @staticmethod
    def create_axis(x_range = [-163.75 , -160.66, 0.5], ## need to set these to start at the same places as x_label and Y_labels(don't allign)
                    y_range = [4.5,7.75, 0.5] )-> NumberPlane:
        x_span = x_range[1] - x_range[0]
        y_span = y_range[1] - y_range[0]
        frame_scale = 0.5
        scale = min(frame_scale * config.frame_width / x_span, frame_scale * config.frame_height / y_span)
        numberplane = NumberPlane(  x_range = x_range,
                                    y_range = y_range,
                                    # x_length = x_range[1] - x_range[0],
                                    # y_length = y_range[1] - y_range[0],
                                    x_length= x_span*scale,
                                    y_length= y_span*scale,
                                    background_line_style= {'stroke_opacity':0, 
                                                            'stroke_color':BLACK},
                                    axis_config = {'color' :BLACK, 
                                                    "label_direction": DOWN,
                                                    "line_to_number_buff": MED_SMALL_BUFF},
                                    y_axis_config = {"label_direction": RIGHT}
                                            
                                    )
        #numberplane.y_axis_config = {"label_direction": RIGHT}
        # numberplane.add_coordinates()
        #self.add(numberplane)
        nice_steps = [5, 2, 1, 0.5, 0.25, 0.2, 0.15, 0.1]
        gap = 1  # fallback
        for step in nice_steps:
            n_ticks = x_span / step
            if 5 <= n_ticks <= 10:       # sweet spot for readability
                gap = step
                break
        x_start = np.ceil(x_range[0] / gap) * gap
        y_start = np.ceil(y_range[0] / gap) * gap
        y_labels = np.arange(y_start, y_range[1], gap)[1:]
        x_labels = np.arange(x_start, x_range[1], gap)[:-1]
        numberplane.add_coordinates(x_labels,y_labels, color= BLACK,  num_decimal_places=2, font_size=20)

        x_axis, y_axis = numberplane.get_axes()
        # --- Tick mark helper -----------------------------------------------------
        def make_ticks(label_vals, axis, tick_direction, tick_length=0.1):
            """
            Parameters
            ----------
            label_vals   : array of data-coordinate values where ticks go
            axis         : the Manim Axis object (x or y)
            tick_direction: unit vector perpendicular to the axis e.g. UP/DOWN/LEFT/RIGHT
            tick_length  : half-length of the tick in scene units (total = 2x this)
            """
            ticks = VGroup()
            for val in label_vals:
                point = axis.number_to_point(val)    # scene position on the axis line
                tick = Line(
                    start = point - tick_direction * tick_length,
                    end   = point + tick_direction * tick_length,
                    color = BLACK,
                    stroke_width = 2,
                )
                ticks.add(tick)
            return ticks
        x_ticks      = make_ticks(x_labels, x_axis, tick_direction=UP,   tick_length=0.1)
        y_ticks      = make_ticks(y_labels, y_axis, tick_direction=LEFT, tick_length=0.1)
        x_label_mob = Text('Longitude', color=BLACK, font_size=20)
        x_label_mob.next_to(numberplane, DOWN, buff=0.2)
        y_label_mob = Text('Latitude', color=BLACK, font_size=20).rotate(PI / 2)
        y_label_mob.next_to(numberplane, RIGHT, buff=0.3)
        numberplane.add(x_ticks, y_ticks, x_label_mob, y_label_mob)
        return numberplane
    
    @staticmethod
    def plot_trajectory( plane: NumberPlane, traj:Trajectory, path_color = BLACK, path_width = 6, dashed = False):
                path = VMobject()
                points = [plane.c2p(xi , yi) for xi, yi in zip(traj.lon, traj.lat)] #c2p is coords to point
                path.set_points_as_corners(points)
                path.set_stroke(color = path_color, width= path_width)
                if dashed:
                    path = DashedVMobject(path)
                return path

    @staticmethod
    def points_on_traj(plane:NumberPlane, traj:Trajectory, color = BLACK, points_every = 1, radius = 0.3 ):
            dots=  VGroup(*[
                                Dot(
                                    plane.c2p(x, y),
                                    color=color,
                                    radius=radius,
                                    )
                                for x, y in zip(traj.lon[::points_every], traj.lat[::points_every])
                            ])
            return dots
    
    @staticmethod
    def label_dots(dots:VGroup, label_every:int =2, t0:int = 0, positive = True, dt = 1,
                    location = UP, buff = 0.2, fontsize = 25, color = BLACK, no_forecast_label = False, 
                    persistence_label  =False, traj:Trajectory|None = None): 
        labeled_pairs = VGroup()
        no_fore_label = VGroup()
        for i, dot in enumerate(dots):
            if (i % label_every) == 0:
                if persistence_label:
                    u = np.abs(traj.U[i])
                    label = Tex(f"$u_{{{i*dt +t0}}}$ = {u:.1f} m/s", color = color, font_size = fontsize)
                else:
                    label = Tex(f"$t_{{{i*dt +t0}}}$", color=color, font_size=fontsize)
                if no_forecast_label: 
                    if not no_fore_label.submobjects:
                        label.next_to(dot, location, buff= buff  )
                    else:
                        label.next_to(no_fore_label[-1], LEFT, buff= buff)
                    no_fore_label.add(label)
                    # box = label
                else:
                    label.next_to(dot, location, buff =buff) #buff =0.2
                box = SurroundingRectangle(label, color=BLACK, buff=0.05, stroke_width=0.5,
                                    fill_color=WHITE, fill_opacity=1)
                top = box.get_edge_center(-1*location) #label.get_top()
                conection = Line(dot,top, color = color).set_stroke(opacity=0.5, width= 1)

                pair = VGroup(box, dot, label, conection)
            else:
                pair = VGroup(dot)
            labeled_pairs.add(pair)
        return labeled_pairs
     
    @staticmethod
    def plot_currents(X, Y, u,v, 
                        numberplane: NumberPlane, scale: float = 0.8,
                        color=BLUE,tip_length: float = 0.2,stroke_width: float = 3,num_arrows_row = 10, 
                        label= None):
        """
        Plot a 2D vector field using a NumberPlane for coordinate mapping.
        Equivalent to matplotlib.quiver but anchored to a given NumberPlane."""
        ## select depth if present 
        if 'depth' in u.dims:
            u = u.sel(depth = 15, method = 'nearest')
            v = v.sel(depth = 15, method = 'nearest')

        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)

        assert X.shape == Y.shape == u.shape == v.shape, (
            f"Shape mismatch!\n"
            f"  Xclim: {X.shape}\n"
            f"  Yclim: {Y.shape}\n"
            f"  u:     {u.shape}\n"
            f"  v:     {v.shape}\n"
            f"  u.dims: {u.uo.dims}")
        # Arrow length scaling
        rows, cols = X.shape
        magnitudes = np.sqrt(u ** 2 + v ** 2)
        max_mag    = 1 # magnitudes.max()

        # One grid-cell size expressed in DATA units
        cell_dx = (X.max() - X.min()) / max(cols - 1, 1)
        cell_dy = (Y.max() - Y.min()) / max(rows - 1, 1)
        num_arrows = (numberplane.x_range[1] - numberplane.x_range[0])/cell_dx
        skip = int(num_arrows//num_arrows_row)
        skip = max(skip, 1)
        cell_size_data = min(cell_dx, cell_dy)*skip 

        np_xrange = numberplane.x_range[1] - numberplane.x_range[0]
        arrow_scale = (scale * np_xrange / num_arrows_row) if max_mag > 0 else 1.0
        # Build arrows using NumberPlane.coords_to_point()
        arrows = VGroup()

        for i in range(0,rows,skip):
            for j in range(0,cols-1, skip):
                x0 = X[i, j]
                y0 = Y[i, j]
                du = u[i, j] * arrow_scale
                dv = v[i, j] * arrow_scale
                # Skip zero vectors
                if np.isclose(du, 0.0) and np.isclose(dv, 0.0):
                    continue

                # Tail and tip in DATA coordinates → scene coordinates
                start = numberplane.coords_to_point(x0,       y0      )
                end   = numberplane.coords_to_point(x0 + du,  y0 + dv )
                arrow = Arrow( start=start, end=end, buff=0, 
                                color=color, tip_length=tip_length, 
                                stroke_width=stroke_width, max_tip_length_to_length_ratio=0.5).set_opacity(0.5)
                arrows.add(arrow)
            # ── Scale arrow + optional label in top-left corner ───────────────
        def _make_scale_box(label: str | None) -> VGroup:
            """
            Builds a white box with:
                - optional text label on top
                - a 0.5 m/s reference arrow below it
            anchored to the top-left corner of the numberplane.
            """
            # --- 0.5 m/s reference arrow in DATA units --------------------
            ref_mag_data = 0.5                              # m/s
            ref_du       = ref_mag_data * arrow_scale       # scaled to scene
            ref_dv       = 0.0

            # Place at origin of data space; we'll move the whole box later
            ref_start = numberplane.coords_to_point(0,          0         )
            ref_end   = numberplane.coords_to_point(0 + ref_du, 0 + ref_dv)

            ref_arrow = Arrow(
                start=ref_start,
                end=ref_end,
                buff=0,
                color=color,
                tip_length=tip_length,
                stroke_width=stroke_width,
                max_tip_length_to_length_ratio=0.5,
            )
            ref_text = Tex("0.5 m/s", color=BLACK, font_size=20)
            ref_text.next_to(ref_arrow, DOWN, buff=0.06)

            # Stack: label (optional) → arrow → "0.5 m/s" text
            content_items = []

            if label is not None:
                title = Tex(label, color=BLACK, font_size=22)
                content_items.append(title)

            arrow_row = VGroup(ref_arrow, ref_text).arrange(DOWN, buff=0.06)
            content_items.append(arrow_row)

            content = VGroup(*content_items).arrange(DOWN, aligned_edge=LEFT, buff=0.1)

            # White box with black outline
            bg = SurroundingRectangle(
                content,
                color=BLACK,
                buff=0.15,
                stroke_width=1.5,
                fill_color=WHITE,
                fill_opacity=0.9,
            )
            box = VGroup(bg, content)

            # --- Anchor to top-left corner of the numberplane -------------
            tl_corner = numberplane.get_corner(UL)
            box.next_to(tl_corner, direction=DR, buff=0.05)   # just inside the corner

            return box

        scale_box = _make_scale_box(label)
        arrows.add(scale_box)       # bundle with arrows so it moves/animates together

        return arrows
    
    @staticmethod
    def max_range_trajectories(trajectories:list[Trajectory], buff = 0.25): 
        lons, lats, = [], []
        for t in trajectories: 
            lons.extend(t.lon.tolist())
            lats.extend(t.lat.tolist())
        x_range = [min(lons)-buff, max(lons)+buff, 1]
        y_range = [min(lats)-buff, max(lats)+buff, 1]
        def _min_range_check(range, minrange = 1 ):
            if range[1] - range[0] < 1: 
                _current_range = range[1] - range[0]
                range[0] -= (1- _current_range)/2 + 0.1
                range[1] += (1- _current_range)/2 + 0.1
            return range
        x_range = _min_range_check(x_range)
        y_range = _min_range_check(y_range)
        return x_range, y_range 

    @staticmethod
    def make_live_path(plane: NumberPlane, traj: Trajectory, color,
                       tracker: ValueTracker, t0_np: np.datetime64,
                       path_width: float = 6, dashed: bool = False):
        """Returns an always_redraw VMobject that grows with the tracker (hours elapsed)."""
        def _draw():
            current_t = t0_np + np.timedelta64(int(tracker.get_value()), 'h')
            mask = traj.t <= current_t
            n = int(mask.sum())
            if n < 2:
                return VMobject()
            pts = [plane.c2p(float(traj.lon[i]), float(traj.lat[i])) for i in range(n)]
            path = VMobject()
            path.set_points_as_corners(pts)
            path.set_stroke(color=color, width=path_width)
            return DashedVMobject(path) if dashed else path
        return always_redraw(_draw)

    @staticmethod
    def make_live_dots(plane: NumberPlane, traj: Trajectory, color,
                       tracker: ValueTracker, t0_np: np.datetime64,
                       points_every: int = 24, radius: float = 0.08):
        """Returns an always_redraw VGroup of dots that appear at whole-hour multiples."""
        def _draw():
            current_t = t0_np + np.timedelta64(int(tracker.get_value()), 'h')
            mask = traj.t <= current_t
            indices = [i for i in range(len(traj.t)) if mask[i] and (i % points_every) == 0]
            if not indices:
                return VGroup()
            return VGroup(*[
                Dot(plane.c2p(float(traj.lon[i]), float(traj.lat[i])), color=color, radius=radius)
                for i in indices
            ])
        return always_redraw(_draw)

    def plot_everything_subplot(self, dFAD_dataset:gpd.GeoDataFrame, 
                                dFAD_index: str | int, 
                                forecast_dataset: list[pd.DataFrame] | pd.DataFrame | None = None, 
                                starttime: pd.Timestamp | int|None  = None,
                                forecast_length : pd.Timedelta|None = None, 
                                currents_dataset: xr.Dataset |None  = None, bias_correction = False,
                                location = UP):
        Group = VGroup()
        # loading trajectories to be plotted 
        traj_dFAD= []
        traj_past_dFAD = []
        trajs_forecasts = []
        # loading dFAD Trajectory
        if type(dFAD_index) is str:
            dFAD = dFAD_dataset.query(f'BuoyName == {dFAD_index}')
            assert len(dFAD) == 1, (
                f"No dFAD found with BuoyName {dFAD_index} \n"
                f"Number found {len(dFAD)}"
            )
            dFAD_index = dFAD.index
        dFAD = dFAD_trajectry(dFAD_dataset, index = dFAD_index)
        PlotState.dFAD_name = dFAD.BuoyName
        ## loading forecast_trajectories 
        # first gettings starttime 
        forecast_enddates = []

        if forecast_dataset is None:
            forecast_dataset = []
        elif isinstance(forecast_dataset, pd.DataFrame):
            forecast_dataset = [forecast_dataset]

        for ds in forecast_dataset:
            traj = traj_from_dFAD_startdate(ds, dFAD.BuoyName, starttime= starttime)
            if traj is None:
                print(f'Warning: no forecast found for {dFAD.BuoyName} at starttime={starttime}, skipping.')
                continue
            traj = traj.normalize_t(dt =1 )
            starttime = traj.t[0]
            endtime = starttime + forecast_length
            if (forecast_length is not None) & (endtime < traj.t[-1]  ):
                traj, _past_enddate = traj.split_trajectory_at_time_interp(endtime, dt = 1)
            forecast_enddates.append(traj.t[-1])
            trajs_forecasts.append(traj)
        self.state.starttime_str = starttime
        # split dFAD traj into past and future 
        if starttime is not None:
            t_np = np.datetime64(pd.Timestamp(starttime))
            if t_np > dFAD.t[0] and t_np < dFAD.t[-1]:
                dFAD_prev, dFAD = dFAD.split_trajectory_at_time_interp(t=starttime, dt=1)
                cutoff = pd.Timestamp(starttime) - pd.Timedelta(3, 'days')
                cutoff_np = np.datetime64(cutoff)
                if cutoff_np > dFAD_prev.t[0] and cutoff_np < dFAD_prev.t[-1]:
                    _, dFAD_prev = dFAD_prev.split_trajectory_at_time_interp(t=cutoff, dt=1)
                traj_past_dFAD.append(dFAD_prev)
            if t_np >= dFAD.t[0] and t_np < dFAD.t[-1]:
                if len(forecast_enddates) > 0 and max(forecast_enddates) < dFAD.t[-1]:
                    dFAD, _longerthan_forecast = dFAD.split_trajectory_at_time_interp(t=max(forecast_enddates), dt=1)
                traj_dFAD.append(dFAD)
            else:
                traj_dFAD.append(dFAD)
        else:
            traj_dFAD.append(dFAD)
        ## now make axis 
        trajectories = traj_dFAD + traj_past_dFAD + trajs_forecasts
        x_range, y_range = self.max_range_trajectories(trajectories)

        numberplane = self.create_axis(x_range, y_range)

        ## plotting currents if any
        if currents_dataset is not None: 
            currents_dataset = currents_dataset.sel(latitude = slice(numberplane.y_range[0], numberplane.y_range[1]),
                                    longitude = slice(numberplane.x_range[0], numberplane.x_range[1]))
            Xcurrents, Ycurrents= np.meshgrid(currents_dataset.longitude.values , currents_dataset.latitude.values)
            if starttime is None:
                currents = currents_dataset.sel(time = dFAD.t[0], method = 'nearest')
            else:
                currents = currents_dataset.sel(time = starttime, method = 'nearest')
            if bias_correction:
                cur = currents.uo + currents.vo*1j
                bias = 0.7821 + 1j*0.0896
                cur = cur*bias
                currents['uo'] = cur.real
                currents['vo'] = cur.imag
            currents = self.plot_currents(Xcurrents, Ycurrents, currents.uo, 
                                        currents.vo, numberplane, color = BLACK, 
                                        label = self.state.currents_names[self.state.currents_name_idx])
            self.state.Next_currents_name()
            Group.add(currents)

        for t in traj_past_dFAD:
            path = self.plot_trajectory(numberplane, t, path_color = BLACK, dashed = True)
            Group.add(path)
        for t in traj_dFAD:
            path = self.plot_trajectory(numberplane, t, path_color= BLACK)
            points = self.points_on_traj(numberplane, t, color = BLACK, points_every= 24, radius = 0.08)
            labels = self.label_dots(points, label_every = 1, dt = 24, location= location)
            path_points_labels = VGroup(path, points, labels)
            Group.add(path_points_labels)
        # alternate = True
        title_names = []
        title_colors= []
        for t in trajs_forecasts:
            fc_color = self.state.colors[self.state.current_color]
            fc_label = self.state.forecast_names[self.state.current_color]
            title_names.append(fc_label)
            title_colors.append(fc_color)
            path = self.plot_trajectory(numberplane, t, path_color=fc_color)
            points = self.points_on_traj(numberplane, t, color=fc_color, points_every=24, radius=0.08)
            # add_legend_entry(fc_color, fc_label)
            self.state.Next_color()
            # no_forecast_label = True if fc_label == 'No Forecast' else False
            # location = DOWN if alternate else UP
            # labels = label_dots(points, label_every=1, dt =24, color = fc_color,location= location, no_forecast_label=no_forecast_label)
            if fc_label == 'Persistence':
                labels = self.label_dots(points, label_every=1, dt = 24, color = fc_color,buff= 0.55, location=UL, persistence_label=True, traj= t)
                path_points_labels= VGroup(path,points, labels)
            elif fc_label == 'No Forecast':
                labels = self.label_dots(points, label_every=1, dt =24, color = fc_color,location= UP, no_forecast_label=True)
                path_points_labels = VGroup(path, points, labels)
            else: 
                path_points_labels = VGroup(path, points)
            Group.add(path_points_labels)
            # alternate = not alternate

        if traj_past_dFAD:
            self.state.add_legend_entry(BLACK, 'Past track', dashed=True)
        if traj_dFAD:
            self.state.add_legend_entry(BLACK, 'dFAD')
        
        # make title and place it above numberplane 
        title = VGroup()
        for name, color in zip(title_names, title_colors):
            name = Tex(name, color = color, font_size = 30)
            title.add(name)
        title.arrange(DOWN, aligned_edge=LEFT)
        title.next_to(numberplane,UP, aligned_edge= LEFT, buff = 0.1 )

        return VGroup(numberplane, Group, title) 

    def setup_subplot(self, dFAD_dataset: gpd.GeoDataFrame,
                      dFAD_index: str | int,
                      forecast_dataset: list[pd.DataFrame] | pd.DataFrame | None = None,
                      starttime: pd.Timestamp | int | None = None,
                      forecast_length: pd.Timedelta | None = None,
                      currents_dataset: xr.Dataset | None = None,
                      bias_correction: bool = False,
                      location=UP):
        """Like plot_everything_subplot but returns static elements + anim_data for animated mode.

        Returns
        -------
        static_group  : VGroup  — numberplane, currents, past track, title (add to scene immediately)
        anim_data     : list[dict] — {'traj','color','is_dFAD','label','dot_location'} per animated traj
        t0_np         : np.datetime64 — starttime used for tracker offset
        total_hours   : float — tracker end value (hours from t0 to forecast end)
        numberplane   : NumberPlane — same object inside static_group; pass to make_live_path
        """
        static_group = VGroup()
        traj_dFAD = []
        traj_past_dFAD = []
        trajs_forecasts = []

        if type(dFAD_index) is str:
            dFAD = dFAD_dataset.query(f'BuoyName == {dFAD_index}')
            assert len(dFAD) == 1, (
                f"No dFAD found with BuoyName {dFAD_index}\nNumber found {len(dFAD)}"
            )
            dFAD_index = dFAD.index
        dFAD = dFAD_trajectry(dFAD_dataset, index=dFAD_index)
        self.state.dFAD_name = dFAD.BuoyName

        forecast_enddates = []
        if forecast_dataset is None:
            forecast_dataset = []
        elif isinstance(forecast_dataset, pd.DataFrame):
            forecast_dataset = [forecast_dataset]

        for ds in forecast_dataset:
            traj = traj_from_dFAD_startdate(ds, dFAD.BuoyName, starttime=starttime)
            if traj is None:
                print(f'Warning: no forecast found for {dFAD.BuoyName} at starttime={starttime}, skipping.')
                continue
            traj = traj.normalize_t(dt=1)
            starttime = traj.t[0]
            endtime = starttime + forecast_length
            if (forecast_length is not None) and (endtime < traj.t[-1]):
                traj, _ = traj.split_trajectory_at_time_interp(endtime, dt=1)
            forecast_enddates.append(traj.t[-1])
            trajs_forecasts.append(traj)

        self.state.starttime_str = starttime

        if starttime is not None:
            t_np = np.datetime64(pd.Timestamp(starttime))
            if t_np > dFAD.t[0] and t_np < dFAD.t[-1]:
                dFAD_prev, dFAD = dFAD.split_trajectory_at_time_interp(t=starttime, dt=1)
                cutoff = pd.Timestamp(starttime) - pd.Timedelta(3, 'days')
                cutoff_np = np.datetime64(cutoff)
                if cutoff_np > dFAD_prev.t[0] and cutoff_np < dFAD_prev.t[-1]:
                    _, dFAD_prev = dFAD_prev.split_trajectory_at_time_interp(t=cutoff, dt=1)
                traj_past_dFAD.append(dFAD_prev)
            if t_np >= dFAD.t[0] and t_np < dFAD.t[-1]:
                if len(forecast_enddates) > 0 and max(forecast_enddates) < dFAD.t[-1]:
                    dFAD, _ = dFAD.split_trajectory_at_time_interp(t=max(forecast_enddates), dt=1)
                traj_dFAD.append(dFAD)
            else:
                traj_dFAD.append(dFAD)
        else:
            traj_dFAD.append(dFAD)

        trajectories = traj_dFAD + traj_past_dFAD + trajs_forecasts
        x_range, y_range = self.max_range_trajectories(trajectories)
        numberplane = self.create_axis(x_range, y_range)
        static_group.add(numberplane)

        if currents_dataset is not None:
            currents_dataset = currents_dataset.sel(
                latitude=slice(numberplane.y_range[0], numberplane.y_range[1]),
                longitude=slice(numberplane.x_range[0], numberplane.x_range[1])
            )
            Xcurrents, Ycurrents = np.meshgrid(
                currents_dataset.longitude.values, currents_dataset.latitude.values
            )
            sel_time = dFAD.t[0] if starttime is None else starttime
            curr_slice = currents_dataset.sel(time=sel_time, method='nearest')
            if bias_correction:
                cur = curr_slice.uo + curr_slice.vo * 1j
                bias = 0.7821 + 1j * 0.0896
                cur = cur * bias
                curr_slice['uo'] = cur.real
                curr_slice['vo'] = cur.imag
            currents_mob = self.plot_currents(
                Xcurrents, Ycurrents, curr_slice.uo, curr_slice.vo, numberplane,
                color=BLACK, label=self.state.currents_names[self.state.currents_name_idx]
            )
            self.state.Next_currents_name()
            static_group.add(currents_mob)

        # Past track is always fully visible from frame 0
        for t in traj_past_dFAD:
            static_group.add(self.plot_trajectory(numberplane, t, path_color=BLACK, dashed=True))

        if traj_past_dFAD:
            self.state.add_legend_entry(BLACK, 'Past track', dashed=True)
        if traj_dFAD:
            self.state.add_legend_entry(BLACK, 'dFAD')

        anim_data = []
        title_names = []
        title_colors = []

        for t in traj_dFAD:
            anim_data.append({'traj': t, 'color': BLACK, 'is_dFAD': True,
                               'label': 'dFAD', 'dot_location': location})

        for t in trajs_forecasts:
            fc_color = self.state.colors[self.state.current_color]
            fc_label = self.state.forecast_names[self.state.current_color]
            title_names.append(fc_label)
            title_colors.append(fc_color)
            anim_data.append({'traj': t, 'color': fc_color, 'is_dFAD': False,
                               'label': fc_label, 'dot_location': UP})
            self.state.Next_color()

        title = VGroup()
        for name, color in zip(title_names, title_colors):
            title.add(Tex(name, color=color, font_size=30))
        title.arrange(DOWN, aligned_edge=LEFT)
        title.next_to(numberplane, UP, aligned_edge=LEFT, buff=0.1)
        static_group.add(title)

        t0_np = np.datetime64(pd.Timestamp(starttime)) if starttime is not None else dFAD.t[0]
        total_hours = 0.0
        if forecast_enddates:
            total_hours = float((max(forecast_enddates) - t0_np) / np.timedelta64(1, 'h'))

        return static_group, anim_data, t0_np, total_hours, numberplane

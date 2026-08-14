import numpy as np 
import pandas as pd
import geopandas as gpd
import scipy.signal as signal

class Trajectory:
    def __init__(self, u, v, t, lat, lon, BuoyName = None):
        self.u = np.asarray(u, dtype=float)
        self.v = np.asarray(v, dtype=float)
        self.t = np.asarray(t, dtype='datetime64[ns]')
        self.lat = np.asarray(lat, float)
        self.lon = np.asarray(lon, float)
        self.BuoyName = BuoyName

    @property
    def U(self):
        return self.u + 1j*self.v
    @property
    def Umean(self):
        return np.mean(self.U)
    @property
    def sigma2(self):
        return (np.mean((self.U.real - self.Umean.real)**2)
            + np.mean((self.U.imag - self.Umean.imag)**2))
    @property 
    def deltat(self):
        return np.diff(self.t)/np.timedelta64(1, 'h')
    @property
    def traj_length(self):
        return len(self.u)
    @property
    def dt(self):
        return self.t[1]-self.t[0]
    
    @property 
    def U_prime(self): 
        return self.U - self.Umean
    @property
    def MKE(self):
        return 1/2 * (self.Umean.real**2 + self.Umean.imag**2)
    @property 
    def EKE(self): 
        return 1/2 * np.mean(self.U_prime.real**2 + self.U_prime.imag**2)
    def normalize_t(self, dt:int,
                     extra_times : list[np.datetime64] | None = None):
        """interpolates trajectory onto even dt. 
        dt: [hours]"""
        dt64 = np.timedelta64(dt, 'h')
        t_new = np.arange(self.t[0], self.t[-1] + dt64, dt64)
        if extra_times is not None: 
            extras = np.array(extra_times, dtype =self.t.dtype)
            extras = extras[(extras > self.t[0]) & (extras < self.t[-1])]
            t_new = np.unique(np.concatenate([t_new, extras]))
        t_abs = self.t.astype(float)
        ti_abs = t_new.astype(float)
        u_new = np.interp(ti_abs, t_abs, self.u)
        v_new = np.interp(ti_abs, t_abs, self.v)
        lat_new = np.interp(ti_abs, t_abs, self.lat)
        lon_new = np.interp(ti_abs, t_abs, self.lon)
        out = Trajectory(u = u_new,v =  v_new, t = t_new, 
                         lat = lat_new , lon = lon_new, BuoyName= self.BuoyName)
        return out

    def splice_dt_toolarge(self, maxdt=26):
        """
        Split trajectory where timestep exceeds maxdt hours.
        """
        split_idx = np.where(self.deltat > maxdt)[0] + 1
        t_split = np.split(self.t, split_idx)
        u_split = np.split(self.u, split_idx)
        v_split = np.split(self.v, split_idx)
        lat_split = np.split(self.lat, split_idx)
        lon_split = np.split(self.lon, split_idx)

        return [Trajectory(u = u,v =  v, t = t, lat = lat, lon = lon)
            for u, v, t, lat, lon in zip(u_split, v_split, t_split, lat_split, lon_split)
            if len(t) > 1]
    
    def splice_even_trajectories(self, trajectory_length: int):
        """Split trajectory into equal-length chunks."""

        traj_length = np.timedelta64(trajectory_length, 'D')
        # skip trajectories that are too short
        dt_total = self.t[-1] - self.t[0]
        if dt_total < traj_length:
            return []

        # ensure normalize_t() was called
        if not hasattr(self, 'dt'):
            raise ValueError('trajectory must first be interpolated onto constant dt using normalize_t()')

        # trajectory_length must be multiple of dt
        multiple = traj_length / self.dt

        if not multiple.is_integer():
            raise ValueError('trajectory_length must be multiple of dt')

        step_idx = int(multiple)
        # number of complete chunks
        n_complete = len(self.t) // step_idx

        # truncate incomplete remainder
        cutoff = n_complete * step_idx
        t = self.t[:cutoff]
        u = self.u[:cutoff]
        v = self.v[:cutoff]
        lat = self.lat[:cutoff]
        lon = self.lon[:cutoff]
        split_idx = list(range(step_idx, cutoff, step_idx))
        t_split = np.split(t, split_idx)
        u_split = np.split(u, split_idx)
        v_split = np.split(v, split_idx)
        lat_split = np.split(lat, split_idx)
        lon_split = np.split(lon, split_idx)

        return [
            Trajectory(u_i, v_i, t_i, lat_i, lon_i)
            for u_i, v_i, t_i, lat_i, lon_i in zip(
                u_split,
                v_split,
                t_split,
                lat_split,
                lon_split)]
    
    def split_trajectory_at_time_interp(self, t: pd.Timestamp, dt: int) -> tuple["Trajectory", "Trajectory"]:
        """
        Split trajectory into two parts at a given timestamp t.
        The split time will appear in both segments.
        """
        t_np = np.datetime64(t)
        # Validate t is strictly within bounds
        if t_np <= self.t[0] or t_np >= self.t[-1]:
            print(f'split time is outside or equal to t range of trajectory')
            return []

        traj_norm = self.normalize_t(dt, extra_times=[t_np])

        split_idx = np.searchsorted(traj_norm.t, t_np, side='left') 

        segments = []
        for start, end in [(0, split_idx + 1), (split_idx, len(traj_norm.t))]:
            segments.append(
                Trajectory(
                    u        = traj_norm.u[start:end], v = traj_norm.v[start:end],
                    t        = traj_norm.t[start:end],
                    lat      = traj_norm.lat[start:end], lon = traj_norm.lon[start:end],
                    BuoyName = self.BuoyName,)) 

        return segments[0], segments[1]

class Trajectories:
    def __init__(self, trajs: list[Trajectory] |None = None):
        if trajs is not None:
            self.trajs = list(trajs)
        else:
            self.trajs = list()

    def __len__(self):
        return len(self.trajs)

    def __getitem__(self, idx):
        return self.trajs[idx]

    def __iter__(self):
        return iter(self.trajs)

    def append(self, traj: Trajectory):
        self.trajs.append(traj)

    @property
    def Umeans(self):
        return [traj.Umean for traj in self.trajs]

def get_trajectories(dFADs: gpd.GeoDataFrame, segment_length: int, 
                     maxdt=48, dt = 4,  u = 'x_speed', v = 'y_speed')->Trajectories:
    trajs = Trajectories()
    for dFAD in range(len(dFADs)):
            traj = dFAD_trajectry(dFADs, dFAD, u= u , v = v)
            buoy_name = dFADs.at[dFAD, 'BuoyName']
            segments = traj.splice_dt_toolarge(maxdt=maxdt)
            buoy_chunk_idx = 0
    
            for seg in segments:
                if len(seg.t) <= 1:
                    continue
                seg_norm = seg.normalize_t(dt=dt)
                chunks = seg_norm.splice_even_trajectories(segment_length)
                for chunk in chunks:
                   trajs.append(chunk)
    return trajs

def merge_trajs(trajectories: list[Trajectory])-> Trajectory:
    """Merges Trajectories into one trajectory"""
    us , vs, ts, lats, lons, BuoyNames = [], [], [], [], [], [] 
    for t in trajectories:
        us.extend(t.u)
        vs.extend(t.v)
        ts.extend(t.t)
        lats.extend(t.lat)
        lons.extend(t.lon)
        BuoyNames.append(t.BuoyName)
    BuoyName = BuoyNames[0] if len(set(BuoyNames)) == 1 else None
    return Trajectory(us, vs , ts, lats, lons, BuoyName=BuoyName)

def dFAD_trajectry(dFADs: gpd.GeoDataFrame, index:int, u = 'x_speed', v = 'y_speed', geometry = 'geometry')->Trajectory:
    line = dFADs.at[index, geometry]
    lons = [coord[0] for coord in line.coords]
    lats = [coord[1] for coord in line.coords]
    return Trajectory(u = dFADs.at[index, u],v =  dFADs.at[index, v],t =  dFADs.at[index, 'TimeStamp'], 
                      lat = lats, lon = lons, BuoyName= dFADs.at[index,'BuoyName'])

def trajectry_dataframe_row(dFADs: gpd.GeoDataFrame, trajectory: Trajectory, index :int, u = 'x_speed', v = 'y_speed', geometry = 'geometry')->gpd.GeoDataFrame: 
    """Turns trajectory into a row in the dataframe"""
    import shapely as sp
    dFADs.at[index, 'TimeStamp' ] = trajectory.t
    line = sp.LineString(zip(trajectory.lon, trajectory.lat))
    dFADs.at[index, geometry ] = line
    dFADs.at[index, u ] = trajectory.u
    dFADs.at[index, v ] = trajectory.v
    return dFADs
class autocorrilation:
    def __init__(self, trajectory:Trajectory):
        # require regular interpolation
        if not hasattr(trajectory, "dt"):
            raise ValueError("trajectory must first be normalized with normalize_t()")

        self.traj = trajectory
        self.u = trajectory.u
        self.v = trajectory.v
        self.U = trajectory.U
        self.t = trajectory.t

        self.Umean = trajectory.Umean
        self.sigma2 = trajectory.sigma2
        self.dt = trajectory.dt
    @property
    def trajectory_length(self):
        return self.t[-1] - self.t[0]
    
    def calc_autocorrelation(self, tau):
        """Vector autocorrelation at lag tau (hours)."""
        tau = np.timedelta64(tau, 'h')
        taui = int(tau / self.dt)
        if taui == 0:
            return 1.0
        N = len(self.U)
        U_prime = self.U - self.Umean
        numerator = np.sum(
            U_prime[:-taui].real * U_prime[taui:].real
            + U_prime[:-taui].imag * U_prime[taui:].imag) / N
        return numerator / self.sigma2

    def calc_autocorrelation_series(self, tau):
        tau = np.timedelta64(tau, 'h')
        taui = int(tau / self.dt)
        seriesu = pd.Series(self.U.real)
        seriesv = pd.Series(self.U.imag)
        seriesspeed = pd.Series(np.abs(self.U))
        return (
            seriesu.autocorr(taui),
            seriesv.autocorr(taui),
            seriesspeed.autocorr(taui))
    
    def calc_autocorr_alltau(self, method='Vector'):
        Tau = []
        R = []
        dt_hours = int(self.dt / np.timedelta64(1, 'h'))
        for i in range(len(self.t) - 1):
            tau = i * dt_hours
            Tau.append(i * self.dt)
            if method == 'Vector':
                R.append(self.calc_autocorrelation(tau))

            elif method == 'Series':
                R.append(self.calc_autocorrelation_series(tau))
        return Tau, R    
    
def calc_autocorrilation(dFADs: gpd.GeoDataFrame, segment_length: int, Method='Vector', maxdt=48, dt = 4,  u = 'x_speed', v = 'y_speed') -> tuple[pd.DataFrame, list[int]]:
    """Calculates Autocorrilation on the entire dFAD dataset, producing a pandas dataframe of Tau, and Corrilations"""
    Tau_list = []
    R_list = []
    Ru_list = []
    Rv_list = []
    Rspeed_list = []
    traj_lengths = []
    traj_idx = []
    buoy_name_list = []
    segment_num_list = []
    startdate_list = []
    idx = 0

    for dFAD in range(len(dFADs)):
        dFAD_trajectry(dFADs, dFAD, u= u , v = v)

        traj = dFAD_trajectry(dFADs, dFAD, u= u , v = v)
        buoy_name = dFADs.at[dFAD, 'BuoyName']
        segments = traj.splice_dt_toolarge(maxdt=maxdt)
        buoy_chunk_idx = 0

        for seg in segments:
            if len(seg.t) <= 1:
                continue
            seg_norm = seg.normalize_t(dt=dt)
            chunks = seg_norm.splice_even_trajectories(segment_length)
            for chunk in chunks:
                acn = autocorrilation(chunk)
                traj_lengths.append(acn.trajectory_length)
                Tau, R = acn.calc_autocorr_alltau(method=Method)
                traj_idx.extend([idx] * len(Tau))
                buoy_name_list.extend([buoy_name] * len(Tau))
                segment_num_list.extend([buoy_chunk_idx] * len(Tau))
                chunk_sd = chunk.t[0]
                startdate_list.extend([chunk_sd]*len(Tau))
                buoy_chunk_idx += 1
                idx += 1
                Tau_list.extend(Tau)
                if Method == 'Vector':
                    R_list.extend(R)
                elif Method == 'Series':
                    Ru_list.extend([r[0] for r in R])
                    Rv_list.extend([r[1] for r in R])
                    Rspeed_list.extend([r[2] for r in R])

    if Method == 'Vector':
        return pd.DataFrame({"Tau": Tau_list, "R": R_list, "BuoyName": buoy_name_list, "segment_number": segment_num_list, 'starttime': startdate_list}, index=traj_idx), traj_lengths
    if Method == 'Series':
        return pd.DataFrame({'Tau': Tau_list, 'Ru': Ru_list, 'Rv': Rv_list, 'Rspeed': Rspeed_list}, index=traj_idx), traj_lengths

def _pivot_to_matrix(data: pd.DataFrame, column: str, value_column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a long-form dataframe into matrix form, pivoting on `column`
    (e.g. 'Tau' for autocorrelation, 'freq' for power spectra)."""
    pivot = data.pivot_table(index=data.index, columns=column, values=value_column)

    pivot = pivot.sort_index(axis=1)
    A = pivot.to_numpy()
    cols = pivot.columns.to_numpy()
    traj_ids = pivot.index.to_numpy()
    return A, cols, traj_ids

def autocorrelation_matrix(data: pd.DataFrame, value_column: str = 'R') -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ Convert autocorrelation dataframe into matrix form."""
    return _pivot_to_matrix(data, column='Tau', value_column=value_column)

def powerspectrum_matrix(data: pd.DataFrame, value_column: str = 'PSD') -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ Convert power spectrum dataframe into matrix form."""
    return _pivot_to_matrix(data, column='freq', value_column=value_column)

def matrix_to_acf_df( A: np.ndarray, Taus: np.ndarray, Traj_id: 
                     np.ndarray, value_column: str = 'R') -> pd.DataFrame:
    """Convert matrix-form autocorrelation data back into
    long-form pandas dataframe. """
    df = pd.DataFrame(A,index=Traj_id,columns=Taus)
    df.index.name = 'Trajectory'
    df = df.stack().reset_index()
    df.columns = ['Trajectory','Tau', value_column]
    df = df.set_index('Trajectory')
    return df

def bootstrap_autocorrilation(data, n_resamples):
    A, taus, traj_id = autocorrelation_matrix(data)
    """Bootstrap autocorrelation matrix"""
    ntraj = A.shape[0]
    # Bootstrap trajectory indices
    idx = np.random.randint(0,ntraj,size=(n_resamples, ntraj))
    # Mean autocorrelation for each bootstrap sample
    boot_means = A[idx].mean(axis=1)
    result = pd.DataFrame({
            'R': boot_means.mean(axis=0),
            'R_975': np.quantile(boot_means, 0.975, axis=0),
            'R_025': np.quantile(boot_means, 0.025, axis=0),},index=taus)
    result.index.name = 'Tau'
    return result

def _block_bootstrap_matrix(data: pd.DataFrame, n_resamples: int, column: str, value_column: str,
                             window_size: int = 20) -> pd.DataFrame:
    """
    Generic block bootstrap for long-form data (e.g. autocorrelation or power
    spectrum), where blocks are defined by contiguous time windows of
    `window_size` days based on the `starttime` column.

    Blocks are resampled with replacement. Each resample draws n_blocks blocks
    (same number as in the original data) and computes the mean of
    `value_column` (pivoted on `column`) across all trajectories/segments in
    the selected blocks.
    """
    A, cols, traj_ids = _pivot_to_matrix(data, column=column, value_column=value_column)  # (n_traj, n_cols)

    # One starttime per trajectory (index order matches A rows via traj_ids)
    meta = data[['starttime']].groupby(data.index).first()
    start_times = pd.to_datetime(meta.loc[traj_ids, 'starttime'])

    # Assign each trajectory to an integer block based on starttime
    t0 = start_times.min()
    days_from_start = (start_times - t0).dt.total_seconds() / 86400
    block_ids = (days_from_start // window_size).astype(int).to_numpy()

    unique_blocks = np.unique(block_ids)
    n_blocks = len(unique_blocks)

    # Map block_id -> row indices in A
    block_to_rows = {b: np.where(block_ids == b)[0] for b in unique_blocks}

    boot_means = np.empty((n_resamples, len(cols)))
    for s in range(n_resamples):
        # Resample blocks with replacement
        sampled_blocks = np.random.choice(unique_blocks, size=n_blocks, replace=True)
        # Collect all trajectory rows from sampled blocks
        row_idx = np.concatenate([block_to_rows[b] for b in sampled_blocks])
        boot_means[s] = A[row_idx].mean(axis=0)

    result = pd.DataFrame({
        value_column:                boot_means.mean(axis=0),
        f'{value_column}_975': np.quantile(boot_means, 0.975, axis=0),
        f'{value_column}_025': np.quantile(boot_means, 0.025, axis=0),
    }, index=cols)
    result.index.name = column
    return result

def block_bootstrap(data: pd.DataFrame, n_resamples: int, window_size: int = 20) -> pd.DataFrame:
    """
    Block bootstrap for autocorrelation data, where blocks are defined by
    contiguous time windows of `window_size` days based on the `starttime` column.

    Blocks are resampled with replacement. Each resample draws n_blocks blocks
    (same number as in the original data) and computes the mean ACF across all
    trajectories in the selected blocks.
    """
    return _block_bootstrap_matrix(data, n_resamples, column='Tau', value_column='R', window_size=window_size)

def block_bootstrap_psd(data: pd.DataFrame, n_resamples: int, window_size: int = 20) -> pd.DataFrame:
    """
    Block bootstrap for power spectral density data, where blocks are defined by
    contiguous time windows of `window_size` days based on the `starttime` column.

    Blocks are resampled with replacement. Each resample draws n_blocks blocks
    (same number as in the original data) and computes the mean PSD (per
    frequency) across all trajectory segments in the selected blocks.
    """
    return _block_bootstrap_matrix(data, n_resamples, column='freq', value_column='PSD', window_size=window_size)

def interp_results(data, interval = 0.25):

    """interp mean ACF onto intervals of x hrs"""
    start, end  = data.index[0], data.index[-1]
    index_new  = pd.timedelta_range(start, end, freq = pd.Timedelta(interval, 'hours'))
    data_interp = data.reindex(data.index.union(index_new))
    data_interp = data_interp.interpolate(method = 'index')
    return data_interp.loc[index_new]
class Powerspectrum:
    def __init__(self, trajectory:Trajectory):
        self.traj = trajectory
        self.u = trajectory.u
        self.v = trajectory.v
        self.U = trajectory.U
        self.t = trajectory.t

        self.Umean = trajectory.Umean
        self.sigma2 = trajectory.sigma2
        self.dt = trajectory.dt
        self.dtseconds = self.dt /np.timedelta64(1, 's')
        self.Uprime = self.U - self.Umean
        self.freq = 1/self.dtseconds
    
    def welch(self,data, window = 'hann_periodic'):
        f, PSD = signal.welch(data, 1/self.dtseconds, window = window)
        return f, PSD

    def calc_fft(self, data=None):
        if data is None:
            data = self.Uprime.real

        fft = np.fft.fft(data)
        fftfreq = np.fft.fftfreq(len(data), d=self.dtseconds)
        # positive_index = fftfreq > 0
        # fftfreq = fftfreq[positive_index]
        # fft = fft[positive_index]
        return fft, fftfreq,
    
    def calc_psd(self, fft): 
        psd = (2 /(self.freq*len(self.Uprime)))*  np.abs(fft)**2
        return psd
        
def calc_powerspectrum(dFADs: gpd.GeoDataFrame, segment_length: int, interp_dt = 4 , 
                       maxdt = 48, method = 'welch', window = 'hann_periodic', dimention = 'u', u = 'x_speed' , v = 'y_speed')-> tuple[pd.DataFrame, list[int]]:
    freqs= []
    psds = []
    trajidx = []
    VARS = []
    startdate_list = []
    idx = 0
    for dFAD in range(len(dFADs)):
        traj = dFAD_trajectry(dFADs, index= dFAD, u = u , v =v )
        segments = traj.splice_dt_toolarge(maxdt=maxdt)
        for seg in segments:
            if len(seg.t) <= 1:
                continue
            seg_norm = seg.normalize_t(dt=interp_dt)
            chunks = seg_norm.splice_even_trajectories(segment_length)
            for chunk in chunks:
                ps = Powerspectrum(chunk)
                data = ps.Uprime.real if dimention == 'u' else ps.Uprime.imag
                if method == 'welch':
                    f, psd = ps.welch(window = window, data = data)
                if method == 'fft':
                    fft, freq = ps.calc_fft(data)
                    psd = ps.calc_psd(fft)
                    mask = freq > 0 
                    f = freq[mask]
                    psd = psd[mask]
                freqs.extend(f)
                psds.extend(psd)
                trajidx.extend([idx]*len(f))
                VARS.extend([data.var()]*len(f))
                startdate_list.extend([chunk.t[0]]*len(f))
                #print(np.trapezoid(psd,f), data.var())
                idx += 1
            
    return pd.DataFrame({'freq': freqs, 'PSD': psds, 'VARS': VARS, 'starttime': startdate_list}, index = trajidx)


### Coherence calciations 
class coherence_traj:
    def __init__(self, trajectory1:Trajectory, trajectory2:Trajectory):
        self.traj1 = trajectory1
        self.traj2 = trajectory2
        self.fftu1 = np.fft.rfft(self.traj1.u - np.mean(self.traj1.u))
        self.fftu2 = np.fft.rfft(self.traj2.u - np.mean(self.traj2.u))
        self.fftv1 = np.fft.rfft(self.traj1.v - np.mean(self.traj1.v))
        self.fftv2 = np.fft.rfft(self.traj2.v - np.mean(self.traj2.v))
        self.fftfreq = np.fft.rfftfreq(len(self.traj1.u), self.traj1.dt/np.timedelta64(1, 's'))
    
    def autospectral(self):
        """Calculates the autospectra for the u and v"""
        Suu1 = np.abs(self.fftu1)**2
        Svv1 = np.abs(self.fftv1)**2
        Suu2 = np.abs(self.fftu2)**2
        Svv2 = np.abs(self.fftv2)**2
        return Suu1, Svv1, Suu2, Svv2
    
    def cross_spectral(self):
        Su1u2 = self.fftu1 * np.conj(self.fftu2)
        Sv1v2 = self.fftv1 * np.conj(self.fftv2)
        return Su1u2, Sv1v2
    
def calc_coherence(dFADs:gpd.GeoDataFrame, segment_length: int, maxdt =48, dt= 4):
    """calcuates cohernce between U_dFADS and the mapped speeds U_model U(u,v)"""

    freqs = []
    trajidx = []
    Suu1s, Svv1s, Suu2s, Svv2s = [] , [], [], []
    Su1u2s, Sv1v2s = [], []
    starttime_list = []
    idx = 0
    for dFAD in range(len(dFADs)):
        traj1 = dFAD_trajectry(dFADs, index= dFAD, u = 'x_speed', v = 'y_speed')
        traj2 = dFAD_trajectry(dFADs, index= dFAD, u = 'mapped_u', v = 'mapped_v')
        segments1  = traj1.splice_dt_toolarge(maxdt=maxdt)
        segments2  = traj2.splice_dt_toolarge(maxdt=maxdt)
        for seg1, seg2 in zip(segments1, segments2): 
            if len(seg1.t) <= 1: 
                continue
            seg1_norm = seg1.normalize_t(dt = dt)
            seg2_norm = seg2.normalize_t(dt = dt)
            chunks1 = seg1_norm.splice_even_trajectories(segment_length)
            chunks2 = seg2_norm.splice_even_trajectories(segment_length)
            for chunk1, chunk2 in zip(chunks1, chunks2):
                co = coherence_traj(chunk1, chunk2)
                starttime = chunk1.t[0]
                Suu1, Svv1, Suu2, Svv2 = co.autospectral()
                Su1u2, Sv1v2 = co.cross_spectral()
                Suu1s.extend(Suu1)
                Svv1s.extend(Svv1)
                Suu2s.extend(Suu2)
                Svv2s.extend(Svv2)
                Su1u2s.extend(Su1u2)
                Sv1v2s.extend(Sv1v2)
                freqs.extend(co.fftfreq)
                trajidx.extend([idx]*len(co.fftfreq))
                idx += 1
                starttime_list.extend([starttime]*len(co.fftfreq))

    return pd.DataFrame({'freq':freqs, 'Suu1': Suu1s, 'Suu2':Suu2s, 'Su1u2' : Su1u2s,
                         'Svv1': Svv1s, 'Svv2':Svv2s, 'Sv1v2' : Sv1v2s, 'starttime' : starttime_list}, index = trajidx)

def calc_coherence_mean(cohr_list): 
    cohr =pd.DataFrame(index = cohr_list.freq.unique())
    cohr['Suu1'] = cohr_list.groupby('freq')['Suu1'].mean()
    cohr['Suu2'] = cohr_list.groupby('freq')['Suu2'].mean()
    cohr['Su1u2'] = cohr_list.groupby('freq')['Su1u2'].mean()
    cohr['Su1u2'] = cohr['Su1u2'].abs()**2
    cohr['cohr_u'] = cohr.Su1u2/ (cohr.Suu1 * cohr.Suu2)

    cohr['Svv1'] = cohr_list.groupby('freq')['Svv1'].mean()
    cohr['Svv2'] = cohr_list.groupby('freq')['Svv2'].mean()
    cohr['Sv1v2'] = cohr_list.groupby('freq')['Sv1v2'].mean()
    cohr['Sv1v2'] = cohr['Sv1v2'].abs()**2
    cohr['cohr_v'] = cohr.Sv1v2/ (cohr.Svv1 * cohr.Svv2)
    return cohr

def block_bootstrap_cohr(cohr_list: pd.DataFrame, n_resamples: int, window_size: int = 20) -> pd.DataFrame:
    """
    Block bootstrap for coherence data, where blocks are defined by
    contiguous time windows of `window_size` days based on the `starttime` column.

    Blocks are resampled with replacement. Each resample draws n_blocks blocks
    (same number as in the original data) and computes coherence from the mean
    cross-spectra of all trajectories in the selected blocks (Welch-style averaging
    is preserved within each bootstrap sample).
    """
    # One starttime per trajectory
    meta = cohr_list[['starttime']].groupby(cohr_list.index).first()
    traj_ids = meta.index.to_numpy()
    start_times = pd.to_datetime(meta['starttime'])

    # Assign each trajectory to an integer block based on starttime
    t0 = start_times.min()
    days_from_start = (start_times - t0).dt.total_seconds() / 86400
    block_ids = (days_from_start // window_size).astype(int).to_numpy()

    unique_blocks = np.unique(block_ids)
    n_blocks = len(unique_blocks)

    # Map block_id -> trajectory IDs in that block
    block_to_trajs = {b: traj_ids[block_ids == b] for b in unique_blocks}

    # Pre-group by trajectory index for efficient resampling with replacement
    traj_groups = {tid: grp for tid, grp in cohr_list.groupby(cohr_list.index)}

    freqs = np.sort(cohr_list['freq'].unique())
    boot_cohr_u = np.empty((n_resamples, len(freqs)))
    boot_cohr_v = np.empty((n_resamples, len(freqs)))

    for s in range(n_resamples):
        if s % 100 == 0: 
            print(f'{s}/{n_resamples}')
        # Resample blocks with replacement
        sampled_blocks = np.random.choice(unique_blocks, size=n_blocks, replace=True)
        # Collect all trajectory data from sampled blocks (duplicates included)
        sampled_traj_ids = np.concatenate([block_to_trajs[b] for b in sampled_blocks])
        sample = pd.concat([traj_groups[tid] for tid in sampled_traj_ids])

        cohr = calc_coherence_mean(sample)
        boot_cohr_u[s] = cohr['cohr_u'].reindex(freqs).to_numpy()
        boot_cohr_v[s] = cohr['cohr_v'].reindex(freqs).to_numpy()

    result = pd.DataFrame({
        'cohr_u':     boot_cohr_u.mean(axis=0),
        'cohr_u_975': np.quantile(boot_cohr_u, 0.975, axis=0),
        'cohr_u_025': np.quantile(boot_cohr_u, 0.025, axis=0),
        'cohr_v':     boot_cohr_v.mean(axis=0),
        'cohr_v_975': np.quantile(boot_cohr_v, 0.975, axis=0),
        'cohr_v_025': np.quantile(boot_cohr_v, 0.025, axis=0),
    }, index=freqs)
    result.index.name = 'freq'
    return result


"""The extreme events of the two-dimensional Kolmogorov flow: observable, event catalog, forecasts and limits.

The observable is the enstrophy q(t), the domain mean of the squared vorticity. Peaks of q above its 99th
percentile are the events. Times and leads are in time units (t.u.). data/DATA_README.md describes the files.
"""
import os

import numpy as np
import pandas as pd

import event_score as es
from event_data import EventData

DT = 0.1                         # t.u. between the stored values of q
GRID, K_MAX = 128, 32            # output grid and largest resolved wavenumber of the simulation
MEAN_FLOW = (-3.10187575e-4, 2.95953046e-5)                      # constant domain-mean velocity
MODELS = ('Conv', 'ConvAtt', 'ResAtt')                           # diffusion models
CUTOFFS = ('0.15', '0.20', '0.25', '0.30', '0.35', '0.40', '0.45')     # cutoff wavelength / domain size
EXAMPLE_EVENT = 30               # event of Fig. 1C, Fig. 4B and Fig. S5
SPINUP = 2                       # leads that cannot end the search after filtering of the initial state
REFILL_SEED = 20260924           # random phases of the refilled scales
SEED_CUTOFF = 20261020           # bootstrap resamples of Fig. 4B and Table S5
SEED_GROUPS = 20261112           # resamples and permutations of Fig. S3


class Events(EventData):
    """
    The 134 events and their ensemble forecasts (files in filepath/filename).

    A run is named by the diffusion model, the smallest scale kept in the initial state ('full' or a label of
    CUTOFFS), and the band below it, which is removed ('none') or replaced by climatological scales ('refilled').
    """
    RUN = ('model', 'cutoff', 'band')
    MAIN = ('Conv', 'full', 'none')

    def __init__(self, filepath, filename='kolmogorov'):
        super().__init__(filepath, filename)
        self.catalog = pd.read_csv(os.path.join(self.folder, 'events.csv'), index_col='event')
        self.q = np.load(os.path.join(self.folder, 'enstrophy.npy'), mmap_mode='r')      # one value per DT
        self.threshold = float(np.quantile(self.q, 0.99))
        self.R = float(es.crps_fair(np.asarray(self.q, float), self.threshold))
        with np.load(os.path.join(self.folder, 'forecast_members.npz')) as z:
            self.table = pd.DataFrame({c: z[c] for c in (*self.RUN, 'event', 'lead')})
            self.members = z['enstrophy'].astype(float)                                  # (row of table, member)
        self.table['crps'] = es.crps_fair(self.members.T, self.catalog.q_peak.values[self.table.event])
        self.table['score'] = 1 - self.table.crps / self.R

    def limit(self, *run, max_lead=None, **named):
        """As in event_data.py; if small scales were filtered out, failures at the first leads do not end the search."""
        if self.run(*run, **named)[1] == 'full':
            return super().limit(*run, max_lead=max_lead, **named)
        return limit_after_spinup(self.score(*run, **named)[:, :max_lead])

    def dns_error(self):
        """Error of q(t_e) over the 100 perturbed simulations started 6.5 t.u. before each event."""
        with np.load(os.path.join(self.folder, 'dns_members.npz')) as z:
            return np.sqrt(np.mean((z['members'] - z['reference'][:, None]) ** 2, axis=1))

    def dns_runs(self):
        """Simulations of the DNS ensembles and of the perturbation growth."""
        return pd.read_csv(os.path.join(self.folder, 'dns_runs.csv'))

    def lyapunov_time(self):
        """Inverse of the largest Lyapunov exponent."""
        r = self.dns_runs()
        return 1 / r[r.kind == 'lyapunov'].rate.mean()

    def initial_state(self, event, lead):
        """Vorticity coefficients of the true state 'lead' = 1..15 t.u. before an event."""
        return np.load(os.path.join(self.folder, 'initial_states.npy'), mmap_mode='r')[event, lead - 1].astype(complex)

    def dns_state(self, row):
        """Velocity (2, x, y) from which the simulation in a row of dns_runs.csv starts, in double precision."""
        states = np.load(os.path.join(self.folder, 'dns_states.npy'), mmap_mode='r')
        return np.fft.irfft2(_full_spectrum(states[row]), s=(GRID, GRID))


def limit_after_spinup(score, spinup=SPINUP):
    """
    Limits where failures at the first 'spinup' leads do not end the search. A model needs about 2 t.u. to rebuild
    the small scales that a filter removed from the initial state (SI Appendix, Section S6).
    """
    S = np.array(score, float)
    early = S[:, :spinup] > 0
    S[:, :spinup] = 1
    T, censored = es.compute_limit(S)
    last_early = np.where(early.any(1), spinup - early[:, ::-1].argmax(1), 0)
    return np.where(T > spinup, T, last_early).astype(float), censored


## ------------------------
## Fields
## ------------------------

def _full_spectrum(half):
    """Place the coefficients for kx = -32..32, ky = 0..32 in the rfft2 layout of the grid."""
    out = np.zeros(half.shape[:-2] + (GRID, GRID // 2 + 1), complex)
    out[..., np.arange(-K_MAX, K_MAX + 1), :K_MAX + 1] = half
    return out * GRID ** 2


def velocity_from_spectrum(half):
    """
    Velocity (..., 2, x, y) of the divergence-free field with the given vorticity coefficients.
    """
    kx, ky = np.arange(-K_MAX, K_MAX + 1)[:, None], np.arange(K_MAX + 1)[None, :]
    k2 = np.where(kx ** 2 + ky ** 2 == 0, 1, kx ** 2 + ky ** 2)
    uv = np.stack([1j * ky * half / k2, -1j * kx * half / k2], axis=-3)
    uv[..., 0, K_MAX, 0], uv[..., 1, K_MAX, 0] = MEAN_FLOW
    return np.fft.irfft2(_full_spectrum(uv), s=(GRID, GRID))


def vorticity_from_spectrum(half):
    """
    Vorticity (..., x, y) with the given coefficients.
    """
    return np.fft.irfft2(_full_spectrum(half), s=(GRID, GRID))


def enstrophy(velocity):
    """
    Domain mean of the squared vorticity dv/dx - du/dy of velocities (..., 2, x, y).
    """
    k = np.fft.fftfreq(GRID, 1 / GRID)
    dvdx = np.fft.ifft(np.fft.fft(velocity[..., 1, :, :], axis=-2) * 1j * k[:, None], axis=-2).real
    dudy = np.fft.ifft(np.fft.fft(velocity[..., 0, :, :], axis=-1) * 1j * k, axis=-1).real
    return np.mean((dvdx - dudy) ** 2, axis=(-2, -1))


## ------------------------
## Removal and refilling of small scales in the initial state
## ------------------------

def _wavenumbers():
    k = np.fft.fftfreq(GRID, 1 / GRID)
    return np.meshgrid(k, k, indexing='ij')                      # axis 0 = x, axis 1 = y


def kept_modes(cutoff):
    """
    Modes with |k| <= 1 / cutoff; 'cutoff' is a label of CUTOFFS or 'full'.
    """
    kx, ky = _wavenumbers()
    return np.ones((GRID, GRID), bool) if cutoff == 'full' else np.hypot(kx, ky) <= 1 / float(cutoff) + 1e-9


def lowpass(field, cutoff):
    """
    Remove all scales smaller than the cutoff from a field (..., x, y).
    """
    return field if cutoff == 'full' else np.fft.ifft2(np.fft.fft2(field) * kept_modes(cutoff)).real


def refill(velocity, cutoff, climatology, peak_index, members):
    """
    Initial velocities (member, 2, x, y) whose removed scales are replaced by climatological ones.

    The removed modes get the climatological mean plus an anomaly with the climatological energy of every
    wavevector, random phases and zero divergence. This restores the enstrophy but not the small scales of the
    event. 'climatology' holds mean_hat and anomaly_amplitude of the training simulation (refill_climatology.npz).
    """
    kx, ky = _wavenumbers()
    radius = np.hypot(kx, ky)
    radius[0, 0] = 1.0
    direction = np.stack([1j * ky / radius, -1j * kx / radius])
    removed, low = ~kept_modes(cutoff), lowpass(velocity, cutoff)
    out = np.empty((members, *velocity.shape))
    for m in range(members):
        rng = np.random.default_rng([REFILL_SEED, 1, int(peak_index), m])
        noise = np.fft.fft2(rng.standard_normal((GRID, GRID)))
        anomaly = climatology['anomaly_amplitude'] * noise / np.maximum(np.abs(noise), 1e-12)
        out[m] = low + np.fft.ifft2((climatology['mean_hat'] + anomaly * direction) * removed).real
    return out

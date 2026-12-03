"""Seven-day FreDN post-processor. Input windows begin at local midnight.

predict() accepts load arrays shaped (origins,672,channels), ordered as in
the fitted file, and forecast temperature (origins,168,stations) in Celsius.
History is the 672 observed quarters ending 15 min before the origin.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLOCK = ('sin_24h', 'cos_24h', 'sin_12h', 'cos_12h')
HISTORY = ('prior_week_same_day_minus_forecast', 'prior_week_average_minus_forecast')
DAILY_TEMP = ('daily_HDD_sin', 'daily_HDD_cos', 'daily_CDD_sin', 'daily_CDD_cos')
HOURLY_TEMP = ('hourly_T_anomaly', 'hourly_HDD_anomaly', 'hourly_CDD_anomaly')
FEATURE_NAMES = CLOCK + HISTORY + DAILY_TEMP + HOURLY_TEMP
FEATURE_COUNTS = {
    'shape': len(CLOCK + HISTORY),
    'shape_daily_t2m': len(CLOCK + HISTORY + DAILY_TEMP),
    'shape_hourly_t2m': len(FEATURE_NAMES),
}
SLICES = {'D1-D3': slice(0, 3), 'D4-D7': slice(3, 7)}
ALPHAS = (0., .25, .5, .75, 1.)
RIDGE = 1.0


def daily_center(x):
    return x - x.mean(axis=2, keepdims=True, dtype=np.float64)


def feature_matrix(base, history, hourly, n_features):
    """One channel, (origin, lead day, slot); all train and inference features are ex ante."""
    if base.ndim != 3 or base.shape[1:] != (7, 96) or history.shape != base.shape:
        raise ValueError('Expected matched load windows (origins, 7, 96)')
    phase = np.arange(96) * (2*np.pi/96)
    f = np.empty((*base.shape, n_features), dtype=np.float64)
    for i, wave in enumerate((np.sin(phase), np.cos(phase), np.sin(2*phase), np.cos(2*phase))):
        f[..., i] = wave
    # History day 0 = origin-7, day 6 = origin-1. Align by target weekday.
    f[..., 4] = history.astype(np.float64) - base
    f[..., 5] = history.mean(axis=1, keepdims=True, dtype=np.float64) - base
    if n_features > FEATURE_COUNTS['shape']:
        if hourly is None or hourly.shape != (*base.shape[:2], 24):
            raise ValueError('Expected a complete (origins, 7, 24) forecast for this station')
        day_t = hourly.mean(2, keepdims=True)
        for start, degree in ((6, np.maximum(18-day_t, 0)), (8, np.maximum(day_t-22, 0))):
            f[..., start] = degree * np.sin(phase)
            f[..., start+1] = degree * np.cos(phase)
        if n_features == len(FEATURE_NAMES):
            for i, term in enumerate((hourly, np.maximum(18-hourly, 0), np.maximum(hourly-22, 0)), 10):
                # Use the value for the enclosing hour at :00, :15, :30 and :45.
                f[..., i] = np.repeat(term, 4, axis=2)
    f -= f.mean(2, keepdims=True)
    return f


def fit_coefficients(x, y, day_weights):
    """Fit scaled ridge on centered daily residuals; return coefficients in input units."""
    cols = x.shape[-1]
    weights = np.broadcast_to(day_weights[:, :, None], y.shape).ravel()
    x = x.reshape(-1, cols)
    xtw = x.T * weights
    gram = xtw @ x / weights.sum()
    cross = xtw @ y.ravel() / weights.sum()
    scale = np.sqrt(np.maximum(0, np.diag(gram)))
    scale[scale < 1e-8] = 1
    standardized_gram = gram / np.outer(scale, scale)
    beta = np.linalg.solve(standardized_gram + RIDGE*np.eye(cols), cross/scale)
    return beta/scale


@dataclass
class ShapeCorrector:
    weights: dict
    alpha: np.ndarray
    weather_station_index: np.ndarray
    weather_stations: np.ndarray
    source_file: np.ndarray
    target: np.ndarray

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['features'], FEATURE_NAMES)
            weights = {k: archive['weights_'+k] for k in FEATURE_COUNTS}
            return cls(weights, *[archive[k] for k in (
                'alpha', 'weather_station_index', 'weather_stations', 'source_file', 'target')])

    def save(self, path):
        np.savez_compressed(path, features=np.array(FEATURE_NAMES), alpha=self.alpha,
                            weather_station_index=self.weather_station_index, weather_stations=self.weather_stations,
                            source_file=self.source_file, target=self.target,
                            **{'weights_'+k: v for k, v in self.weights.items()})

    def predict(self, base, history, forecast_t2m=None, *, model='shape_hourly_t2m'):
        """Return 15-minute forecasts. Weather is optional for model='shape'."""
        base = np.asarray(base)
        history = np.asarray(history)
        nc = len(self.target)
        if base.ndim != 3 or base.shape[1:] != (672,nc) or history.shape != base.shape:
            raise ValueError(f'Expected (N,672,{nc}) forecast and history for the same origins')
        if not np.isfinite(base).all() or not np.isfinite(history).all():
            raise ValueError('Forecast and history must be finite')
        n_features = FEATURE_COUNTS[model]
        n = len(base)
        base = base.reshape(n, 7, 96, nc)
        history = history.reshape(base.shape)
        weather = None
        if model != 'shape':
            weather = np.asarray(forecast_t2m, dtype=float)
            if weather.shape != (n,168,len(self.weather_stations)) or not np.isfinite(weather).all():
                raise ValueError('Expected finite hourly forecasts in the archived station order')
            weather = weather.reshape(n,7,24,-1)
        result = np.empty_like(base, dtype=np.float64)
        for j in range(nc):
            hourly = None if weather is None else weather[..., self.weather_station_index[j]]
            x = feature_matrix(base[...,j], history[...,j], hourly, n_features)
            correction = daily_center(x @ self.weights[model][j]) * self.alpha[None,:,None]
            result[...,j] = base[...,j] + correction
        return result.reshape(n,672,nc)

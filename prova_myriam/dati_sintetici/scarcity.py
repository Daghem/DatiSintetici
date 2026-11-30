"""Adattamento del generatore a un campione reale e bilanciamento delle classi.

Il canvas di un progetto di dati sintetici descrive il contratto in due righe:

    "Un micro-dataset reale (es. 5-10 foto per classe di difetto) ...
     Output: 1. Un dataset bilanciato arricchito con immagini sintetiche"

Tradotto per un generatore tabellare/temporale, il contratto è:

1. **input**: un campione reale piccolo, non una descrizione a parole;
2. **generazione**: nuove osservazioni con la stessa struttura del campione;
3. **output**: un dataset bilanciato, dove la classe scarsa è stata
   arricchita con esempi sintetici.

Questo modulo fornisce esattamente i tre passi:

* :func:`fit_from_sample` — stima i parametri del generatore (livello, trend,
  stagionalità, rumore, autocorrelazione) su un campione reale;
* :func:`generate_from_sample` — genera una serie nuova con quei parametri;
* :func:`augment_minority_class` — bilancia un dataset etichettato
  arricchendo la classe minoritaria.

Il limite è dichiarato: con meno di due cicli stagionali nel campione la
stagionalità non è stimabile e viene omessa.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .config import ChannelSpec, NoiseSpec, SeasonalitySpec, TrendSpec
from .generator import generate_time_series
from .utils import infer_freq, seasonal_periods

__all__ = [
    "fit_from_sample",
    "generate_from_sample",
    "augment_minority_class",
    "rescale_trend",
]


def _as_series(sample: pd.Series | pd.DataFrame | np.ndarray) -> pd.Series:
    """Normalizza l'input in una Series numerica senza NaN."""
    if isinstance(sample, pd.DataFrame):
        if sample.shape[1] != 1:
            raise ValueError(
                "il campione deve essere univariate: "
                f"hai {sample.shape[1]} colonne"
            )
        series = sample.iloc[:, 0]
    elif isinstance(sample, pd.Series):
        series = sample
    else:
        series = pd.Series(np.asarray(sample).ravel())

    series = pd.to_numeric(series, errors="coerce").dropna()
    if len(series) == 0:
        raise ValueError("il campione non contiene valori numerici")
    return series


def _fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Retta ai minimi quadrati: restituisce (slope, intercept)."""
    if len(x) < 2:
        return 0.0, float(y[0]) if len(y) else 0.0
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    var = float(np.sum((x - x_mean) ** 2))
    if var <= 0:
        return 0.0, y_mean
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / var)
    return slope, y_mean - slope * x_mean


def _lag1_autocorrelation(residual: np.ndarray) -> float:
    """Autocorrelazione al primo ritardo dei residui."""
    if len(residual) < 3:
        return 0.0
    centered = residual - residual.mean()
    denominator = float(np.dot(centered, centered))
    if denominator <= 0:
        return 0.0
    rho = float(np.dot(centered[:-1], centered[1:]) / denominator)
    return float(np.clip(rho, -0.95, 0.95))


def fit_from_sample(
    sample: pd.Series | pd.DataFrame | np.ndarray,
    freq: str | None = None,
    name: str = "y",
    min_cycles: int = 2,
    seasonal: bool = True,
) -> ChannelSpec:
    """Stima i parametri del generatore su un campione reale.

    La stima è congiunta (trend + armoniche ai periodi candidati) ai minimi
    quadrati: il trend è una retta, la stagionalità è una somma di armoniche,
    il rumore è ciò che resta.

    Args:
        sample: Serie reale (Series, DataFrame a una colonna, o array).
        freq: Frequenza di campionamento; se ``None`` viene dedotta
            dall'indice temporale (o si assume ``"D"``).
        name: Nome del canale generato.
        min_cycles: Cicli minimi da osservare per stimare un periodo.
        seasonal: Se ``False`` la stagionalità non viene stimata.

    Returns:
        Un :class:`ChannelSpec` pronto per :func:`dati_sintetici.generate_series`.
    """
    series = _as_series(sample)
    n = len(series)
    if n < 3:
        raise ValueError(
            f"servono almeno 3 osservazioni per stimare il campione (ne hai {n})"
        )

    freq = freq or infer_freq(series.index)
    values = series.to_numpy(dtype=float)
    t = np.arange(n, dtype=float)
    tn = t / max(n - 1, 1)  # tempo normalizzato, come nel generatore

    candidates: list[float] = []
    if seasonal:
        for _label, period in seasonal_periods(freq).items():
            if period * min_cycles <= n:
                candidates.append(float(period))

    design = [np.ones(n), tn]
    for period in candidates:
        design.append(np.sin(2.0 * np.pi * t / period))
        design.append(np.cos(2.0 * np.pi * t / period))

    matrix = np.column_stack(design)
    beta, *_ = np.linalg.lstsq(matrix, values, rcond=None)
    residual = values - matrix @ beta

    intercept, slope = float(beta[0]), float(beta[1])
    trend = intercept + slope * tn

    noise_scale = float(np.std(residual))
    signal_scale = float(np.std(values))

    periods: list[float] = []
    amplitudes: list[float] = []
    phases: list[float] = []
    for index, period in enumerate(candidates):
        a = float(beta[2 + 2 * index])
        b = float(beta[3 + 2 * index])
        amplitude = float(np.hypot(a, b))
        # una periodo si tiene solo se la sua ampiezza e' sopra il rumore
        threshold = max(1.5 * noise_scale, 0.02 * signal_scale)
        if amplitude >= threshold:
            periods.append(period)
            amplitudes.append(amplitude)
            phases.append(float(np.arctan2(b, a)))

    rho = _lag1_autocorrelation(residual)
    noise = (
        NoiseSpec.ar1(scale=noise_scale, rho=rho)
        if abs(rho) >= 0.2
        else NoiseSpec.gaussian(scale=noise_scale)
    )

    seasonality = (
        SeasonalitySpec(kind="sinus", periods=tuple(periods), amplitude=tuple(amplitudes), phase=tuple(phases))
        if periods
        else SeasonalitySpec(kind="none")
    )

    return ChannelSpec(
        name=name,
        trend=TrendSpec.linear(slope=slope, intercept=intercept),
        seasonality=seasonality,
        noise=noise,
    )


def rescale_trend(spec: ChannelSpec, from_length: int, to_length: int) -> ChannelSpec:
    """Riscala il trend per mantenere la velocita' per osservazione.

    Il trend del generatore e' espresso su un tempo normalizzato ``[0, 1]``:
    applicando lo stesso ``ChannelSpec`` a serie di lunghezza diversa la
    pendenza cambia. Questo helper la riporta alla stessa velocita' per
    osservazione.
    """
    if from_length <= 1 or to_length <= 1 or from_length == to_length:
        return spec
    factor = (to_length - 1) / (from_length - 1)
    return replace(spec, trend=replace(spec.trend, slope=spec.trend.slope * factor))


def generate_from_sample(
    sample: pd.Series | pd.DataFrame | np.ndarray,
    n: int,
    freq: str | None = None,
    start: str | pd.Timestamp | None = None,
    seed: int | None = 0,
    name: str | None = None,
) -> pd.DataFrame:
    """Genera una serie nuova con la struttura di un campione reale.

    Args:
        sample: Il campione reale da cui imparare.
        n: Quante osservazioni generare.
        freq: Frequenza; dedotta dall'indice del campione se ``None``.
        start: Primo timestamp; se ``None`` si continua dal campione.
        seed: Seme del generatore.
        name: Nome della colonna; di default il nome della colonna del campione.

    Returns:
        Un DataFrame con una colonna e indice temporale.
    """
    series = _as_series(sample)
    freq = freq or infer_freq(series.index)

    if name is None:
        if isinstance(sample, pd.DataFrame):
            name = sample.columns[0]
        elif isinstance(sample, pd.Series):
            name = sample.name or "y"
        else:
            name = "y"

    spec = fit_from_sample(series, freq=freq, name=name)
    spec = rescale_trend(spec, from_length=len(series), to_length=n)

    if start is None:
        if isinstance(series.index, pd.DatetimeIndex) and len(series.index):
            start = series.index[-1] + pd.tseries.frequencies.to_offset(freq)
        else:
            start = "2020-01-01"

    return generate_time_series(
        n=n,
        freq=freq,
        start=start,
        seed=seed,
        channels=[spec],
    )


def augment_minority_class(
    frame: pd.DataFrame,
    label_col: str,
    value_col: str | None = None,
    target_ratio: float = 1.0,
    freq: str | None = None,
    seed: int | None = 0,
    synthetic_flag: str = "is_synthetic",
) -> pd.DataFrame:
    """Bilancia un dataset arricchendo la classe minoritaria con dati sintetici.

    E' l'output 1 del canvas: "un dataset bilanciato arricchito con immagini
    sintetiche". La classe minoritaria viene campionata, il generatore viene
    adattato ai suoi parametri e vengono sintetizzate osservazioni finche' il
    rapporto fra le classi raggiunge ``target_ratio``.

    Le righe sintetiche valorizzano ``value_col``, ``label_col`` e il flag
    ``synthetic_flag``; le altre colonne restano ``NaN``.

    Args:
        frame: Dataset con una colonna di etichette e una di valori.
        label_col: Nome della colonna con le etichette.
        value_col: Nome della colonna con i valori; se ``None`` si sceglie la
            prima colonna numerica diversa dall'etichetta.
        target_ratio: Rapporto_minority/majority da raggiungere.
        freq: Frequenza di campionamento.
        seed: Seme del generatore.
        synthetic_flag: Nome della colonna booleana che marca le righe sintetiche.

    Returns:
        Un nuovo DataFrame con le righe originali e quelle sintetiche.
    """
    if label_col not in frame.columns:
        raise KeyError(f"colonna etichette {label_col!r} non trovata")

    if value_col is None:
        numeric = [
            c
            for c in frame.columns
            if c != label_col and pd.api.types.is_numeric_dtype(frame[c])
        ]
        if not numeric:
            raise ValueError("nessuna colonna numerica disponibile come valori")
        value_col = numeric[0]

    counts = frame[label_col].value_counts()
    if len(counts) < 2:
        raise ValueError("servono almeno due classi per bilanciare")

    minority_label = counts.index[-1]
    majority_label = counts.index[0]
    n_minority = int(counts[minority_label])
    n_majority = int(counts[majority_label])
    needed = int(np.ceil(target_ratio * n_majority - n_minority))

    original = frame.copy()
    original[synthetic_flag] = False

    if needed <= 0:
        return original

    minority_values = frame.loc[frame[label_col] == minority_label, value_col]
    if len(minority_values) < 3:
        raise ValueError(
            "la classe minoritaria ha troppo pochi esempi per essere campionata "
            f"({len(minority_values)}): servono almeno 3"
        )

    freq = freq or infer_freq(frame.index)
    block = len(minority_values)
    rng = np.random.default_rng(seed)

    generated: list[pd.Series] = []
    remaining = needed
    while remaining > 0:
        chunk = generate_from_sample(
            minority_values,
            n=block,
            freq=freq,
            seed=int(rng.integers(0, 2**31 - 1)),
            name=value_col,
        )
        series = chunk[value_col]
        take = min(remaining, block)
        generated.append(series.iloc[:take].reset_index(drop=True))
        remaining -= take

    synthetic = pd.concat(generated, ignore_index=True)
    synthetic_frame = pd.DataFrame({value_col: synthetic.to_numpy()})
    synthetic_frame[label_col] = minority_label
    synthetic_frame[synthetic_flag] = True

    # indice temporale coerente: si prosegue dopo l'ultimo timestamp reale
    if isinstance(frame.index, pd.DatetimeIndex) and len(frame.index):
        offset = pd.tseries.frequencies.to_offset(freq)
        stamps = pd.date_range(
            start=frame.index[-1] + offset, periods=len(synthetic_frame), freq=freq
        )
        synthetic_frame.index = stamps
    else:
        synthetic_frame.index = pd.RangeIndex(
            start=len(frame), stop=len(frame) + len(synthetic_frame)
        )

    return pd.concat([original, synthetic_frame], axis=0)

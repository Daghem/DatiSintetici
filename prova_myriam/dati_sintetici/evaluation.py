"""Metriche per la valutazione di un classificatore binario.

Il canvas chiede una metrica precisa, non un numero generico:

    "Macro F1-Score e Recall sulla classe 'Difettoso' (in fabbrica e' piu'
     grave lasciar passare un pezzo rotto che avere un falso allarme)."

Tradotto: la metrica deve dire due cose insieme — quanto bene separiamo le
classi (macro F1) e quanti difetti reali ci sfuggono (recall sulla classe
positiva). Questo modulo calcola le due, con sole dipendenze numpy.

Il calcolo e' point-wise (istante per istante): e' la metrica giusta quando
l'etichetta e' per riga. Per il conteggio di *eventi* su finestre (la
convenzione NAB, usata dal progetto Sentinel) il calcolo e' diverso e vive
in `sentinel/scoring.py`.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = ["binary_metrics", "confusion_counts", "comparison_table"]


def _as_labels(values: Sequence | np.ndarray | pd.Series, positive_label) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype == bool:
        return array.astype(bool)
    return array == positive_label


def confusion_counts(
    y_true: Sequence, y_pred: Sequence, positive_label=1
) -> dict[str, int]:
    """Conta i veri/falsi positivi e negativi."""
    truth = _as_labels(y_true, positive_label)
    prediction = _as_labels(y_pred, positive_label)
    if truth.shape != prediction.shape:
        raise ValueError("y_true e y_pred devono avere la stessa lunghezza")

    return {
        "tp": int(np.sum(truth & prediction)),
        "fp": int(np.sum(~truth & prediction)),
        "tn": int(np.sum(~truth & ~prediction)),
        "fn": int(np.sum(truth & ~prediction)),
    }


def _f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def binary_metrics(
    y_true: Sequence,
    y_pred: Sequence,
    positive_label=1,
) -> dict[str, float | int]:
    """Metriche di un classificatore binario.

    Returns:
        Un dizionario con ``accuracy``, ``precision``, ``recall`` (classe
        positiva), ``f1`` (classe positiva), ``f1_negative``, ``macro_f1``,
        i contei ``tp``/``fp``/``tn``/``fn`` e le support.

    Note:
        ``macro_f1`` e' la media delle F1 delle due classi: e' la metrica che
        non si lascia ingannare dalla classe sbilanciata.
    """
    counts = confusion_counts(y_true, y_pred, positive_label)
    tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]
    total = tp + fp + tn + fn

    precision, recall, f1_positive = _f1(tp, fp, fn)
    _, _, f1_negative = _f1(tn, fn, fp)
    accuracy = (tp + tn) / total if total else 0.0

    return {
        "n": total,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1_positive, 4),
        "f1_positive": round(f1_positive, 4),
        "f1_negative": round(f1_negative, 4),
        "macro_f1": round((f1_positive + f1_negative) / 2, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "support_positive": tp + fn,
        "support_negative": tn + fp,
    }


def comparison_table(
    metrics_by_system: Mapping[str, Mapping[str, float | int]],
    columns: Sequence[str] = ("macro_f1", "f1", "recall", "precision", "accuracy"),
) -> pd.DataFrame:
    """Mette i sistemi uno accanto all'altro, come chiede il canvas.

    "il numero del vostro sistema accanto a quello della baseline"
    """
    rows = []
    for name, metrics in metrics_by_system.items():
        row: dict[str, float | int | str] = {"system": name}
        for column in columns:
            row[column] = metrics.get(column)
        rows.append(row)
    return pd.DataFrame(rows).set_index("system")

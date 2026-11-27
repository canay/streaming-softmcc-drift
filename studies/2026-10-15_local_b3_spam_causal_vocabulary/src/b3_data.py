"""B3 ordered-stream loaders. Four historical streams through the frozen loader of the
memory-matched study; five additional public benchmark streams from the vlosing/driftDatasets
mirror (hash-recorded cache outside the project). Every loader returns (X float array,
y int array in source order, meta). Binary labels and the source-order rule are fixed here
before any run. Operation OPTION-B-FINISH-20261010."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

HIST_CACHE = Path("<controlled-workspace-parent>/_local_data_cache/softmcc_drift_20260826")
NEW_CACHE = Path("<controlled-workspace-parent>/_local_data_cache/softmcc_drift_b3_20261010")
CAP = 250000  # pre-declared cap for the three largest streams (source order, first CAP observations)
# Round B repair (MCC-DRIFT-20261015-B3-SPAM-CAUSAL-VOCABULARY, operation SOFTMCC-ROUND-B-APPLY-A-20261015):
# the Spam vocabulary is ranked on the 500-record warm-up prefix (b3_unit.WARMUP) instead of the first
# 2000 records, so the representation uses no record after the warm-up. The frozen 2026-10-10 loader
# is unchanged in its own run folder; this copy differs from it only in VOCAB_PREFIX and the meta text.
VOCAB_PREFIX = 500

DATASETS = {
    "electricity": {"source": "historical", "positive": "UP", "n_declared": 45312},
    "ozone_level": {"source": "historical", "positive": "ozone_day", "n_declared": 2536},
    "insects_abrupt_balanced": {"source": "historical", "positive": "class_code_2", "n_declared": 52848},
    "insects_gradual_balanced": {"source": "historical", "positive": "class_code_2", "n_declared": 24150},
    "weather": {"source": "new", "file": "weather/NEweather_data.csv", "labels": "weather/NEweather_class.csv", "positive": "rain (class 1)", "n_declared": 18159},
    "covertype": {"source": "new", "file": "covType/covType.arff", "positive": "cover type 2 (lodgepole pine) versus the rest", "cap": CAP, "n_declared": 581012},
    "airlines": {"source": "new", "file": "airlines/airlines.arff", "positive": "Delay = 1", "cap": CAP, "n_declared": 539383},
    "poker": {"source": "new", "file": "poker/poker-lsn.arff", "positive": "hand class 0 (nothing) versus the rest", "cap": CAP, "n_declared": 829201},
    "spam": {"source": "new", "file": "spam/spam.libsvm", "positive": "spam (label 1)", "n_declared": 9324},
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_historical(name, loader):
    x, y, meta = loader(name, HIST_CACHE)
    return np.asarray(x, dtype=float), np.asarray(y, dtype=int), {**meta, "cache": "historical_20260826"}


def _arff_frame(path):
    data, attrs = arff.loadarff(str(path))
    df = pd.DataFrame(data)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(lambda v: v.decode() if isinstance(v, bytes) else v)
    return df


def load_weather():
    x = pd.read_csv(NEW_CACHE / "weather/NEweather_data.csv", header=None).to_numpy(dtype=float)
    y = pd.read_csv(NEW_CACHE / "weather/NEweather_class.csv", header=None).iloc[:, 0].to_numpy(dtype=int)
    assert len(x) == len(y)
    return x, y, {"order": "source order (daily NOAA records as distributed)", "positive": "rain", "features": int(x.shape[1]), "change_points": []}


def load_covertype():
    df = _arff_frame(NEW_CACHE / "covType/covType.arff")
    labels = df.pop("class").astype(int).to_numpy()
    x = df.to_numpy(dtype=float)[:CAP]
    y = (labels[:CAP] == 2).astype(int)
    return x, y, {"order": "source order as distributed (first %d observations)" % CAP, "positive": "cover type 2", "features": int(x.shape[1]), "change_points": []}


def load_airlines():
    df = _arff_frame(NEW_CACHE / "airlines/airlines.arff")
    labels = df.pop("Delay").astype(int).to_numpy()
    codes = {}
    for col in ("Airline", "AirportFrom", "AirportTo"):
        cats = sorted(df[col].unique())
        codes[col] = {c: i for i, c in enumerate(cats)}
        df[col] = df[col].map(codes[col]).astype(float)
    df["DayOfWeek"] = df["DayOfWeek"].astype(float)
    x = df.to_numpy(dtype=float)[:CAP]
    y = labels[:CAP]
    return x, y, {"order": "source order as distributed (first %d observations)" % CAP, "positive": "Delay = 1", "features": int(x.shape[1]),
                  "categorical_encoding": "ordinal codes in sorted category order for Airline, AirportFrom, AirportTo (documented limitation)", "change_points": []}


def load_poker():
    df = _arff_frame(NEW_CACHE / "poker/poker-lsn.arff")
    labels = df.pop("class").astype(int).to_numpy()
    for col in df.columns:
        df[col] = df[col].astype(float)
    x = df.to_numpy(dtype=float)[:CAP]
    y = (labels[:CAP] == 0).astype(int)
    return x, y, {"order": "source order as distributed (first %d observations)" % CAP, "positive": "class 0 (no hand)", "features": int(x.shape[1]), "change_points": []}


def load_spam():
    rows, labels = [], []
    with open(NEW_CACHE / "spam/spam.libsvm", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            labels.append(int(float(parts[0])))
            rows.append({int(k): float(v) for k, v in (p.split(":") for p in parts[1:])})
    n_features = max(max(r) for r in rows if r) + 1
    # keep the 500 most frequent features in the warm-up prefix of VOCAB_PREFIX records (order-preserving)
    freq = {}
    for r in rows[:VOCAB_PREFIX]:
        for k in r:
            freq[k] = freq.get(k, 0) + 1
    keep = sorted(sorted(freq, key=lambda k: (-freq[k], k))[:500])
    pos = {k: i for i, k in enumerate(keep)}
    x = np.zeros((len(rows), len(keep)), dtype=float)
    for i, r in enumerate(rows):
        for k, v in r.items():
            if k in pos:
                x[i, pos[k]] = v
    y = np.asarray(labels, dtype=int)
    y = (y == 1).astype(int) if set(np.unique(y)) <= {0, 1} else (y > 0).astype(int)
    return x, y, {"order": "source order as distributed", "positive": "spam", "features": int(x.shape[1]), "raw_features": int(n_features),
                  "feature_selection": "500 most frequent binary features within the first %d records, the learner warm-up prefix (Round B repair)" % VOCAB_PREFIX, "change_points": []}


def load(name, historical_loader=None):
    spec = DATASETS[name]
    if spec["source"] == "historical":
        assert historical_loader is not None
        return load_historical(name, historical_loader)
    x, y, meta = {"weather": load_weather, "covertype": load_covertype, "airlines": load_airlines, "poker": load_poker, "spam": load_spam}[name]()
    meta["cache"] = "b3_20261010"
    meta["source_files"] = {k: sha(NEW_CACHE / spec[k]) for k in ("file", "labels") if k in spec}
    return x, y, meta


def inventory():
    receipt = json.loads((NEW_CACHE / "ACQUISITION_RECEIPT.json").read_text(encoding="utf-8"))
    return receipt

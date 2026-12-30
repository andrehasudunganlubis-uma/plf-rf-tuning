#!/usr/bin/env python
# coding: utf-8

# In[38]:


get_ipython().system('pip install python-docx')


# In[2]:


# ============================================================
# CELL 1 — Imports, konfigurasi global, dan cek lingkungan
# ============================================================
import os, sys, time, json, platform, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import matplotlib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    average_precision_score, balanced_accuracy_score, matthews_corrcoef,
)
from scipy.stats import wilcoxon, friedmanchisquare

warnings.filterwarnings("ignore", category=FutureWarning)

CONFIG = {
    "master_seed": 2026,
    "n_runs": 10,
    "pilot_run": 0,                       # BARU: run 0 = pilot (dipakai memutuskan desain)
    "final_runs": list(range(1, 11)),     # BARU: eksperimen akhir memakai run 1..10
    "pop_size": 8,
    "max_iter": 11,                       # RS/RS_PLF: 8 x 11 = 88 evaluasi
    "dsa_iter": 5,                        # DSA: 8 + 2 x 8 x 5 = 88 evaluasi
    "dsa_P": 0.5,
    "dsa_FP": 0.618,
    "top_k": 5,                           # BARU: promosi top-k ke fidelitas penuh (khusus PLF)
    "s_min": 0.10,
    "s_max": 0.40,
    "test_size": 0.20,
    "val_size": 0.20,
    "max_rows": 30_000,
    "n_jobs": -1,
    "datasets": ["adult", "covertype", "higgs"],
}

_N, _T_dsa, _T_rs = CONFIG["pop_size"], CONFIG["dsa_iter"], CONFIG["max_iter"]
assert _N + 2 * _N * _T_dsa == _N * _T_rs, "Anggaran DSA dan RS tidak sama!"
print("Anggaran evaluasi per metode (pencarian):", _N * _T_rs)
print("Evaluasi tambahan promosi top-k (metode PLF):", CONFIG["top_k"])

# Ruang pencarian HP (INCLUSIVE). Nama HAARUS sama dengan argumen RandomForestClassifier.
BOUNDS = {
    "n_estimators":     (50, 200),
    "max_depth":        (3, 30),
    "min_samples_leaf": (1, 10),
    "max_features":     (0.05, 1.0),      # BARU: fraksi fitur per split (kontinu)
}
HP_NAMES = list(BOUNDS.keys())
HP_INT = {"n_estimators", "max_depth", "min_samples_leaf"}   # sisanya float

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

env_info = {
    "python": sys.version.split()[0],
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scipy": scipy.__version__,
    "scikit-learn": sklearn.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "cpu_count": os.cpu_count(),
}
for k, v in env_info.items():
    print(f"{k:>14}: {v}")

with open(RESULTS_DIR / "config.json", "w") as fh:
    json.dump({"config": CONFIG, "bounds": BOUNDS, "env": env_info}, fh, indent=2)
print("\nConfig tersimpan di", RESULTS_DIR / "config.json")


# In[3]:


# ============================================================
# CELL 2 — Pemuat dataset, split train/val/test, dan pilot waktu
# ============================================================
import zlib
from sklearn.datasets import fetch_openml, fetch_covtype

# ---------- Loader: tiap fungsi mengembalikan (X: DataFrame, y: Series 0/1, sumber) ----------
def load_adult():
    d = fetch_openml("adult", version=2, as_frame=True)
    X, y = d.data.copy(), d.target
    y = (y.astype(str).str.strip() == ">50K").astype(np.int8)          # positif = penghasilan >50K
    cat_cols = list(X.select_dtypes(exclude="number").columns)
    for c in cat_cols:                                                   # NaN -> kategori 'missing'
        col = X[c].astype(object)
        X[c] = col.where(col.notna(), "missing")
    X = pd.get_dummies(X, columns=cat_cols, dtype=np.float32)            # one-hot (tanpa memakai label)
    return X, y, "OpenML 'adult' v2 (UCI Adult / Census Income)"

def load_covertype():
    d = fetch_covtype(as_frame=True)
    X = d.data.copy()
    y = (d.target == 2).astype(np.int8)                                  # kelas 2 (mayoritas) vs lainnya
    return X, y, "sklearn fetch_covtype (UCI Covertype), dibinerkan: kelas 2 vs sisanya"

def load_higgs():
    d = fetch_openml(data_id=23512, as_frame=True)                       # VERIFIKASI: cek shape di output
    X = d.data.apply(pd.to_numeric).astype(np.float32)
    y = d.target.astype(str).astype(int).astype(np.int8)                 # 1 = signal
    return X, y, "OpenML id 23512 (HIGGS, versi subset OpenML)"

LOADERS = {"adult": load_adult, "covertype": load_covertype, "higgs": load_higgs}

# ---------- Subsampel stratified (SEKALI per dataset, seed tetap) ----------
def _subsample(X, y, max_rows, seed):
    if len(y) <= max_rows:
        return X, y
    X_s, _, y_s, _ = train_test_split(X, y, train_size=max_rows,
                                      stratify=y, random_state=seed)
    return X_s, y_s

DATA, rows = {}, []
for name in CONFIG["datasets"]:
    X, y, source = LOADERS[name]()
    n_raw, n_feat = X.shape
    X, y = _subsample(X, y, CONFIG["max_rows"], CONFIG["master_seed"])
    DATA[name] = {
        "X": np.ascontiguousarray(X.to_numpy(dtype=np.float32)),
        "y": y.to_numpy(dtype=np.int8),
        "source": source,
    }
    rows.append({
        "dataset": name, "source": source,
        "rows_raw": n_raw, "rows_used": len(y), "features": n_feat,
        "n_class0": int((y == 0).sum()), "n_class1": int((y == 1).sum()),
        "positive_rate": round(float(y.mean()), 4),
    })
    del X, y

summary = pd.DataFrame(rows)
summary.to_csv(RESULTS_DIR / "dataset_summary.csv", index=False)
print(summary.drop(columns="source").to_string(index=False))

# ---------- Seed per (dataset, run) dan fungsi split ----------
def seed_for(name, run):
    return (CONFIG["master_seed"] + zlib.crc32(name.encode()) % 10_000 + run * 7919) % (2**31 - 1)

def make_splits(name, run):
    """Split stratified train/val/test. Berbeda tiap run, tetap untuk (dataset, run)."""
    X, y, s = DATA[name]["X"], DATA[name]["y"], seed_for(name, run)
    X_tmp, X_te, y_tmp, y_te = train_test_split(
        X, y, test_size=CONFIG["test_size"], stratify=y, random_state=s)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tmp, y_tmp, test_size=CONFIG["val_size"], stratify=y_tmp, random_state=s)
    return {"X_tr": X_tr, "y_tr": y_tr, "X_val": X_val, "y_val": y_val,
            "X_te": X_te, "y_te": y_te, "seed": s}

# ---------- Cek split (run 0) ----------
print("\nUkuran split (run 0):")
for name in CONFIG["datasets"]:
    sp = make_splits(name, 0)
    print(f"  {name:>10}: train={len(sp['y_tr']):>6}  val={len(sp['y_val']):>6}  "
          f"test={len(sp['y_te']):>6}  pos_rate(train)={sp['y_tr'].mean():.3f}")

# ---------- Pilot waktu: 1 kali fit RF (HP di tengah ruang pencarian) ----------
print("\nPilot waktu (1 fit, n_estimators=125, max_depth=12, min_samples_leaf=5):")
pilot = {}
for name in CONFIG["datasets"]:
    sp = make_splits(name, 0)
    t0 = time.perf_counter()
    RandomForestClassifier(n_estimators=125, max_depth=12, min_samples_leaf=5,
                           random_state=0, n_jobs=CONFIG["n_jobs"]).fit(sp["X_tr"], sp["y_tr"])
    pilot[name] = time.perf_counter() - t0
    n_eval = CONFIG["pop_size"] * CONFIG["max_iter"]
    ff_run = pilot[name] * n_eval
    print(f"  {name:>10}: {pilot[name]:6.2f} s/fit -> 1 run FF ≈ {ff_run/60:5.1f} menit")

n_eval = CONFIG["pop_size"] * CONFIG["max_iter"]
total = sum(pilot.values()) * n_eval * CONFIG["n_runs"] * 2.3   # FF + PLF(~0.3x) + random search (1x)
print(f"\nTaksiran kasar total semua eksperimen: ≈ {total/3600:.1f} jam "
      f"(n_runs={CONFIG['n_runs']}, 3 metode teroptimisasi)")


# In[4]:


# ============================================================
# CELL 3 — Fungsi fitness, subset, metrik, dan sanity check
# ============================================================
def decode(pos):
    """Posisi kontinu -> HP valid. Integer dibulatkan, max_features dibulatkan 3 desimal; semua di-clip."""
    out = {}
    for v, name in zip(np.asarray(pos, dtype=float), HP_NAMES):
        lo, hi = BOUNDS[name]
        v = float(np.clip(v, lo, hi))
        out[name] = int(np.rint(v)) if name in HP_INT else round(v, 3)
    return out

def build_rf(pos, rf_seed):
    return RandomForestClassifier(**decode(pos), random_state=rf_seed, n_jobs=CONFIG["n_jobs"])

def stratified_subset(X, y, frac, seed):
    if frac >= 1.0:
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=frac, stratify=y, random_state=seed)
    return Xs, ys

def fitness(pos, X_fit, y_fit, X_val, y_val, rf_seed):
    """F1 pada VALIDATION SET TETAP (model dilatih di X_fit, bisa subset)."""
    model = build_rf(pos, rf_seed).fit(X_fit, y_fit)
    return f1_score(y_val, model.predict(X_val), zero_division=0)

def cost_units(pos, n_rows):
    """Proksi biaya independen mesin: baris latih x pohon x fraksi fitur per split."""
    d = decode(pos)
    return n_rows * d["n_estimators"] * d["max_features"]

def evaluate_model(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
    }

# ---------- Sanity check 1: decode (batas: 50-200, 3-30, 1-10, 0.05-1.0) ----------
assert decode([49.6, 21.3, 1.2, 0.3333]) == {"n_estimators": 50, "max_depth": 21, "min_samples_leaf": 1, "max_features": 0.333}
assert decode([125.5, 12.4, 5.5, 0.5])   == {"n_estimators": 126, "max_depth": 12, "min_samples_leaf": 6, "max_features": 0.5}
assert decode([10, 99, 0, 0.001])        == {"n_estimators": 50, "max_depth": 30, "min_samples_leaf": 1, "max_features": 0.05}
assert decode([999, -5, 50, 5])          == {"n_estimators": 200, "max_depth": 3, "min_samples_leaf": 10, "max_features": 1.0}
print("decode(): OK\n")

# ---------- Sanity check 2: F1 latih vs F1 validasi ----------
mid = np.array([125, 12, 5, 0.3], dtype=float)
print("F1 latih vs F1 validasi (HP tengah):")
for name in CONFIG["datasets"]:
    sp = make_splits(name, CONFIG["pilot_run"])
    m = build_rf(mid, 0).fit(sp["X_tr"], sp["y_tr"])
    f_tr = f1_score(sp["y_tr"], m.predict(sp["X_tr"]), zero_division=0)
    f_va = f1_score(sp["y_val"], m.predict(sp["X_val"]), zero_division=0)
    print(f"  {name:>10}: F1 latih={f_tr:.4f}  F1 validasi={f_va:.4f}  selisih={f_tr-f_va:+.4f}")

# ---------- Sanity check 3: kurva biaya fit terhadap fraksi data ----------
print("\nWaktu fit (detik) menurut fraksi data latih, rata-rata 3 ulangan:")
print(f"  {'dataset':>10}  " + "  ".join(f"{f:>6.0%}" for f in (0.10, 0.25, 0.40, 1.00)) + "   rasio 10%/100%")
for name in CONFIG["datasets"]:
    sp = make_splits(name, CONFIG["pilot_run"])
    times = []
    for frac in (0.10, 0.25, 0.40, 1.00):
        ts = []
        for rep in range(3):
            Xs, ys = stratified_subset(sp["X_tr"], sp["y_tr"], frac, seed=rep)
            t0 = time.perf_counter()
            fitness(mid, Xs, ys, sp["X_val"], sp["y_val"], rf_seed=0)
            ts.append(time.perf_counter() - t0)
        times.append(float(np.mean(ts)))
    print(f"  {name:>10}  " + "  ".join(f"{t:>6.2f}" for t in times) + f"   {times[0]/times[-1]:.2f}")


# In[5]:


# ============================================================
# CELL 4 — Inti optimizer, random search, dan promosi top-k
# ============================================================
LOWS  = np.array([BOUNDS[k][0] for k in HP_NAMES], dtype=float)
HIGHS = np.array([BOUNDS[k][1] for k in HP_NAMES], dtype=float)

def init_swarm(rng, n):
    return rng.uniform(LOWS, HIGHS, size=(n, len(HP_NAMES)))

def swarm_update(ducks, leader, rng, t, T):
    """Update sederhana (tidak dipakai di eksperimen akhir; default argumen saja)."""
    n = len(ducks)
    r1, r2 = rng.random((n, 1)), rng.random((n, 1))
    partner = ducks[rng.integers(0, n, size=n)]
    return np.clip(ducks + r1 * (leader - ducks) + r2 * (partner - ducks), LOWS, HIGHS)

def random_update(ducks, leader, rng, t, T):
    """Random search: kandidat baru bebas tiap iterasi, leader diabaikan."""
    return rng.uniform(LOWS, HIGHS, size=ducks.shape)

def fidelity(mode, t, T):
    if mode == "FF":
        return 1.0
    return CONFIG["s_min"] + (CONFIG["s_max"] - CONFIG["s_min"]) * t / (T - 1)

def promote_top_k(archive, sp, seed, k):
    """
    Evaluasi ulang k kandidat UNIK terbaik (menurut skor tercatat) pada fidelitas PENUH.
    archive: list (posisi, skor F1 pada fidelitasnya sendiri).
    Mengembalikan (posisi terbaik, F1 validasi fidelitas penuh, jumlah evaluasi, cost units).
    """
    ranked = sorted(archive, key=lambda a: a[1], reverse=True)
    seen, cands = set(), []
    for pos, _ in ranked:
        key = tuple(decode(pos).values())
        if key in seen:
            continue
        seen.add(key)
        cands.append(pos)
        if len(cands) == k:
            break
    best_pos, best_fit, cost = None, -1.0, 0
    for pos in cands:
        s = fitness(pos, sp["X_tr"], sp["y_tr"], sp["X_val"], sp["y_val"], seed)
        cost += cost_units(pos, len(sp["y_tr"]))
        if s > best_fit:
            best_fit, best_pos = float(s), np.array(pos, dtype=float)
    return best_pos, best_fit, len(cands), cost

def run_swarm(sp, mode, update_fn=random_update):
    """Dipakai untuk RS (mode FF) dan RS_PLF (mode PLF) lewat update_fn=random_update."""
    assert mode in ("FF", "PLF")
    N, T = CONFIG["pop_size"], CONFIG["max_iter"]
    seed = sp["seed"]
    rng_init, rng_upd, rng_sub = (np.random.default_rng(seed + k) for k in (11, 22, 33))

    ducks = init_swarm(rng_init, N)
    best_fit, best_pos = -1.0, None
    archive, hist, cost_total, n_evals = [], [], 0, 0

    t_search0 = time.perf_counter()
    for t in range(T):
        frac = fidelity(mode, t, T)
        if mode == "FF":
            X_fit, y_fit = sp["X_tr"], sp["y_tr"]
        else:
            X_fit, y_fit = stratified_subset(sp["X_tr"], sp["y_tr"], frac,
                                             seed=int(rng_sub.integers(2**31 - 1)))
        t_it0 = time.perf_counter()
        fits = np.array([fitness(d, X_fit, y_fit, sp["X_val"], sp["y_val"], seed) for d in ducks])
        it_time = time.perf_counter() - t_it0
        n_evals += N
        cost_total += sum(cost_units(d, len(y_fit)) for d in ducks)
        for d, ft in zip(ducks, fits):
            archive.append((d.copy(), float(ft)))

        i = int(np.argmax(fits))
        if fits[i] > best_fit:
            best_fit, best_pos = float(fits[i]), ducks[i].copy()
        hist.append({"iteration": t + 1, "fidelity": frac, "n_fit_rows": len(y_fit),
                     "iter_best": float(fits[i]), "iter_mean": float(fits.mean()),
                     "best_so_far": best_fit, "iter_time": it_time, "cum_cost": cost_total})
        if t < T - 1:
            ducks = update_fn(ducks, best_pos, rng_upd, t, T)

    n_promote = 0
    if mode == "PLF" and CONFIG["top_k"] > 0:      # promosi top-k: dihitung dalam waktu dan biaya pencarian
        best_pos, best_fit, n_promote, c = promote_top_k(archive, sp, seed, CONFIG["top_k"])
        n_evals += n_promote
        cost_total += c
    search_time = time.perf_counter() - t_search0
    assert n_evals == N * T + n_promote

    t_f0 = time.perf_counter()
    model = build_rf(best_pos, seed).fit(sp["X_tr"], sp["y_tr"])
    final_fit_time = time.perf_counter() - t_f0

    return {
        "mode": mode, "theta": decode(best_pos), "best_val_f1": best_fit,   # fidelitas penuh (sebanding)
        "history": pd.DataFrame(hist), "n_promote": n_promote,
        "search_time": search_time, "final_fit_time": final_fit_time,
        "total_time": search_time + final_fit_time,
        "cost_units": cost_total, "n_evals": n_evals,
        "test": evaluate_model(model, sp["X_te"], sp["y_te"]),
    }


# In[6]:


# ============================================================
# CELL 5 — Vanilla RF dan registri metode
# ============================================================
def run_vanilla(sp):
    """RF dengan HP bawaan scikit-learn."""
    t0 = time.perf_counter()
    model = RandomForestClassifier(random_state=sp["seed"], n_jobs=CONFIG["n_jobs"]).fit(sp["X_tr"], sp["y_tr"])
    fit_time = time.perf_counter() - t0
    return {
        "mode": "VANILLA",
        "theta": {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
        "best_val_f1": f1_score(sp["y_val"], model.predict(sp["X_val"]), zero_division=0),
        "history": None, "n_promote": 0, "search_time": 0.0, "final_fit_time": fit_time,
        "total_time": fit_time, "cost_units": 0, "n_evals": 0,
        "test": evaluate_model(model, sp["X_te"], sp["y_te"]),
    }

METHODS = {
    "VANILLA": lambda sp: run_vanilla(sp),
    "RS":      lambda sp: run_swarm(sp, "FF",  update_fn=random_update),
    "RS_PLF":  lambda sp: run_swarm(sp, "PLF", update_fn=random_update),
}

def run_method(name, sp):
    r = METHODS[name](sp)
    r["mode"] = name
    return r
print("Metode terdaftar:", list(METHODS))


# In[50]:


# ============================================================
# CELL 4B — Duck Swarm Algorithm (Zhang & Wen, 2024) + smoke test pilot
# ============================================================
def run_dsa(sp, mode):
    assert mode in ("FF", "PLF")
    N, T = CONFIG["pop_size"], CONFIG["dsa_iter"]
    P, FP = CONFIG["dsa_P"], CONFIG["dsa_FP"]
    D, seed = len(HP_NAMES), sp["seed"]
    assert N + 2 * N * T == N * CONFIG["max_iter"], "anggaran DSA dan RS harus sama"
    rng_init, rng, rng_sub = (np.random.default_rng(seed + k) for k in (11, 22, 33))

    n_evals, cost_total, archive = 0, 0, []

    def make_data(stage):
        if mode == "FF":
            return 1.0, sp["X_tr"], sp["y_tr"]
        frac = CONFIG["s_min"] + (CONFIG["s_max"] - CONFIG["s_min"]) * stage / T
        Xs, ys = stratified_subset(sp["X_tr"], sp["y_tr"], frac,
                                   seed=int(rng_sub.integers(2**31 - 1)))
        return frac, Xs, ys

    def loss(pos, data):                       # DSA meminimalkan: loss = 1 - F1(validasi)
        nonlocal n_evals, cost_total
        _, Xf, yf = data
        n_evals += 1
        cost_total += cost_units(pos, len(yf))
        l = 1.0 - fitness(pos, Xf, yf, sp["X_val"], sp["y_val"], seed)
        archive.append((np.array(pos, dtype=float), 1.0 - l))
        return l

    hist = []
    def log(stage, data, t_start):
        hist.append({"iteration": stage, "fidelity": data[0], "n_fit_rows": len(data[2]),
                     "iter_best": 1 - float(f.min()), "iter_mean": 1 - float(f.mean()),
                     "best_so_far": 1 - f_leader,
                     "iter_time": time.perf_counter() - t_start, "cum_cost": cost_total})

    t_search0 = time.perf_counter()

    # Stage 0: inisialisasi (Eq. 1)
    X = init_swarm(rng_init, N)
    data = make_data(0)
    t_it = time.perf_counter()
    f = np.array([loss(x, data) for x in X])
    i0 = int(np.argmin(f))
    leader, f_leader = X[i0].copy(), float(f[i0])
    log(0, data, t_it)

    for t in range(1, T + 1):
        data = make_data(t)
        t_it = time.perf_counter()
        mu = (np.sin(2 * rng.random()) + 1.0) * (1.0 - (t - 1) / T)    # Eq. (3)-(4); mu > 0 di semua iterasi
        CF1, CF2, KF1, KF2 = rng.random(4) / FP                         # Eq. (7): (1/FP)*rand
        f_start = f.copy()

        for i in range(N):                                              # eksplorasi (Eq. 2): selalu diterima
            j = int(rng.choice([m for m in range(N) if m != i]))
            if P > rng.random():
                new = X[i] + mu * X[i] * np.sign(rng.random(D) - 0.5)
            else:
                new = X[i] + CF1 * (leader - X[i]) + CF2 * (X[j] - X[i])
            new = np.clip(new, LOWS, HIGHS)
            f_new = loss(new, data)
            X[i], f[i] = new, f_new
            if f_new < f_leader:
                leader, f_leader = new.copy(), float(f_new)

        for i in range(N):                                              # eksploitasi (Eq. 6): hanya jika lebih baik
            if f_start[i] > f[i]:
                new = X[i] + mu * (leader - X[i])
            else:
                j, k = rng.choice([m for m in range(N) if m != i], size=2, replace=False)
                new = X[i] + KF1 * (leader - X[i]) + KF2 * (X[k] - X[j])
            new = np.clip(new, LOWS, HIGHS)
            f_new = loss(new, data)
            if f_new < f[i]:
                X[i], f[i] = new, f_new
            if f_new < f_leader:
                leader, f_leader = new.copy(), float(f_new)
        log(t, data, t_it)

    best_val = 1 - f_leader
    n_promote = 0
    if mode == "PLF" and CONFIG["top_k"] > 0:                           # promosi top-k (dihitung penuh)
        leader, best_val, n_promote, c = promote_top_k(archive, sp, seed, CONFIG["top_k"])
        n_evals += n_promote
        cost_total += c
    search_time = time.perf_counter() - t_search0
    assert n_evals == N + 2 * N * T + n_promote

    t_f0 = time.perf_counter()
    model = build_rf(leader, seed).fit(sp["X_tr"], sp["y_tr"])
    final_fit_time = time.perf_counter() - t_f0

    return {
        "mode": mode, "theta": decode(leader), "best_val_f1": best_val,
        "history": pd.DataFrame(hist), "n_promote": n_promote,
        "search_time": search_time, "final_fit_time": final_fit_time,
        "total_time": search_time + final_fit_time,
        "cost_units": cost_total, "n_evals": n_evals,
        "test": evaluate_model(model, sp["X_te"], sp["y_te"]),
    }

METHODS["DSA"] = lambda sp: run_dsa(sp, "FF")
METHODS["DSA_PLF"] = lambda sp: run_dsa(sp, "PLF")

# ---------- Smoke test: Adult, RUN PILOT ----------
sp = make_splits("adult", CONFIG["pilot_run"])
order = ["VANILLA", "RS", "RS_PLF", "DSA", "DSA_PLF"]
res_all = {m: run_method(m, sp) for m in order}

tbl = pd.DataFrame([{
    "method": m, "evals": res_all[m]["n_evals"],
    "search_s": round(res_all[m]["search_time"], 2),
    "total_s": round(res_all[m]["total_time"], 2),
    "cost_1e6": round(res_all[m]["cost_units"] / 1e6, 2),
    "val_f1": round(res_all[m]["best_val_f1"], 4),
    "test_f1": round(res_all[m]["test"]["f1"], 4),
    "test_acc": round(res_all[m]["test"]["accuracy"], 4),
    "roc_auc": round(res_all[m]["test"]["roc_auc"], 4),
    "pr_auc": round(res_all[m]["test"]["pr_auc"], 4),
    "theta": res_all[m]["theta"],
} for m in order])
print(tbl.to_string(index=False))

for a, b in (("DSA_PLF", "DSA"), ("RS_PLF", "RS")):
    print(f"\n{a} vs {b}:  waktu search -{1 - res_all[a]['search_time']/res_all[b]['search_time']:.1%}"
          f" | waktu total -{1 - res_all[a]['total_time']/res_all[b]['total_time']:.1%}"
          f" | cost units -{1 - res_all[a]['cost_units']/res_all[b]['cost_units']:.1%}")

print("\nbest_so_far per stage (F1 validasi pada fidelitas masing-masing):")
h1, h2 = res_all["DSA"]["history"], res_all["DSA_PLF"]["history"]
print(pd.DataFrame({"stage": h1["iteration"], "DSA": h1["best_so_far"].round(4),
                    "DSA_PLF": h2["best_so_far"].round(4),
                    "PLF_frac": h2["fidelity"].round(3)}).to_string(index=False))
print("\nval_f1 akhir (fidelitas penuh, sebanding antar metode):",
      {m: round(res_all[m]["best_val_f1"], 4) for m in order})


# In[8]:


# ============================================================
# CELL 5b — Successive Halving (baseline multi-fidelity) + varian ablasi top-k
# ============================================================
def run_sh(sp, eta=2, n0=64):
    """
    Successive Halving atas fraksi baris data latih, kandidat acak seragam.
    Rung j: fraksi = s_min * eta^j, kandidat = n0 / eta^j  ->  64 / 32 / 16 / 8 pada 10% / 20% / 40% / 80%.
    Anggaran ~ 25.6 'fit penuh' (setara RS_PLF: 88 x 25% + 5 promosi ~ 27). 120 evaluasi.
    """
    seed = sp["seed"]
    n_rungs = 4
    fracs = [CONFIG["s_min"] * eta ** j for j in range(n_rungs)]
    assert fracs[-1] <= 1.0
    rng_init, rng_sub = (np.random.default_rng(seed + k) for k in (11, 33))

    cands = init_swarm(rng_init, n0)        # 8 kandidat pertama = populasi awal metode lain
    n_evals, cost_total, hist = 0, 0, []
    best_pos = None

    t_search0 = time.perf_counter()
    for j, frac in enumerate(fracs):
        Xs, ys = stratified_subset(sp["X_tr"], sp["y_tr"], frac,
                                   seed=int(rng_sub.integers(2**31 - 1)))
        t_r = time.perf_counter()
        scores = np.array([fitness(c, Xs, ys, sp["X_val"], sp["y_val"], seed) for c in cands])
        n_evals += len(cands)
        cost_total += sum(cost_units(c, len(ys)) for c in cands)
        order = np.argsort(-scores, kind="stable")
        hist.append({"iteration": j + 1, "fidelity": frac, "n_fit_rows": len(ys),
                     "iter_best": float(scores[order[0]]), "iter_mean": float(scores.mean()),
                     "best_so_far": float(scores[order[0]]),
                     "iter_time": time.perf_counter() - t_r,
                     "cum_cost": cost_total, "n_cands": len(cands)})
        best_pos = cands[order[0]].copy()
        if j < n_rungs - 1:
            cands = cands[order[: max(1, len(cands) // eta)]]
    search_time = time.perf_counter() - t_search0

    t_f0 = time.perf_counter()
    model = build_rf(best_pos, seed).fit(sp["X_tr"], sp["y_tr"])
    final_fit_time = time.perf_counter() - t_f0

    return {
        "mode": "SH", "theta": decode(best_pos),
        "best_val_f1": f1_score(sp["y_val"], model.predict(sp["X_val"]), zero_division=0),  # fidelitas penuh
        "history": pd.DataFrame(hist), "n_promote": 0,
        "search_time": search_time, "final_fit_time": final_fit_time,
        "total_time": search_time + final_fit_time,
        "cost_units": cost_total, "n_evals": n_evals,
        "test": evaluate_model(model, sp["X_te"], sp["y_te"]),
    }

def with_top_k(fn, k):
    """Jalankan fn dengan CONFIG['top_k'] sementara diganti k (untuk ablasi)."""
    def wrapped(sp):
        old = CONFIG["top_k"]
        CONFIG["top_k"] = k
        try:
            return fn(sp)
        finally:
            CONFIG["top_k"] = old
    return wrapped

METHODS["SH"] = run_sh
for _k in (0, 1, 3):
    METHODS[f"RS_PLF_k{_k}"] = with_top_k(lambda sp: run_swarm(sp, "PLF", update_fn=random_update), _k)
print("Metode terdaftar:", list(METHODS))

# ---------- Smoke test: Adult, RUN PILOT ----------
sp = make_splits("adult", CONFIG["pilot_run"])
out = {m: run_method(m, sp) for m in ["SH", "RS_PLF_k0", "RS_PLF_k1", "RS_PLF_k3"]}
if "res_all" in globals():
    out["RS"], out["RS_PLF"] = res_all["RS"], res_all["RS_PLF"]
else:
    out["RS"], out["RS_PLF"] = run_method("RS", sp), run_method("RS_PLF", sp)

order = ["RS", "RS_PLF", "RS_PLF_k0", "RS_PLF_k1", "RS_PLF_k3", "SH"]
print(pd.DataFrame([{
    "method": m, "evals": out[m]["n_evals"],
    "search_s": round(out[m]["search_time"], 2), "total_s": round(out[m]["total_time"], 2),
    "cost_1e6": round(out[m]["cost_units"] / 1e6, 2),
    "test_f1": round(out[m]["test"]["f1"], 4), "roc_auc": round(out[m]["test"]["roc_auc"], 4),
    "theta": out[m]["theta"],
} for m in order]).to_string(index=False))
print("\nCatatan: val_f1 varian k0 tidak sebanding (diukur pada fidelitas rendah), jadi tidak ditampilkan.")


# In[9]:


# ============================================================
# CELL 6 — Eksperimen penuh: run-major, hasil disimpan per metode (bisa dilanjutkan)
# ============================================================
RESULTS_CSV = RESULTS_DIR / "results_long.csv"
HIST_DIR = RESULTS_DIR / "histories"
HIST_DIR.mkdir(exist_ok=True)

ALL_METHODS = ["VANILLA", "RS", "RS_PLF", "DSA", "DSA_PLF", "SH"]
ABLATION_METHODS = ["RS_PLF_k0", "RS_PLF_k1", "RS_PLF_k3"]

def load_done():
    if RESULTS_CSV.exists():
        d = pd.read_csv(RESULTS_CSV, usecols=["dataset", "run", "method"])
        return {(a, int(b), c) for a, b, c in d.itertuples(index=False, name=None)}
    return set()

def to_row(name, run, m, r, sp):
    row = {"dataset": name, "run": run, "method": m, "seed": sp["seed"],
           "evals": r["n_evals"], "n_promote": r["n_promote"],
           "search_time": r["search_time"], "final_fit_time": r["final_fit_time"],
           "total_time": r["total_time"], "cost_units": r["cost_units"],
           "val_f1": r["best_val_f1"]}
    row.update({f"test_{k}": v for k, v in r["test"].items()})
    row.update({f"hp_{k}": v for k, v in r["theta"].items()})
    return row

def append_row(row):
    pd.DataFrame([row]).to_csv(RESULTS_CSV, mode="a",
                               header=not RESULTS_CSV.exists(), index=False)

def run_experiments(runs, datasets, methods=None):
    methods = methods or ALL_METHODS
    done = load_done()
    t_all = time.perf_counter()
    for run in runs:
        for di, name in enumerate(datasets):
            todo = [m for m in methods if (name, run, m) not in done]
            if not todo:
                continue
            sp = make_splits(name, run)
            shift = (run + di) % len(methods)           # putar urutan metode (kurangi bias throttling)
            order = [m for m in methods[shift:] + methods[:shift] if m in todo]
            t_grp = time.perf_counter()
            for m in order:
                r = run_method(m, sp)
                append_row(to_row(name, run, m, r, sp))
                if r["history"] is not None:
                    r["history"].to_csv(HIST_DIR / f"{name}_run{run}_{m}.csv", index=False)
                done.add((name, run, m))
            print(f"[{time.strftime('%H:%M:%S')}] run {run:>2} | {name:>9} selesai "
                  f"{(time.perf_counter() - t_grp)/60:5.1f} menit | "
                  f"total berjalan {(time.perf_counter() - t_all)/60:6.1f} menit")

# ---- UTAMA: semua metode, run 1-10 (run 1 untuk metode lama dilewati; SH dijalankan) ----
run_experiments(CONFIG["final_runs"], CONFIG["datasets"])

# ---- ABLASI top-k: jalankan SETELAH utama selesai (hapus tanda # di bawah) ----
# run_experiments(CONFIG["final_runs"], CONFIG["datasets"], methods=ABLATION_METHODS)

res_df = pd.read_csv(RESULTS_CSV)
print("\nBaris selesai:", len(res_df))
print(res_df.groupby(["dataset", "method"]).size().unstack(fill_value=0))


# In[20]:


# ============================================================
# CELL 6b — Ablasi top-k (jalankan SETELAH Sel 6 utama selesai)
# ============================================================
run_experiments(CONFIG["final_runs"], CONFIG["datasets"], methods=ABLATION_METHODS)

res_df = pd.read_csv(RESULTS_CSV)
print("\nBaris selesai:", len(res_df))
print(res_df.groupby(["dataset", "method"]).size().unstack(fill_value=0))


# In[22]:


print("top_k:", CONFIG["top_k"])            # harus 5
print("RS" in METHODS, "RS_PLF" in METHODS, "load_covertype" in globals(), "_subsample" in globals())   # harus True True True True


# In[52]:


print(sorted(p.name for p in HIST_DIR.glob("*"))[:8])


# In[61]:


# ============================================================
# CELL 6c — Jalankan ulang DSA dan DSA_PLF setelah koreksi mu
# ============================================================
import shutil
OLD = RESULTS_DIR / "_old_dsa_v1"; OLD.mkdir(exist_ok=True)
FLAG = OLD / "results_long_before_dsa_fix.csv"
if not FLAG.exists():                                   # cadangan dan pembersihan hanya SEKALI
    df_all = pd.read_csv(RESULTS_CSV)
    df_all.to_csv(FLAG, index=False)
    is_dsa = df_all.method.isin(["DSA", "DSA_PLF"])
    df_all[~is_dsa].to_csv(RESULTS_CSV, index=False)
    for p in list(HIST_DIR.glob("*")):
        if "DSA" in p.name:
            shutil.move(str(p), str(OLD / p.name))
    print("Baris DSA lama dipindahkan:", int(is_dsa.sum()))
else:
    print("Cadangan sudah ada; melanjutkan (hasil parsial dipertahankan).")
run_experiments(CONFIG["final_runs"], CONFIG["datasets"], methods=["DSA", "DSA_PLF"])


# In[ ]:





# In[24]:


# ============================================================
# CELL 7 — Eksperimen skala: Covertype 10k / 30k / 100k baris (RS vs RS_PLF)
# ============================================================
SCALE_SIZES = [10_000, 100_000]            # 30_000 diambil dari hasil utama (run 1-5)
SCALE_RUNS = [1, 2, 3, 4, 5]
SCALE_METHODS = ["RS", "RS_PLF"]
SCALE_CSV = RESULTS_DIR / "scale_results.csv"

# ---- Siapkan dataset berukuran berbeda (subsampel stratified, seed tetap) ----
Xraw, yraw, _src = load_covertype()
for n in SCALE_SIZES:
    Xs_, ys_ = _subsample(Xraw, yraw, n, CONFIG["master_seed"])
    DATA[f"covertype_{n // 1000}k"] = {
        "X": np.ascontiguousarray(Xs_.to_numpy(dtype=np.float32)),
        "y": ys_.to_numpy(dtype=np.int8),
        "source": "Covertype, uji skala",
    }
del Xraw, yraw
for n in SCALE_SIZES:
    d_ = DATA[f"covertype_{n // 1000}k"]
    print(f"covertype_{n // 1000}k: {len(d_['y'])} baris, {d_['X'].shape[1]} fitur, positif={d_['y'].mean():.3f}")

# ---- Loop (bisa dilanjutkan) ----
def run_scale():
    done = set()
    if SCALE_CSV.exists():
        d = pd.read_csv(SCALE_CSV, usecols=["n_total", "run", "method"])
        done = {(int(a), int(b), c) for a, b, c in d.itertuples(index=False, name=None)}
    t_all = time.perf_counter()
    for run in SCALE_RUNS:
        for n in SCALE_SIZES:
            name = f"covertype_{n // 1000}k"
            todo = [m for m in SCALE_METHODS if (n, run, m) not in done]
            if not todo:
                continue
            sp = make_splits(name, run)
            order = todo if run % 2 == 0 else todo[::-1]       # putar urutan
            t_grp = time.perf_counter()
            for m in order:
                r = run_method(m, sp)
                row = {"n_total": n, "n_train": len(sp["y_tr"]), "run": run, "method": m,
                       "evals": r["n_evals"], "search_time": r["search_time"],
                       "total_time": r["total_time"], "cost_units": r["cost_units"],
                       "val_f1": r["best_val_f1"], "test_f1": r["test"]["f1"]}
                pd.DataFrame([row]).to_csv(SCALE_CSV, mode="a",
                                           header=not SCALE_CSV.exists(), index=False)
                done.add((n, run, m))
            print(f"[{time.strftime('%H:%M:%S')}] run {run} | n={n:>7} selesai "
                  f"{(time.perf_counter() - t_grp)/60:5.1f} menit | "
                  f"total berjalan {(time.perf_counter() - t_all)/60:6.1f} menit")

run_scale()

# ---- Ringkasan: gabungkan dengan titik 30k dari hasil utama ----
main_df = pd.read_csv(RESULTS_CSV)
main30 = (main_df[(main_df.dataset == "covertype") & (main_df.run.isin(SCALE_RUNS))
                  & (main_df.method.isin(SCALE_METHODS))]
          [["run", "method", "evals", "search_time", "total_time", "cost_units", "val_f1", "test_f1"]]
          .assign(n_total=30_000, n_train=19_200))
sc = pd.concat([pd.read_csv(SCALE_CSV), main30], ignore_index=True)

p = sc.pivot_table(index=["n_total", "run"], columns="method",
                   values=["search_time", "cost_units", "test_f1"])
summ = pd.DataFrame({
    "time_saving": 1 - p[("search_time", "RS_PLF")] / p[("search_time", "RS")],
    "cost_saving": 1 - p[("cost_units", "RS_PLF")] / p[("cost_units", "RS")],
    "dF1_PLF_minus_FF": p[("test_f1", "RS_PLF")] - p[("test_f1", "RS")],
    "RS_search_s": p[("search_time", "RS")],
})
print("\nRingkasan per ukuran data (mean dan SD atas 5 run):")
print(summ.groupby("n_total").agg(["mean", "std"]).round(3).to_string())


# In[62]:


# ============================================================
# CELL 8 — Analisis statistik (hasil utama, n = 10 run per dataset)
# ============================================================
import warnings
from scipy import stats
warnings.filterwarnings("ignore")

ANALYSIS_DIR = RESULTS_DIR / "analysis"
ANALYSIS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(RESULTS_CSV)
DATASETS = CONFIG["datasets"]
MAIN = ["VANILLA", "RS", "RS_PLF", "DSA", "DSA_PLF", "SH"]
ABL = ["RS_PLF_k0", "RS_PLF_k1", "RS_PLF_k3"]
TUNED = ["RS", "RS_PLF", "DSA", "DSA_PLF", "SH"]
MARGIN = 0.01        # margin non-inferioritas F1 (ditetapkan sebelum eksperimen utama)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

# ---------- 1. Kelengkapan data ----------
assert not df.duplicated(["dataset", "run", "method"]).any(), "ada baris ganda"
for d in DATASETS:
    for m in MAIN + ABL:
        runs = sorted(df[(df.dataset == d) & (df.method == m)].run)
        assert runs == CONFIG["final_runs"], f"data tidak lengkap: {d} {m} {runs}"
print("1. Kelengkapan OK:", len(df), "baris |", df.method.nunique(), "metode |",
      df.dataset.nunique(), "dataset | run", CONFIG["final_runs"][0], "-", CONFIG["final_runs"][-1])

METRICS = ["test_f1", "test_roc_auc", "test_pr_auc", "test_accuracy",
           "search_time", "total_time", "cost_units"]
W = {k: df.pivot_table(index=["dataset", "run"], columns="method", values=k) for k in METRICS}

# ---------- 2. Tabel ringkasan (mean ± SD) ----------
def ms(x, nd=4, scale=1.0):
    x = x * scale
    return f"{x.mean():.{nd}f} ± {x.std(ddof=1):.{nd}f}"

rows = []
for d in DATASETS:
    for m in MAIN + ABL:
        g = df[(df.dataset == d) & (df.method == m)]
        rows.append({"dataset": d, "method": m, "F1": ms(g.test_f1), "ROC-AUC": ms(g.test_roc_auc),
                     "PR-AUC": ms(g.test_pr_auc), "search_s": ms(g.search_time, 1),
                     "total_s": ms(g.total_time, 1), "cost_1e6": ms(g.cost_units, 1, 1e-6),
                     "median_search_s": round(g.search_time.median(), 1)})
summary = pd.DataFrame(rows)
summary.to_csv(ANALYSIS_DIR / "summary_table.csv", index=False)
print("\n2. Ringkasan metode utama (mean ± SD, 10 run):")
print(summary[summary.method.isin(MAIN)].to_string(index=False))

# ---------- 3. Uji berpasangan ----------
def holm(p):
    p = np.asarray(p, float); m = len(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj

def paired(a, b, metric, d):                      # selisih a - b, dipasangkan per run
    w = W[metric].loc[d]
    x = (w[a] - w[b]).dropna().to_numpy()
    n, mean, sd = len(x), x.mean(), x.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    try:
        p = stats.wilcoxon(x, zero_method="wilcox", alternative="two-sided").pvalue
    except ValueError:
        p = 1.0
    return {"n": n, "mean_diff": mean, "ci_lo": mean - half, "ci_hi": mean + half,
            "wilcoxon_p": p, "dz": mean / sd if sd > 0 else np.nan, "frac_a_ge_b": float((x >= 0).mean())}

QUAL, COST = ["test_f1", "test_roc_auc"], ["search_time", "cost_units"]
FAMILIES = {
    "primary":       ([("RS_PLF", "RS"), ("DSA_PLF", "DSA")],                     QUAL + COST),
    "multifidelity": ([("SH", "RS_PLF"), ("SH", "RS")],                           QUAL + COST),
    "optimizer":     ([("DSA", "RS"), ("DSA_PLF", "RS_PLF")],                     QUAL + COST),
    "tuning":        ([(m, "VANILLA") for m in TUNED],                            QUAL),
}
recs = []
for fam, (pairs, mets) in FAMILIES.items():
    for (a, b) in pairs:
        for met in mets:
            for d in DATASETS:
                recs.append({"family": fam, "dataset": d, "a": a, "b": b, "metric": met, **paired(a, b, met, d)})
tests = pd.DataFrame(recs)
tests["p_holm"] = tests.groupby(["family", "metric"])["wilcoxon_p"].transform(
    lambda s: pd.Series(holm(s.values), index=s.index))
is_f1 = tests.metric == "test_f1"
tests["noninferior"] = np.where(is_f1, tests.ci_lo > -MARGIN, np.nan)
tests["equivalent"] = np.where(is_f1, (tests.ci_lo > -MARGIN) & (tests.ci_hi < MARGIN), np.nan)
tests.to_csv(ANALYSIS_DIR / "paired_tests.csv", index=False)

cols = ["dataset", "a", "b", "mean_diff", "ci_lo", "ci_hi", "wilcoxon_p", "p_holm", "noninferior", "equivalent"]
print(f"\n3a. UTAMA — selisih test F1 (PLF − FF), margin ±{MARGIN}, interval t 95%:")
print(tests[(tests.family == "primary") & is_f1][cols].round(4).to_string(index=False))
print("\n3b. Multi-fidelity — SH vs RS_PLF, selisih test F1:")
print(tests[(tests.family == "multifidelity") & is_f1 & (tests.b == "RS_PLF")][cols].round(4).to_string(index=False))
print("\n3c. Optimizer — DSA vs RS (FF) dan DSA_PLF vs RS_PLF, selisih test F1:")
print(tests[(tests.family == "optimizer") & is_f1][cols].round(4).to_string(index=False))
print("\n3d. Tuning vs Vanilla, selisih test F1:")
print(tests[(tests.family == "tuning") & is_f1][["dataset", "a", "mean_diff", "ci_lo", "ci_hi", "p_holm"]]
      .round(4).to_string(index=False))

# ---------- 4. Persentase penghematan per run ----------
def reduction(a, b, metric, d):                   # 1 - a/b per run
    w = W[metric].loc[d]
    r = (1 - w[a] / w[b]).dropna().to_numpy() * 100
    return {"mean_%": r.mean(), "sd_%": r.std(ddof=1), "median_%": np.median(r), "min_%": r.min(), "max_%": r.max()}

red_pairs = [("RS_PLF", "RS"), ("DSA_PLF", "DSA"), ("SH", "RS"), ("SH", "RS_PLF")]
rrows = [{"dataset": d, "a": a, "b": b, "metric": met, **reduction(a, b, met, d)}
         for (a, b) in red_pairs for met in ["search_time", "total_time", "cost_units"] for d in DATASETS]
reds = pd.DataFrame(rrows)
reds.to_csv(ANALYSIS_DIR / "reductions.csv", index=False)
print("\n4. Penghematan (1 − a/b) per run, dalam %; negatif berarti a lebih mahal daripada b:")
print(reds[reds.metric.isin(["search_time", "cost_units"])].round(1).to_string(index=False))

# ---------- 5. Friedman antar metode tuned (test F1) ----------
print("\n5. Friedman antar 5 metode tuned (test F1, blok = run):")
for d in DATASETS:
    w = W["test_f1"].loc[d][TUNED].dropna()
    stat, p = stats.friedmanchisquare(*[w[m] for m in TUNED])
    ranks = w.rank(axis=1, ascending=False).mean().round(2).to_dict()
    print(f"  {d:>9}: chi2={stat:6.2f}  p={p:.3f}  rata-rata peringkat (1=terbaik): {ranks}")

# ---------- 6. Ablasi top-k (RS_PLF, k = 0,1,3,5) vs RS ----------
k_of = {"RS_PLF_k0": 0, "RS_PLF_k1": 1, "RS_PLF_k3": 3, "RS_PLF": 5}
arows = []
for d in DATASETS:
    for m, k in k_of.items():
        pf = paired(m, "RS", "test_f1", d)
        arows.append({"dataset": d, "k": k, "test_f1": W["test_f1"].loc[d][m].mean(),
                      "dF1_vs_RS": pf["mean_diff"], "ci_lo": pf["ci_lo"], "ci_hi": pf["ci_hi"],
                      "time_saving_%": reduction(m, "RS", "search_time", d)["mean_%"],
                      "cost_saving_%": reduction(m, "RS", "cost_units", d)["mean_%"]})
abl = pd.DataFrame(arows)
abl.to_csv(ANALYSIS_DIR / "ablation_topk.csv", index=False)
print("\n6. Ablasi top-k pada RS_PLF (dibandingkan dengan RS penuh):")
print(abl.round(4).to_string(index=False))

# ---------- 7. Pemeriksaan outlier waktu (log waktu per biaya) ----------
chk = df[df.cost_units > 0].copy()
chk["log_t_per_c"] = np.log(chk.search_time / chk.cost_units)
chk["z"] = chk.groupby(["dataset", "method"]).log_t_per_c.transform(lambda s: (s - s.mean()) / s.std(ddof=1))
out = chk[chk.z.abs() > 2.5][["dataset", "run", "method", "search_time", "cost_units", "z"]]
print("\n7. Baris dengan rasio waktu/biaya ekstrem (|z| > 2.5):", "tidak ada" if out.empty else "")
if not out.empty:
    print(out.round(3).to_string(index=False))

print("\nTersimpan di", ANALYSIS_DIR, ":", sorted(p.name for p in ANALYSIS_DIR.iterdir()))


# In[63]:


# ============================================================
# CELL 9 — Gambar dari data (Fig. 2–5), ekspor PDF vektor + PNG 600 dpi
# ============================================================
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

ANALYSIS_DIR = RESULTS_DIR / "analysis"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)
SHOW_K1 = False   # k=1 memilih model yang sama dengan k=0 (hanya lebih mahal) -> disembunyikan

# Warna: 3 slot pertama palet tervalidasi (aman semua-pasang, CVD) + abu netral
C_BLUE, C_ORANGE, C_AQUA, C_GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, INK2, GRID = "#191919", "#666666", "#e8e8e8"

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,                      # font ter-embed di PDF
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": C_GRAY, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "figure.dpi": 130, "savefig.dpi": 600,
})

DATASETS = CONFIG["datasets"]
DS_LABEL = {"adult": "Adult", "covertype": "Covertype", "higgs": "HIGGS"}
df = pd.read_csv(RESULTS_CSV)

def save_fig(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)

def tci(x):                                   # setengah-lebar interval t 95%
    x = np.asarray(x, float)
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))

def wide(d, metric):
    return df[df.dataset == d].pivot_table(index="run", columns="method", values=metric)

# ---------------- Fig. 2: kualitas vs biaya pencarian ----------------
STY = {                                       # metode: (warna, marker, terisi?, label)
    "RS":      (C_BLUE,   "o", True,  "RS (full fidelity)"),
    "RS_PLF":  (C_BLUE,   "D", False, "RS + PLF"),
    "DSA":     (C_ORANGE, "o", True,  "DSA (full fidelity)"),
    "DSA_PLF": (C_ORANGE, "D", False, "DSA + PLF"),
    "SH":      (C_AQUA,   "s", True,  "Successive Halving"),
}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
for ax, d in zip(axes, DATASETS):
    g = df[df.dataset == d]
    ax.axhline(g[g.method == "VANILLA"].test_f1.mean(), color=C_GRAY, lw=0.9, ls=(0, (4, 3)), zorder=1)
    for m, (c, mk, filled, lab) in STY.items():
        s = g[g.method == m]
        x, y = s.cost_units / 1e6, s.test_f1
        ax.errorbar(x.mean(), y.mean(), xerr=x.std(ddof=1), yerr=y.std(ddof=1), fmt=mk, ms=6,
                    mfc=c if filled else "white", mec=c, mew=1.3, ecolor=c, elinewidth=0.9,
                    capsize=2, zorder=3)
    ax.set_xlim(left=0)
    ax.set_title(DS_LABEL[d])
    ax.set_xlabel("Search cost (10$^6$ cost units)")
axes[0].set_ylabel("Test F1 (mean ± SD, 10 runs)")
handles = [Line2D([], [], marker=mk, ls="", ms=6, mfc=c if filled else "white", mec=c, mew=1.3, label=lab)
           for _, (c, mk, filled, lab) in STY.items()]
handles.append(Line2D([], [], color=C_GRAY, lw=0.9, ls=(0, (4, 3)), label="Vanilla RF (defaults)"))
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.16))
fig.tight_layout()
save_fig(fig, "fig2_quality_vs_cost")

# ---------------- Fig. 3: selisih berpasangan PLF − full fidelity ----------------
PAIRS = [("RS_PLF", "RS", C_BLUE, "RS-PLF\nvs RS"), ("DSA_PLF", "DSA", C_ORANGE, "DSA-PLF\nvs DSA")]
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharey="row")
for j, d in enumerate(DATASETS):
    w_f1, w_t = wide(d, "test_f1"), wide(d, "search_time")
    axes[0, j].axhspan(-0.01, 0.01, color="#f1f1f1", zorder=0)
    for yline in (-0.01, 0.01):
        axes[0, j].axhline(yline, color=C_GRAY, lw=0.7, ls=(0, (3, 3)), zorder=1)
    for r in (0, 1):
        axes[r, j].axhline(0, color=C_GRAY, lw=0.8, zorder=1)
    for i, (a, b, c, lab) in enumerate(PAIRS):
        diff = (w_f1[a] - w_f1[b]).dropna().to_numpy()
        sav = ((1 - w_t[a] / w_t[b]) * 100).dropna().to_numpy()
        for ax, vals in ((axes[0, j], diff), (axes[1, j], sav)):
            jit = np.linspace(-0.12, 0.12, len(vals))
            ax.scatter(i + jit, vals, s=14, color=c, alpha=0.55, edgecolor="none", zorder=2)
            ax.errorbar(i + 0.32, vals.mean(), yerr=tci(vals), fmt="o", ms=5.5, color=c,
                        mec="white", mew=0.8, elinewidth=1.3, capsize=2.5, zorder=4)
    axes[0, j].set_title(DS_LABEL[d])
    for r in (0, 1):
        axes[r, j].set_xticks([0.1, 1.1])
        axes[r, j].set_xticklabels([p[3] for p in PAIRS])
        axes[r, j].set_xlim(-0.5, 1.7)
lo, hi = axes[0, 0].get_ylim()
axes[0, 0].set_ylim(min(lo, -0.014), max(hi, 0.014))
axes[1, 0].set_ylim(0, 100)
axes[0, 0].set_ylabel("ΔF1 (PLF − full fidelity)")
axes[1, 0].set_ylabel("Search-time saving (%)")
axes[0, 0].text(-0.45, 0.0105, "margin ±0.01", fontsize=7, color=INK2, va="bottom")
fig.text(0.5, -0.02, "Small dots: individual runs (n = 10). Large dot: mean with 95% t-interval.",
         ha="center", fontsize=7, color=INK2)
fig.tight_layout()
save_fig(fig, "fig3_paired_differences")

# ---------------- Fig. 4: penghematan vs ukuran data (Covertype) ----------------
sc = pd.read_csv(RESULTS_DIR / "scale_results.csv")
def sav_arrays(g):
    wt = g.pivot_table(index="run", columns="method", values="search_time")
    wc = g.pivot_table(index="run", columns="method", values="cost_units")
    return ((1 - wt["RS_PLF"] / wt["RS"]) * 100).dropna().to_numpy(), \
           ((1 - wc["RS_PLF"] / wc["RS"]) * 100).dropna().to_numpy()
pts = []
for n_tr, g in sc.groupby("n_train"):
    t, c = sav_arrays(g); pts.append((int(n_tr), t, c))
g30 = df[(df.dataset == "covertype") & (df.run <= 5) & (df.method.isin(["RS", "RS_PLF"]))]
n30 = int(CONFIG["max_rows"] * (1 - CONFIG["test_size"]) * (1 - CONFIG["val_size"]))
t30, c30 = sav_arrays(g30); pts.append((n30, t30, c30))
pts.sort(key=lambda p: p[0])
xs = np.array([p[0] for p in pts])

fig, ax = plt.subplots(figsize=(3.5, 2.7))
for k, (col, mk, lab, ls) in enumerate([(C_BLUE, "o", "Search time", "-"), (C_GRAY, "s", "Cost units", "-")]):
    vals = [p[1 + k] for p in pts]
    m = np.array([v.mean() for v in vals]); sd = np.array([v.std(ddof=1) for v in vals])
    ax.errorbar(xs, m, yerr=sd, color=col, marker=mk, ms=5, lw=1.4, elinewidth=0.9, capsize=2.5,
                mec="white", mew=0.7, label=lab, zorder=3)
ax.set_xscale("log")
ax.set_xticks(xs)
ax.set_xticklabels([f"{x/1000:.1f}k" for x in xs])
ax.minorticks_off()
ax.set_ylim(0, 100)
ax.set_xlabel("Training rows (Covertype)")
ax.set_ylabel("Saving of RS + PLF vs RS (%)")
ax.legend(frameon=False, loc="lower right")
ax.text(0.02, 0.03, "mean ± SD, 5 runs", transform=ax.transAxes, fontsize=7, color=INK2)
save_fig(fig, "fig4_saving_vs_data_size")

# ---------------- Fig. 5: ablasi promosi top-k ----------------
ab = pd.read_csv(ANALYSIS_DIR / "ablation_topk.csv")
ks = [0, 1, 3, 5] if SHOW_K1 else [0, 3, 5]
DS_STY = {"adult": (C_BLUE, "o"), "covertype": (C_ORANGE, "s"), "higgs": (C_AQUA, "^")}
offs = {"adult": -0.12, "covertype": 0.0, "higgs": 0.12}
fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 2.8))
axa.axhspan(-0.01, 0.01, color="#f1f1f1", zorder=0)
axa.axhline(0, color=C_GRAY, lw=0.8, zorder=1)
for d in DATASETS:
    c, mk = DS_STY[d]
    s = ab[ab.dataset == d].set_index("k").loc[ks]
    x = np.arange(len(ks)) + offs[d]
    axa.errorbar(x, s.dF1_vs_RS, yerr=[s.dF1_vs_RS - s.ci_lo, s.ci_hi - s.dF1_vs_RS], fmt=mk + "-",
                 color=c, ms=5, lw=0.9, elinewidth=1.1, capsize=2.5, mec="white", mew=0.7,
                 label=DS_LABEL[d], zorder=3)
    axb.plot(x, s["cost_saving_%"], mk + "-", color=c, ms=5, lw=1.2,
             mec="white", mew=0.7, label=DS_LABEL[d], zorder=3)
for ax in (axa, axb):
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([f"k = {k}" for k in ks])
    ax.set_xlim(-0.5, len(ks) - 0.5)
    ax.set_xlabel("Candidates promoted to full fidelity")
axa.set_ylabel("ΔF1 vs RS (mean, 95% t-interval)")
axa.text(-0.45, 0.0105, "margin ±0.01", fontsize=7, color=INK2, va="bottom")
axb.set_ylabel("Cost saving vs RS (%)")
lo, hi = axa.get_ylim()
axa.set_ylim(min(lo, -0.012), max(hi, 0.012))
vmin, vmax = ab[ab.k.isin(ks)]["cost_saving_%"].agg(["min", "max"])
axb.set_ylim(np.floor(vmin - 4), np.ceil(vmax + 2))
axb.legend(frameon=False, loc="lower left")
fig.tight_layout()
save_fig(fig, "fig5_topk_ablation")

print("Tersimpan di", FIG_DIR, ":", sorted(p.name for p in FIG_DIR.iterdir()))


# In[73]:


# ============================================================
# CELL 10 — Fig. 1 (skema metode) + Graphical abstract
# ============================================================
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

ANALYSIS_DIR = RESULTS_DIR / "analysis"
FIG_DIR = RESULTS_DIR / "figures"; FIG_DIR.mkdir(exist_ok=True)

C_BLUE, C_ORANGE, C_GRAY = "#257de0", "#f47230", "#8a8a8a"
INK, INK2 = "#191919", "#666666"
mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "text.color": INK, "axes.edgecolor": C_GRAY, "savefig.dpi": 600,
})

# ---- parameter skema, semuanya dari CONFIG ----
T, N, K = CONFIG["max_iter"], CONFIG["pop_size"], CONFIG["top_k"]
S0, S1 = CONFIG["s_min"], CONFIG["s_max"]
frac = [S0 + (S1 - S0) * t / (T - 1) for t in range(T)]
ff_cost = N * T                                  # satuan: 1 fit pada data penuh
plf_cost = N * sum(frac) + K
plf_share = 100 * plf_cost / ff_cost             # biaya teoretis (hanya suku ukuran data)

def draw_bars(ax, base, scale, x0=0, width=0.7, fracs=None, color=C_BLUE, hollow=False):
    for i, h in enumerate(fracs):
        ax.add_patch(Rectangle((x0 + i - width / 2, base), width, h * scale,
                               facecolor="white" if hollow else color, edgecolor=color, lw=1.2))

# ---------------- Fig. 1: skema FF vs PLF + top-k ----------------
fig = plt.figure(figsize=(7.2, 3.6))
gs = fig.add_gridspec(1, 2, width_ratios=[T, T + K + 1.5], wspace=0.08)
axa, axb = fig.add_subplot(gs[0]), fig.add_subplot(gs[1], sharey=axa)

draw_bars(axa, 0, 1.0, fracs=[1.0] * T, color=C_BLUE)
axa.set_xlim(-0.8, T - 0.2)
axa.set_title("(a) Full-fidelity search", fontsize=9, loc="left")
axa.text(0.02, 0.97, f"{N} candidates per iteration,\neach fitted on 100% of the training set",
         transform=axa.transAxes, fontsize=7.5, color=INK2, va="top")

draw_bars(axb, 0, 1.0, fracs=frac, color=C_ORANGE)
draw_bars(axb, 0, 1.0, x0=T + 1, fracs=[1.0] * K, color=C_ORANGE, hollow=True)
axb.set_xlim(-0.8, T + K + 1.8)
axb.set_title("(b) Progressive low-fidelity (PLF) search with top-k promotion", fontsize=9, loc="left")
axb.text(0.02, 0.97, f"fresh stratified subset in each iteration, {S0:.0%} → {S1:.0%} of the training set",
         transform=axb.transAxes, fontsize=7.5, color=INK2, va="top")
axb.text(T + 1 + (K - 1) / 2, 1.04, f"top-{K} candidates re-evaluated\non the full training set",
         fontsize=7.5, ha="center", va="bottom", color=INK)
axb.text(0.0, 0.55, f"≈ {plf_share:.0f}% of the full-fidelity\ntraining-data cost", fontsize=8, va="bottom", color=INK)

for ax in (axa, axb):
    ax.set_ylim(0, 1.5)
    ax.set_xticks([])
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_bounds(0, 1.0)
axa.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); axa.set_yticklabels(["0", "25", "50", "75", "100"], fontsize=7.5)
axb.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); axb.set_yticklabels([])
axb.tick_params(labelleft=False)
axa.set_ylabel("Training data used per fit (%)", fontsize=8)
axa.text((T - 1) / 2, -0.05, "Search iterations →", ha="center", va="top", fontsize=8)
axb.text((T - 1) / 2, -0.05, "Search iterations →", ha="center", va="top", fontsize=8)
axb.text(T + 1 + (K - 1) / 2, -0.05, "Promotion", ha="center", va="top", fontsize=8)
fig.text(0.5, -0.03, "In both panels the fitness is the F1-score on one fixed validation set; "
         "the test set is used once, for the final model.", ha="center", fontsize=7, color=INK2)
for ext in ("pdf", "png"):
    fig.savefig(FIG_DIR / f"fig1_scheme.{ext}", bbox_inches="tight", facecolor="white")
plt.show(); plt.close(fig)

# ---------------- Graphical abstract ----------------
red = pd.read_csv(ANALYSIS_DIR / "reductions.csv")
pt = pd.read_csv(ANALYSIS_DIR / "paired_tests.csv")
sel = (red.a == "RS_PLF") & (red.b == "RS")
cost_r = red[sel & (red.metric == "cost_units")]["mean_%"]
time_r = red[sel & (red.metric == "search_time")]["mean_%"]
q = pt[(pt.family == "primary") & (pt.a == "RS_PLF") & (pt.b == "RS") & (pt.metric == "test_f1")]
all_eq = bool((q.equivalent == 1).all())
big1 = f"{cost_r.min():.0f}–{cost_r.max():.0f}% less"
sub1 = f"search cost (wall time {time_r.min():.0f}–{time_r.max():.0f}% less)"
if all_eq:
    big2, sub2_line = "ΔF1 within ±0.01", "on all 3 datasets, 10 paired runs"
else:
    big2 = f"ΔF1 {q.mean_diff.min():+.3f} to {q.mean_diff.max():+.3f}"
    sub2_line = "paired, 10 runs (equivalence not met everywhere)"
print("Graphical abstract:", big1, "|", sub1, "|", big2, "|", sub2_line)

GA = plt.figure(figsize=(10.4, 4.0), facecolor="white")
GA.text(0.5, 0.92, "Progressive low-fidelity evaluation for Random Forest tuning",
        ha="center", va="center", fontsize=18, fontweight="bold")
ax = GA.add_axes([0.04, 0.08, 0.52, 0.72]); ax.axis("off")
ax.set_xlim(-1.2, T + K + 2); ax.set_ylim(0, 3.1)
ax.text(-1.0, 2.80, "Full fidelity: every candidate on 100% of the data", fontsize=14, color=INK)
draw_bars(ax, 1.75, 0.85, fracs=[1.0] * T, color=C_BLUE)
ax.text(-1.0, 1.28, f"Progressive: {S0:.0%} → {S1:.0%} subsets, then top-{K} promotion", fontsize=14, color=INK)
draw_bars(ax, 0.1, 0.85, fracs=frac, color=C_ORANGE)
draw_bars(ax, 0.1, 0.85, x0=T + 1, fracs=[1.0] * K, color=C_ORANGE, hollow=True)

GA.text(0.60, 0.80, "Random search:", fontsize=14, color=INK2, va="center")
GA.text(0.60, 0.73, "progressive vs full fidelity", fontsize=14, color=INK2, va="center")
GA.text(0.60, 0.61, big1, fontsize=34, fontweight="bold", color=C_ORANGE, va="center")
GA.text(0.60, 0.49, sub1, fontsize=14, color=INK, va="center")
GA.text(0.60, 0.36, big2, fontsize=22, fontweight="bold", color=INK, va="center")
GA.text(0.60, 0.26, sub2_line, fontsize=14, color=INK, va="center")
GA.text(0.60, 0.15, "Adult · Covertype · HIGGS", fontsize=14, color=INK2, va="center")
for ext, kw in (("pdf", {}), ("png", {"dpi": 300}), ("tiff", {"dpi": 300, "pil_kwargs": {"compression": "tiff_lzw"}})):
    GA.savefig(FIG_DIR / f"graphical_abstract.{ext}", facecolor="white", **kw)
plt.show(); plt.close(GA)

w, h = Image.open(FIG_DIR / "graphical_abstract.png").size
print("Graphical abstract:", w, "x", h, "px (syarat minimal 1328 x 531):", "OK" if w >= 1328 and h >= 531 else "KURANG")
print("Biaya teoretis PLF:", f"{plf_share:.1f}% dari full fidelity")
print("File:", sorted(p.name for p in FIG_DIR.iterdir() if "fig1" in p.name or "abstract" in p.name))


# In[75]:


# ============================================================
# CELL 11 — Tabel 1–3 → results/tables/tables.docx (+ CSV)
# ============================================================
import numpy as np, pandas as pd
from docx import Document
from docx.shared import Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ANALYSIS_DIR = RESULTS_DIR / "analysis"
TAB_DIR = RESULTS_DIR / "tables"; TAB_DIR.mkdir(exist_ok=True)
DATASETS = CONFIG["datasets"]
DS_LABEL = {"adult": "Adult", "covertype": "Covertype", "higgs": "HIGGS"}
M_LABEL = {"VANILLA": "Vanilla RF", "RS": "RS", "RS_PLF": "RS + PLF",
           "DSA": "DSA", "DSA_PLF": "DSA + PLF", "SH": "SH"}

# ---------- Tabel 1: dataset ----------
t1 = pd.read_csv(RESULTS_DIR / "dataset_summary.csv")
n = t1["rows_used"].astype(int)
n_te = (n * CONFIG["test_size"]).round().astype(int)
n_rest = n - n_te
n_va = (n_rest * CONFIG["val_size"]).round().astype(int)
t1["Train / Val / Test"] = (n_rest - n_va).astype(str) + " / " + n_va.astype(str) + " / " + n_te.astype(str)
t1 = t1.rename(columns={"dataset": "Dataset", "source": "Source", "rows_raw": "Raw rows", "rows_used": "Rows used",
                        "features": "Features", "n_class0": "Class 0", "n_class1": "Class 1",
                        "positive_rate": "Positive rate"})
t1["Dataset"] = t1["Dataset"].map(DS_LABEL)
SRC = {"Adult": "OpenML 'adult' v2 [7]",
       "Covertype": "scikit-learn fetch_covtype [8]; binarized: class 2 vs. rest",
       "HIGGS": "OpenML ID 23512 [9]"}
t1["Source"] = t1["Dataset"].map(SRC)

# ---------- Tabel 2: pengaturan eksperimen ----------
rows2 = []
for name in HP_NAMES:
    lo, hi = BOUNDS[name]
    kind = "integer" if name in HP_INT else "continuous (fraction of features)"
    rows2.append(["Search space", name, f"{lo} – {hi}, {kind}"])
N, T, K = CONFIG["pop_size"], CONFIG["max_iter"], CONFIG["top_k"]
sh_rungs = [64 >> i for i in range(4)]; sh_fracs = [0.1, 0.2, 0.4, 0.8]
rows2 += [
    ["Random search (RS)", "Candidates × iterations", f"{N} × {T} = {N*T} full-fidelity evaluations"],
    ["PLF", "Training fraction", f"{CONFIG['s_min']:.2f} → {CONFIG['s_max']:.2f}, linear in iteration; fresh stratified subset per iteration"],
    ["PLF", "Top-k promotion", f"k = {K} (+{K} full-fidelity evaluations)"],
    ["DSA", "Parameters", f"P = {CONFIG['dsa_P']}, FP = {CONFIG['dsa_FP']}, population {N}, {CONFIG['dsa_iter']} iterations "
                          f"({N + 2*N*CONFIG['dsa_iter']} evaluations)"],
    ["Successive halving (SH)", "Rungs", f"η = 2, candidates {sh_rungs}, training fractions {sh_fracs} ({sum(sh_rungs)} evaluations)"],
    ["Protocol", "Fitness", "F1-score (positive class) on one fixed validation set"],
    ["Protocol", "Data split", f"test {CONFIG['test_size']:.0%}; validation {CONFIG['val_size']:.0%} of the remainder; stratified"],
    ["Protocol", "Replication", f"{len(CONFIG['final_runs'])} runs (seeds derived from master seed {CONFIG['master_seed']}), paired across methods"],
    ["Protocol", "Row cap", f"{CONFIG['max_rows']:,} rows per dataset (stratified subsample)"],
]
t2 = pd.DataFrame(rows2, columns=["Component", "Parameter", "Value"])

# ---------- Tabel 3: hasil utama ----------
summ = pd.read_csv(ANALYSIS_DIR / "summary_table.csv")
tests = pd.read_csv(ANALYSIS_DIR / "paired_tests.csv")
reds = pd.read_csv(ANALYSIS_DIR / "reductions.csv")
PARTNER = {"RS_PLF": "RS", "DSA_PLF": "DSA", "SH": "RS"}
rows3 = []
for d in DATASETS:
    for m in ["VANILLA", "RS", "RS_PLF", "DSA", "DSA_PLF", "SH"]:
        r = summ[(summ.dataset == d) & (summ.method == m)].iloc[0]
        dF1 = sav = "–"
        if m in PARTNER:
            b = PARTNER[m]
            t = tests[(tests.dataset == d) & (tests.a == m) & (tests.b == b) & (tests.metric == "test_f1")
                      & (tests.family.isin(["primary", "multifidelity"]))].iloc[0]
            dF1 = f"{t.mean_diff:+.4f} [{t.ci_lo:+.4f}, {t.ci_hi:+.4f}]"
            dF1 = dF1.replace("-0.0000", "0.0000")
            s = reds[(reds.dataset == d) & (reds.a == m) & (reds.b == b) & (reds.metric == "cost_units")].iloc[0]
            sav = f"{s['mean_%']:.1f} ± {s['sd_%']:.1f}"
        rows3.append([DS_LABEL[d] if m == "VANILLA" else "", M_LABEL[m], r["F1"], r["ROC-AUC"],
                      r["search_s"], r["cost_1e6"], dF1, sav])
t3 = pd.DataFrame(rows3, columns=["Dataset", "Method", "Test F1", "Test ROC-AUC", "Search time (s)",
                                  "Search cost (10^6 units)", "ΔF1 vs RS or DSA [95% CI]", "Cost saving (%)"])
for c in ["Search time (s)", "Search cost (10^6 units)"]:
    t3.loc[t3.Method == "Vanilla RF", c] = "–"

OUT = {"table1_datasets": t1, "table2_settings": t2, "table3_results": t3}
for nm, tb in OUT.items():
    tb.to_csv(TAB_DIR / f"{nm}.csv", index=False)

# ---------- tulis .docx: hanya garis horizontal ----------
def _edge(cell, edge, sz):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tcPr.append(b)
    el = OxmlElement(f"w:{edge}")
    for k, v in (("val", "single"), ("sz", str(sz)), ("space", "0"), ("color", "000000")):
        el.set(qn(f"w:{k}"), v)
    b.append(el)

def add_table(doc, df, caption, rule_after=(), font_pt=9):
    cap = doc.add_paragraph(); run = cap.add_run(caption); run.font.size = Pt(font_pt + 1)
    tbl = doc.add_table(rows=len(df) + 1, cols=len(df.columns))
    for j, c in enumerate(df.columns):
        cell = tbl.cell(0, j); cell.text = ""
        r = cell.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(font_pt)
        _edge(cell, "top", 12); _edge(cell, "bottom", 6)
    for i, row in enumerate(df.itertuples(index=False), start=1):
        for j, v in enumerate(row):
            cell = tbl.cell(i, j); cell.text = ""
            r = cell.paragraphs[0].add_run("" if pd.isna(v) else str(v)); r.font.size = Pt(font_pt)
            if i == len(df): _edge(cell, "bottom", 12)
            elif (i - 1) in rule_after: _edge(cell, "bottom", 4)
    doc.add_paragraph()

doc = Document()
add_table(doc, t1, "Table 1. [DRAFT] Datasets used for validation.")
add_table(doc, t2, "Table 2. [DRAFT] Experimental settings.")
add_table(doc, t3, "Table 3. [DRAFT] Test performance and search cost (mean ± SD over 10 paired runs). "
                   "ΔF1 and cost saving are relative to the full-fidelity counterpart (SH: relative to RS).",
          rule_after={5, 11})
doc.save(TAB_DIR / "tables.docx")
print("Dibuat oleh sel ini:", [f"{k}.csv" for k in OUT] + ["tables.docx"])
print(t1.to_string(index=False))
print(t3.to_string(index=False))


# In[77]:


# ============================================================
# CELL 12 — Paket reproduksibilitas → repro_package/ + repro_package.zip
# ============================================================
import sys, platform, shutil, hashlib, zipfile, subprocess, json
from importlib import metadata
from pathlib import Path

NOTEBOOK = "rf_low_fidelity.ipynb"      # <-- GANTI: nama file notebook-mu (di folder kerja ini)
PKG = Path("repro_package")
if PKG.exists():
    shutil.rmtree(PKG)
for sub in ("code", "results", "figures", "tables"):
    (PKG / sub).mkdir(parents=True)

# 1. requirements dari environment yang benar-benar dipakai
lines = []
for name in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "python-docx", "Pillow"]:
    try:
        lines.append(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        print("  (tidak terpasang, dilewati):", name)
(PKG / "requirements.txt").write_text("\n".join(lines) + "\n")
py_ver = sys.version.split()[0]

# 2. notebook → .py (+ salinan .ipynb)
nb = Path(NOTEBOOK)
if nb.exists():
    shutil.copy(nb, PKG / "code" / nb.name)
    r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "script", str(nb),
                        "--output-dir", str(PKG / "code")], capture_output=True, text=True)
    print("nbconvert:", "OK" if r.returncode == 0 else r.stderr[-300:])
else:
    print("PERINGATAN: notebook", NOTEBOOK, "tidak ditemukan; ganti NOTEBOOK lalu jalankan ulang.")

# 3. hasil (daftar putih; file lama di results/tables TIDAK ikut)
def cp(src, dst):
    src = Path(src)
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
    else:
        print("  tidak ada:", src)
for f in ["results_long.csv", "scale_results.csv", "dataset_summary.csv", "config.json"]:
    cp(RESULTS_DIR / f, PKG / "results" / f)
for f in (RESULTS_DIR / "analysis").glob("*.csv"):
    cp(f, PKG / "results" / "analysis" / f.name)
if (RESULTS_DIR / "histories").exists():
    shutil.copytree(RESULTS_DIR / "histories", PKG / "results" / "histories")
for f in (RESULTS_DIR / "figures").glob("*"):
    cp(f, PKG / "figures" / f.name)
for f in ["table1_datasets.csv", "table2_settings.csv", "table3_results.csv", "tables.docx"]:
    cp(RESULTS_DIR / "tables" / f, PKG / "tables" / f)

# 4. README
cfg = json.loads((RESULTS_DIR / "config.json").read_text()) if (RESULTS_DIR / "config.json").exists() else {}
readme = f"""# Progressive low-fidelity evaluation for Random Forest hyperparameter tuning — code and data

Repository: [INSERT GITHUB/ZENODO URL]   License: [INSERT LICENSE]   Archived version (DOI): [INSERT DOI]

## Environment used for the reported results
- Python {py_ver}, {platform.platform()}, {platform.machine()}
- Packages: see `requirements.txt`
- Master seed: {CONFIG['master_seed']}; final runs: {CONFIG['final_runs'][0]}–{CONFIG['final_runs'][-1]} (run {CONFIG['pilot_run']} was a pilot used only to set the search space)
- Approximate total run time on the authors' laptop: [INSERT HOURS]

## Datasets (not redistributed; downloaded at run time)
- Adult: [INSERT SOURCE URL / DOI from the dataset page]
- Covertype: [INSERT SOURCE URL / DOI from the dataset page]
- HIGGS (OpenML subset actually used): [INSERT OpenML ID, URL, DOI from the dataset page]
Rows are capped at {CONFIG['max_rows']:,} per dataset by a stratified subsample with a fixed seed.

## How to reproduce
1. `pip install -r requirements.txt`
2. Run the notebook cells in this order: 1, 2, 3, 4, 5, 4B, 5b, 6, 6b, 7 (experiments; results are saved per method and
   the run loop resumes where it stopped), then 8 (statistics), 9 (figures), 10 (scheme / graphical abstract), 11 (tables).
3. To redo only the analysis from the shipped CSV files: run cell 1, set `RESULTS_CSV = RESULTS_DIR / "results_long.csv"`, then cells 8–11.

## Contents
- `code/` notebook and script; `results/` raw per-run results, convergence histories, analysis tables;
  `figures/` manuscript figures; `tables/` manuscript tables.
- `MANIFEST.sha256` SHA-256 checksums of every file.

## Notes
- Wall-clock times depend on hardware and thermal state; `cost_units` is the machine-independent cost proxy.
- Seeds, splits and search spaces are fixed in `results/config.json` and the notebook configuration cell.
"""
(PKG / "README.md").write_text(readme)

# 5. checksum + zip
files = sorted(p for p in PKG.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256")
with open(PKG / "MANIFEST.sha256", "w") as fh:
    for p in files:
        fh.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(PKG)}\n")
with zipfile.ZipFile("repro_package.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(PKG.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(PKG.parent))
size_mb = Path("repro_package.zip").stat().st_size / 1e6
print(f"{len(files)} file | repro_package.zip = {size_mb:.1f} MB")
print("Isi README yang masih [INSERT ...]:", readme.count("[INSERT"), "tempat — isi sebelum diunggah.")


# In[79]:


# Cell 13: Table 4 (paired comparisons), computed from results_long.csv
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

res_dir = Path(globals().get("RESULTS_DIR", "results"))
df = pd.read_csv(res_dir / "results_long.csv")

def pick(*names):
    for n in names:
        if n in df.columns:
            return n
    raise KeyError(f"None of {names} found. Columns: {list(df.columns)}")

F1   = pick("test_f1", "f1", "f1_test", "F1")
COST = pick("cost_units", "cost")
TIME = pick("search_time", "search_time_s", "search_seconds")
DS, M, RUN = pick("dataset"), pick("method"), pick("run", "run_id")

pairs = [("RS_PLF", "RS"), ("DSA_PLF", "DSA"), ("SH", "RS_PLF")]
have = set(df[M])
assert {m for p in pairs for m in p} <= have, f"Method names in file: {sorted(have)}"
names = {"adult": "Adult", "covertype": "Covertype", "higgs": "HIGGS"}

rows = []
for a, b in pairs:
    for ds in df[DS].unique():
        x = df[(df[DS] == ds) & (df[M] == a)].set_index(RUN).sort_index()
        y = df[(df[DS] == ds) & (df[M] == b)].set_index(RUN).sort_index()
        assert len(x) == 10 and x.index.equals(y.index), (a, b, ds, len(x), len(y))
        d = x[F1] - y[F1]
        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        lo, hi = d.mean() - half, d.mean() + half
        fmt = lambda v: f"{v:.4f}".replace("-0.0000", "0.0000").replace("-", "\u2212")
        sav = lambda c: f"{(100 * (1 - x[c] / y[c])).mean():.1f}".replace("-", "\u2212")
        rows.append([f"{a} vs {b}".replace("_", "-"), names.get(str(ds).lower(), str(ds)),
                     fmt(d.mean()), f"[{fmt(lo)}, {fmt(hi)}]",
                     "Yes" if (lo > -0.01 and hi < 0.01) else "No", sav(COST), sav(TIME)])

head = ["Comparison (A vs B)", "Dataset", "\u0394F1", "95% CI",
        "Within \u00b10.01", "Cost saving (%)", "Time saving (%)"]
table4 = pd.DataFrame(rows, columns=head)
print(table4.to_string(index=False))

def rule(cell, side):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tcPr.append(b)
    e = OxmlElement(f"w:{side}")
    e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "8"); e.set(qn("w:color"), "000000")
    b.append(e)

doc = Document()
t = doc.add_table(rows=len(rows) + 1, cols=len(head))
for i, r in enumerate([head] + rows):
    for j, v in enumerate(r):
        c = t.cell(i, j); c.text = v
        for run in c.paragraphs[0].runs:
            run.font.size = Pt(9); run.bold = (i == 0)
for c in t.rows[0].cells:
    rule(c, "top"); rule(c, "bottom")
for c in t.rows[-1].cells:
    rule(c, "bottom")
out = res_dir / "tables"; out.mkdir(parents=True, exist_ok=True)
doc.save(out / "table4.docx")
table4.to_csv(out / "table4_paired.csv", index=False)
print("Saved:", out / "table4.docx")


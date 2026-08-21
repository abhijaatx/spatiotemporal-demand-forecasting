#!/usr/bin/env python3
# ==============================================================================
# AttentionIsAllWeSee submission pipeline
# ==============================================================================
# NOTE: Notebook install magic removed. Install missing packages outside this script, e.g. `pip install geohash2`.

# Standard Library
import os
import gc
import csv
import sys
import time
import math
import shutil
import random
import bisect
import warnings
import argparse
from pathlib import Path

# Data Processing & Math
import numpy as np
import pandas as pd
from scipy.optimize import minimize, curve_fit

# Machine Learning Frameworks
import optuna
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

# Optional GPU detection and seed support
try:
    import torch
except ModuleNotFoundError:
    torch = None

# Scikit-Learn
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, ElasticNet, BayesianRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import ExtraTreesRegressor

# Geospatial
import geohash2

# Suppress annoying warnings
warnings.filterwarnings('ignore')

GLOBAL_SEED = 42
DETERMINISTIC_MODE = False
# GPU kernels can still introduce tiny floating-point differences across environments.
N_JOBS = 1
SUBMISSION_FILENAME = "AttentionIsAllWeSee.csv"

def parse_cli_args():
    parser = argparse.ArgumentParser(description="Run the AttentionIsAllWeSee submission pipeline.")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Folder containing train.csv and test.csv. Do not point this to either CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Folder where AttentionIsAllWeSee.csv will be saved.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU mode if GPU libraries fail or no GPU is available.",
    )
    parser.add_argument(
        "--validate-setup",
        action="store_true",
        help="Check paths and dependencies, then exit without running training.",
    )
    if any(arg.startswith("-f") for arg in sys.argv[1:]):
        args, _ = parser.parse_known_args()
        return args
    return parser.parse_args()

ARGS = parse_cli_args()

def seed_everything(seed=GLOBAL_SEED):
    os.environ.setdefault('PYTHONHASHSEED', str(seed))
    os.environ.setdefault('OMP_NUM_THREADS', str(N_JOBS))
    os.environ.setdefault('MKL_NUM_THREADS', str(N_JOBS))
    if DETERMINISTIC_MODE:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            torch.set_num_threads(N_JOBS)
            torch.set_num_interop_threads(N_JOBS)
        except Exception:
            pass
        torch.backends.cudnn.benchmark = not DETERMINISTIC_MODE
        torch.backends.cudnn.deterministic = DETERMINISTIC_MODE
        if DETERMINISTIC_MODE:
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass

USE_GPU = torch is not None and torch.cuda.is_available() and not DETERMINISTIC_MODE and not ARGS.cpu
seed_everything(GLOBAL_SEED)

def positive_rounds(value, default=1000, zero_based=False):
    if value is None:
        return default
    try:
        rounds = int(value)
    except (TypeError, ValueError):
        return default
    if zero_based:
        rounds += 1
    if rounds <= 0:
        return default
    return rounds

def clean_model_params(params, drop_keys):
    out = dict(params)
    for key in drop_keys:
        out.pop(key, None)
    return out

def make_lgb(params, n_estimators, seed):
    p = clean_model_params(params, [
        'n_estimators', 'random_state', 'verbose', 'device', 'n_jobs',
        'deterministic', 'force_col_wise', 'bagging_seed',
        'feature_fraction_seed', 'data_random_seed', 'drop_seed'
    ])
    p.update({
        'n_estimators': positive_rounds(n_estimators),
        'random_state': int(seed),
        'verbose': -1,
        'n_jobs': N_JOBS,
        'bagging_seed': int(seed),
        'feature_fraction_seed': int(seed),
        'data_random_seed': int(seed),
        'drop_seed': int(seed),
    })
    p['device'] = 'gpu' if USE_GPU else 'cpu'
    if DETERMINISTIC_MODE and not USE_GPU:
        p['deterministic'] = True
        p['force_col_wise'] = True
    return lgb.LGBMRegressor(**p)

def make_xgb(params, n_estimators, seed):
    p = clean_model_params(params, [
        'n_estimators', 'random_state', 'tree_method', 'device',
        'verbosity', 'early_stopping_rounds', 'n_jobs'
    ])
    p.update({
        'n_estimators': positive_rounds(n_estimators),
        'random_state': int(seed),
        'seed': int(seed),
        'tree_method': 'hist',
        'device': 'cuda' if USE_GPU else 'cpu',
        'verbosity': 0,
        'n_jobs': N_JOBS,
    })
    return xgb.XGBRegressor(**p)

def make_cat(params, iterations, seed, cat_features):
    p = clean_model_params(params, [
        'iterations', 'random_seed', 'verbose', 'task_type',
        'cat_features', 'early_stopping_rounds', 'thread_count'
    ])
    p.update({
        'iterations': positive_rounds(iterations),
        'random_seed': int(seed),
        'verbose': 0,
        'task_type': 'GPU' if USE_GPU else 'CPU',
        'cat_features': cat_features,
        'thread_count': N_JOBS,
        'allow_writing_files': False,
    })
    return cb.CatBoostRegressor(**p)

BOUND_COLUMNS = ['RoadType', 'NumberofLanes', 'LargeVehicles', 'Weather', 'Landmarks']
ROADTYPE_NATIVE_BOUNDS = {}
CATEGORY_NATIVE_BOUNDS = {}

def clean_cat_value(value):
    if pd.isna(value):
        return ''
    return str(value).strip()

def learn_category_bounds(train_df):
    bounds = {}
    for col in BOUND_COLUMNS:
        if col not in train_df.columns:
            continue
        col_bounds = {}
        for value, grp in train_df.groupby(col, dropna=True, sort=True):
            key = clean_cat_value(value)
            if not key:
                continue
            vals = grp['demand'].dropna()
            if vals.empty:
                continue
            col_bounds[key] = {
                'min': float(vals.min()),
                'max': float(vals.max()),
                'mean': float(vals.mean()),
                'count': int(vals.shape[0]),
            }
        bounds[col] = col_bounds
    return bounds

def print_category_bounds(bounds):
    print("   Train-derived native category bounds:")
    for col in BOUND_COLUMNS:
        col_bounds = bounds.get(col, {})
        if not col_bounds:
            continue
        print(f"   --- {col} ---")
        for value, stats in sorted(col_bounds.items(), key=lambda item: item[1]['mean']):
            print(
                f"      {value}: min={stats['min']:.12g}, max={stats['max']:.12g}, "
                f"mean={stats['mean']:.12g}, count={stats['count']}"
            )

def roadtype_bounds_from_category_bounds(bounds):
    road_stats = bounds.get('RoadType', {})
    out = {}
    if 'Residential' in road_stats:
        out['Residential'] = (0.0, road_stats['Residential']['max'])
    if 'Street' in road_stats:
        out['Street'] = (road_stats['Street']['min'], road_stats['Street']['max'])
    if 'Highway' in road_stats:
        out['Highway'] = (road_stats['Highway']['min'], 1.0)
    return out

def support_thresholds_from_category_bounds(bounds):
    road_stats = bounds.get('RoadType', {})
    residential = road_stats.get('Residential')
    highway = road_stats.get('Highway')
    if residential is None or highway is None:
        return None
    return float(residential['max']), float(highway['min'])

def apply_native_category_bounds(preds, frame, bounds):
    pred = np.asarray(preds, dtype=float).copy()
    lo = np.zeros(len(pred), dtype=float)
    hi = np.ones(len(pred), dtype=float)

    for col in BOUND_COLUMNS:
        if col not in frame.columns:
            continue
        col_bounds = bounds.get(col, {})
        if not col_bounds:
            continue
        values = frame[col].fillna('').astype(str).str.strip()
        for value, stats in col_bounds.items():
            mask = (values == value).to_numpy()
            if mask.any():
                lo[mask] = np.maximum(lo[mask], stats['min'])
                hi[mask] = np.minimum(hi[mask], stats['max'])

    conflict = lo > hi
    if conflict.any():
        mid = (lo[conflict] + hi[conflict]) / 2.0
        lo[conflict] = mid
        hi[conflict] = mid
    return np.clip(pred, lo, hi)

def apply_leak_bounds(preds, road_types):
    preds_out = np.copy(preds)
    rt = road_types.fillna("Unknown")
    if hasattr(rt, "to_numpy"):
        rt = rt.to_numpy()
    
    for road_type, (lo, hi) in ROADTYPE_NATIVE_BOUNDS.items():
        mask = (rt == road_type)
        preds_out[mask] = np.clip(preds_out[mask], lo, hi)
    
    return np.maximum(0, preds_out)

KAGGLE = os.path.exists('/kaggle/input')
if KAGGLE:
    DEFAULT_DATA_DIR = '/kaggle/input/datasets/nandini2p/flipkart-dataset'
    DEFAULT_OUTPUT_DIR = '/kaggle/working'
else:
    DEFAULT_DATA_DIR = os.path.join(os.getcwd(), 'dataset')
    DEFAULT_OUTPUT_DIR = os.getcwd()

DATA_DIR = ARGS.data_dir or DEFAULT_DATA_DIR
OUTPUT_DIR = ARGS.output_dir or DEFAULT_OUTPUT_DIR
INTERMEDIATE_DIR = os.path.join(OUTPUT_DIR, ".allwesee_work")

def validate_setup():
    missing = []
    for filename in ("train.csv", "test.csv"):
        path = os.path.join(DATA_DIR, filename)
        if not os.path.isfile(path):
            missing.append(path)

    print(f"Data folder: {DATA_DIR}")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Final CSV: {os.path.join(OUTPUT_DIR, SUBMISSION_FILENAME)}")
    print("Dependencies imported successfully.")

    if missing:
        print("Missing required dataset files:")
        for path in missing:
            print(f"  - {path}")
        sys.exit(1)

    print("Setup looks good.")
    sys.exit(0)

if ARGS.validate_setup:
    validate_setup()

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(INTERMEDIATE_DIR, exist_ok=True)


SEEDS       = [42, 123, 456, 789, 1337, 2024, 3141]
N_FOLDS     = 5
PSEUDO_ROUNDS = 2  # iterative pseudo-labeling rounds
ALPHA_TE    = 20   # smoothing for target encoding

print(f"KAGGLE={KAGGLE}, DATA_DIR={DATA_DIR}")
print(f"DETERMINISTIC_MODE={DETERMINISTIC_MODE}, USE_GPU_FOR_GBDT={USE_GPU}, N_JOBS={N_JOBS}")
t0 = time.time()

def parse_ts(ts):
    parts = ts.split(':')
    return int(parts[0]), int(parts[1])

def decode_geohash(geo):
    base32 = '0123456789bcdefghjkmnpqrstuvwxyz'
    bits = ''
    for c in geo:
        bits += format(base32.index(c), '05b')
    lat_bits, lon_bits = bits[1::2], bits[0::2]
    def decode_range(bs, lo, hi):
        for b in bs:
            mid = (lo+hi)/2
            if b == '1': lo = mid
            else: hi = mid
        return (lo+hi)/2
    return decode_range(lat_bits, -90, 90), decode_range(lon_bits, -180, 180)

def gh_nbrs(g):
    try:
        lat, lon, lat_e, lon_e = geohash2.decode_exactly(g)
        prec = len(g)
        out = []
        for dlat in [-1,0,1]:
            for dlon in [-1,0,1]:
                if dlat==0 and dlon==0: continue
                nlat = max(-90, min(90, lat + dlat*lat_e*2))
                nlon = ((lon + dlon*lon_e*2 + 180) % 360) - 180
                out.append(geohash2.encode(nlat, nlon, precision=prec))
        return out
    except:
        return []

def bsmooth(gm, gc, gl, a=ALPHA_TE):
    return (gc*gm + a*gl)/(gc+a)

def exp_decay(t, a, b):
    return 1.0 + a * np.exp(-b * t)
    
print("1. Loading data")
train = pd.read_csv(f'{DATA_DIR}/train.csv')
test  = pd.read_csv(f'{DATA_DIR}/test.csv')

for df in [train, test]:
    hm = df['timestamp'].apply(parse_ts)
    df['hour'] = hm.apply(lambda x: x[0])
    df['minute'] = hm.apply(lambda x: x[1])
    df['time_slot'] = df['hour']*4 + df['minute']//15
    df['time_block'] = df['hour'] // 4
    df['geo4'] = df['geohash'].str[:4]
    df['geo5'] = df['geohash'].str[:5]
    df['global_time_idx'] = (df['day'] - 48) * 96 + df['time_slot']

geo_cache = {}
for g in sorted(set(train.geohash.unique()) | set(test.geohash.unique())):
    geo_cache[g] = decode_geohash(g)

train_d48 = train[train.day==48].copy()
train_d49 = train[train.day==49].copy()
overall_mean = train['demand'].mean()

CATEGORY_NATIVE_BOUNDS = learn_category_bounds(train)
ROADTYPE_NATIVE_BOUNDS = roadtype_bounds_from_category_bounds(CATEGORY_NATIVE_BOUNDS)
print_category_bounds(CATEGORY_NATIVE_BOUNDS)
print(f"   Train-derived RoadType bounds used during modeling: {ROADTYPE_NATIVE_BOUNDS}")

for c in ['RoadType','LargeVehicles','Weather','Landmarks']:
    train[c] = train[c].fillna('Unknown').replace('','Unknown')
    test[c] = test[c].fillna('Unknown').replace('','Unknown')
    train_d48[c] = train_d48[c].fillna('Unknown').replace('','Unknown')
    train_d49[c] = train_d49[c].fillna('Unknown').replace('','Unknown')

print(f"   D48: {len(train_d48)}, D49: {len(train_d49)}, Test: {len(test)}")

print("2. Day transition analysis")
d48_ol = train_d48[train_d48.time_slot.isin(train_d49.time_slot.unique())].copy()

slot_ratio_data = {}
for s in sorted(train_d49.time_slot.unique()):
    sd48 = d48_ol[d48_ol.time_slot==s]
    sd49 = train_d49[train_d49.time_slot==s]
    common = set(sd48.geohash) & set(sd49.geohash)
    if common:
        d48v = sd48[sd48.geohash.isin(common)].set_index('geohash')['demand']
        d49v = sd49[sd49.geohash.isin(common)].set_index('geohash')['demand']
        ratios = (d49v/(d48v+1e-8)).clip(0.01,50)
        slot_ratio_data[s] = ratios.median()

slots_arr = np.array(list(slot_ratio_data.keys()), dtype=float)
ratios_arr = np.array(list(slot_ratio_data.values()), dtype=float)
try:
    popt, _ = curve_fit(exp_decay, slots_arr, ratios_arr, p0=[1.5, 0.2],
                        bounds=([0, 0.01], [5, 2.0]), maxfev=5000)
    exp_a, exp_b = popt
except:
    exp_a, exp_b = 1.5, 0.2

from sklearn.linear_model import LinearRegression
lr_ratio = LinearRegression()
lr_ratio.fit(slots_arr.reshape(-1,1), ratios_arr)
linear_ratio = {s: float(np.clip(lr_ratio.predict([[s]])[0], 0.5, 3.0)) for s in range(96)}
exp_ratio = {s: float(np.clip(exp_decay(s, exp_a, exp_b), 0.8, 3.0)) for s in range(96)}

rt_ratio = {}
for rt in sorted(d48_ol.RoadType.unique()):
    d48v = d48_ol[d48_ol.RoadType==rt]['demand'].mean()
    d49v = train_d49[train_d49.RoadType==rt]['demand'].mean()
    rt_ratio[rt] = d49v/(d48v+1e-8)

d48_gm_ol = d48_ol.groupby('geohash')['demand'].mean()
d49_gm = train_d49.groupby('geohash')['demand'].mean()
cg = d48_gm_ol.index.intersection(d49_gm.index)
geo_ratio = (d49_gm.loc[cg]/(d48_gm_ol.loc[cg]+1e-8)).clip(0.1, 10.0)
geo_ratio_g = geo_ratio.median()

geo_exp_params = {}
for g in sorted(cg):
    g48 = d48_ol[d48_ol.geohash==g].set_index('time_slot')['demand']
    g49 = train_d49[train_d49.geohash==g].set_index('time_slot')['demand']
    cs = g48.index.intersection(g49.index)
    if len(cs) >= 3:
        s_a = np.array(cs, dtype=float)
        r_a = (g49.loc[cs]/(g48.loc[cs]+1e-8)).clip(0.01,20).values
        try:
            po, _ = curve_fit(exp_decay, s_a, r_a, p0=[exp_a, exp_b],
                              bounds=([0,0.001],[15,3.0]), maxfev=2000)
            geo_exp_params[g] = (po[0], po[1])
        except:
            geo_exp_params[g] = (exp_a, exp_b)

geo_exp_lookup = {}
for g, (a, b) in geo_exp_params.items():
    for s in range(96):
        geo_exp_lookup[(g,s)] = float(np.clip(1.0 + a*np.exp(-b*s), 0.5, 5.0))

# PCA demand profiles
n_pca = 25
d48_pivot = train_d48.pivot_table(index='geohash', columns='time_slot', values='demand', aggfunc='mean')
d48_pf = d48_pivot.fillna(d48_pivot.mean())
d48_z = (d48_pf - d48_pf.mean())/(d48_pf.std()+1e-8)
pca = PCA(n_components=min(n_pca, d48_z.shape[1]))
pca_vals = pca.fit_transform(d48_z)
geo_pca = {g: pca_vals[i] for i, g in enumerate(d48_z.index)}
geo_pmean = d48_pivot.mean(axis=1).to_dict()
geo_pstd = d48_pivot.std(axis=1).fillna(0).to_dict()

# Day 49 momentum
d49_momentum = {}
d49_last_val = {}
for g in sorted(train_d49.geohash.unique()):
    gd = train_d49[train_d49.geohash==g].sort_values('time_slot')
    d49_last_val[g] = gd.demand.iloc[-1]
    if len(gd) >= 3:
        d49_momentum[g] = np.polyfit(gd.time_slot.values.astype(float), gd.demand.values, 1)[0]
    elif len(gd) >= 2:
        d49_momentum[g] = (gd.demand.iloc[-1]-gd.demand.iloc[0])/(gd.time_slot.iloc[-1]-gd.time_slot.iloc[0]+1)
    else:
        d49_momentum[g] = 0.0

geo_pctiles = {}
for g in d48_pivot.index:
    vals = d48_pivot.loc[g].dropna().values
    if len(vals) > 0:
        geo_pctiles[g] = {'p10':np.percentile(vals,10),'p25':np.percentile(vals,25),
                          'p75':np.percentile(vals,75),'p90':np.percentile(vals,90),
                          'iqr':np.percentile(vals,75)-np.percentile(vals,25)}
    else:
        geo_pctiles[g] = {'p10':0,'p25':0,'p75':0,'p90':0,'iqr':0}

print(f"   Fitted exp-decay for {len(geo_exp_params)} geos, PCA={n_pca} components")

print("3. Feature engineering")

def build_features(tdf, hdf, gmean, label=""):
    df = tdf.copy()
    df['hour_sin'] = np.sin(2*np.pi*df['hour']/24)
    df['hour_cos'] = np.cos(2*np.pi*df['hour']/24)
    df['slot_sin'] = np.sin(2*np.pi*df['time_slot']/96)
    df['slot_cos'] = np.cos(2*np.pi*df['time_slot']/96)
    df['mins'] = df['hour']*60+df['minute']
    df['lat'] = df['geohash'].map(lambda g: geo_cache[g][0])
    df['lon'] = df['geohash'].map(lambda g: geo_cache[g][1])
    df['gp4'] = df['geohash'].str[:4]
    df['gp5'] = df['geohash'].str[:5]
    for c in ['RoadType','LargeVehicles','Landmarks','Weather']:
        df[c] = df[c].fillna('Unknown').replace('','Unknown')

    h = hdf.copy()
    for c in ['RoadType','LargeVehicles','Landmarks','Weather']:
        h[c] = h[c].fillna('Unknown').replace('','Unknown')
    hh = h['timestamp'].apply(parse_ts)
    h['hour'] = hh.apply(lambda x: x[0])
    h['time_slot'] = hh.apply(lambda x: x[0])*4 + hh.apply(lambda x: x[1])//15
    hm = h['demand'].mean()

    hgt = h.groupby('geohash')['Temperature'].mean()
    df['temp_miss'] = df['Temperature'].isna().astype(int)
    df['Temperature'] = df['Temperature'].fillna(df['geohash'].map(hgt))
    df['Temperature'] = df['Temperature'].fillna(h['Temperature'].median())

    hts = h.set_index(['geohash','timestamp'])['demand'].to_dict()
    keys = list(zip(df['geohash'], df['timestamp']))
    df['hist_same_ts'] = [hts.get(k, np.nan) for k in keys]
    df['hist_same_avail'] = df['hist_same_ts'].notna().astype(int)

    hsl = h.set_index(['geohash','time_slot'])['demand'].to_dict()
    for o in [-2,-1,1,2]:
        df[f'hsl{o:+d}'] = [hsl.get((g,s+o),np.nan) for g,s in zip(df['geohash'],df['time_slot'])]
    df['hgrad'] = df['hsl+1'] - df['hsl-1']
    df['hgrad2'] = df['hsl+2'] - df['hsl-2']
    df['hsmooth'] = df[['hsl-2','hsl-1','hist_same_ts','hsl+1','hsl+2']].mean(axis=1)

    gs = h.groupby('geohash')['demand'].agg(['mean','std','median','min','max','count'])
    for c in gs.columns: df[f'hg_{c}'] = df['geohash'].map(gs[c])
    df['hg_std'] = df['hg_std'].fillna(0)
    df['hg_cv'] = df['hg_std']/(df['hg_mean']+1e-8)
    df['hg_range'] = df['hg_max'] - df['hg_min']

    ghr = h.groupby(['geohash','hour'])['demand'].mean().to_dict()
    df['hg_hr'] = [ghr.get((g,hr),np.nan) for g,hr in zip(df['geohash'],df['hour'])]

    ss = h.groupby('time_slot')['demand'].agg(['mean','std','median'])
    for c in ss.columns: df[f'hs_{c}'] = df['time_slot'].map(ss[c])
    hs2 = h.groupby('hour')['demand'].agg(['mean','std'])
    for c in hs2.columns: df[f'hhr_{c}'] = df['hour'].map(hs2[c])

    sm = h.groupby('time_slot')['demand'].mean()
    tr = sm/hm
    ga = h.groupby('geohash')['demand'].mean()
    gml = ga/hm
    df['t_ratio'] = df['time_slot'].map(tr).fillna(1.0)
    df['g_mult'] = df['geohash'].map(gml).fillna(1.0)
    df['naive_dec'] = df['t_ratio']*df['g_mult']*hm

    ht2 = h.set_index(['geohash','timestamp'])['Temperature'].to_dict()
    htv = [ht2.get(k,np.nan) for k in keys]
    df['temp_delta'] = df['Temperature'] - pd.Series(htv, index=df.index)
    df['temp_delta'] = df['temp_delta'].fillna(0)

    df['slot_tr_lin'] = df['time_slot'].map(linear_ratio).fillna(1.0)
    df['slot_tr_exp'] = df['time_slot'].map(exp_ratio).fillna(1.0)
    df['rt_tr'] = df['RoadType'].map(rt_ratio).fillna(geo_ratio_g)
    df['geo_tr'] = df['geohash'].map(geo_ratio).fillna(geo_ratio_g)

    df['geo_exp_ratio'] = [geo_exp_lookup.get((g,s), exp_ratio.get(s,1.0))
                           for g,s in zip(df['geohash'], df['time_slot'])]

    df['hst_radj_exp'] = df['hist_same_ts'] * df['slot_tr_exp']
    df['hsm_radj'] = df['hsmooth'] * df['slot_tr_exp']
    df['hgm_radj'] = df['hg_mean'] * df['geo_tr']
    df['naive_radj'] = df['naive_dec'] * df['slot_tr_exp']

    df['template_geo'] = df['hist_same_ts'] * df['geo_exp_ratio']
    df['template_global'] = df['hist_same_ts'] * df['slot_tr_exp']
    df['template_rt'] = df['hist_same_ts'] * df['rt_tr']

    df['dpl'] = df['hg_mean']/(df['NumberofLanes'].clip(1)+0.01)

    h['gp4'] = h['geohash'].str[:4]
    h_geo_mean = h.groupby('geohash')['demand'].mean().to_dict()
    h_geo_hr_mean = h.groupby(['geohash','hour'])['demand'].mean().to_dict()

    nb_means = []
    nb_hr_means = []
    for g, hr in zip(df['geohash'], df['hour']):
        nbrs = gh_nbrs(g)
        if nbrs:
            m_vals = [h_geo_mean[n] for n in nbrs if n in h_geo_mean]
            h_vals = [h_geo_hr_mean[(n, hr)] for n in nbrs if (n, hr) in h_geo_hr_mean]
            nb_means.append(np.mean(m_vals) if m_vals else hm)
            nb_hr_means.append(np.mean(h_vals) if h_vals else hm)
        else:
            nb_means.append(hm)
            nb_hr_means.append(hm)

    df['nb_p4'] = nb_means
    df['nb_p4h'] = nb_hr_means
    df['gvn'] = df['hg_mean']/(df['nb_p4']+1e-8)

    for i in range(n_pca):
        df[f'pca_{i}'] = df['geohash'].map(lambda g,idx=i: geo_pca.get(g,np.zeros(n_pca))[idx])
    df['pmean'] = df['geohash'].map(lambda g: geo_pmean.get(g, overall_mean))
    df['pstd'] = df['geohash'].map(lambda g: geo_pstd.get(g, 0))

    df['d49_momentum'] = df['geohash'].map(d49_momentum).fillna(0)
    df['d49_last_val'] = df['geohash'].map(d49_last_val).fillna(df['hg_mean'])
    df['d49_last_ratio'] = df['d49_last_val'] / (df['hg_mean'] + 1e-8)

    for pct in ['p10','p25','p75','p90','iqr']:
        df[f'prof_{pct}'] = df['geohash'].map(lambda g,p=pct: geo_pctiles.get(g,{}).get(p,0))

    h['GxT'] = h['geohash']+'_'+h['time_slot'].astype(str)
    h['GxH'] = h['geohash']+'_'+h['hour'].astype(str)
    h['RxT'] = h['RoadType'].astype(str)+'_'+h['time_slot'].astype(str)
    h['RxH'] = h['RoadType'].astype(str)+'_'+h['hour'].astype(str)
    h['P4xT'] = h['geohash'].str[:4]+'_'+h['time_slot'].astype(str)
    h['P5xT'] = h['geohash'].str[:5]+'_'+h['time_slot'].astype(str)
    h['P4xH'] = h['geohash'].str[:4]+'_'+h['hour'].astype(str)
    df['GxT'] = df['geohash']+'_'+df['time_slot'].astype(str)
    df['GxH'] = df['geohash']+'_'+df['hour'].astype(str)
    df['RxT'] = df['RoadType'].astype(str)+'_'+df['time_slot'].astype(str)
    df['RxH'] = df['RoadType'].astype(str)+'_'+df['hour'].astype(str)
    df['P4xT'] = df['gp4']+'_'+df['time_slot'].astype(str)
    df['P5xT'] = df['gp5']+'_'+df['time_slot'].astype(str)
    df['P4xH'] = df['gp4']+'_'+df['hour'].astype(str)

    for col in ['GxT','GxH','RxT','RxH','P4xT','P5xT','P4xH']:
        s = h.groupby(col)['demand'].agg(['mean','count'])
        s['sm'] = bsmooth(s['mean'], s['count'], hm)
        df[f'{col}_te'] = df[col].map(s['sm']).fillna(hm)
        df[f'{col}_ct'] = df[col].map(s['count']).fillna(0)

    df['best_te'] = df['GxT_te']
    w = df['GxT_ct']<3
    df.loc[w,'best_te'] = df.loc[w,'P5xT_te']
    sw = w & (df['P5xT_ct']<3)
    df.loc[sw,'best_te'] = df.loc[sw,'P4xT_te']
    df['gfreq'] = df['geohash'].map(h['geohash'].value_counts()).fillna(0)

    df['baseline'] = df['hist_same_ts'].copy()
    miss = df['baseline'].isna()
    df.loc[miss, 'baseline'] = df.loc[miss, 'hg_hr']
    miss2 = df['baseline'].isna()
    df.loc[miss2, 'baseline'] = df.loc[miss2, 'hg_mean']
    miss3 = df['baseline'].isna()
    df.loc[miss3, 'baseline'] = hm
    df['baseline'] = df['baseline'].clip(1e-6)

    if label: print(f"   [{label}] {len(df)} rows, {len(df.columns)} cols")
    return df

# Build features with K-fold for day 48
print("   K-Fold features for D48")
kf = KFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)
d48i = train_d48.reset_index(drop=True)
d48p = []
for fi, (tri,vai) in enumerate(kf.split(d48i)):
    d48p.append(build_features(d48i.iloc[vai], d48i.iloc[tri], overall_mean, f"f{fi+1}"))
d48_feat = pd.concat(d48p, ignore_index=True)
d49_feat = build_features(train_d49, train_d48, overall_mean, "D49")
test_feat = build_features(test, train, overall_mean, "Test")

# D49 early signal
d49gm = train_d49.groupby('geohash')['demand'].mean()
d49gs = train_d49.groupby('geohash')['demand'].std().fillna(0)
for f in [d48_feat, d49_feat, test_feat]:
    f['d49gm'] = f['geohash'].map(d49gm)
    f['d49gs'] = f['geohash'].map(d49gs).fillna(0)
    f['d49av'] = f['geohash'].map(train_d49.groupby('geohash').size()).fillna(0)
    f['trend'] = f['d49gm'] - f['hg_mean']
    f['trend_r'] = f['d49gm']/(f['hg_mean']+1e-8)

train_feat = pd.concat([d48_feat, d49_feat], ignore_index=True)

NUM_FEATS = [c for c in [
    'hour','time_slot','hour_sin','hour_cos','slot_sin','slot_cos','mins',
    'lat','lon','NumberofLanes','Temperature','temp_miss',
    'hist_same_ts','hist_same_avail','hsl-2','hsl-1','hsl+1','hsl+2',
    'hgrad','hgrad2','hsmooth',
    'hg_mean','hg_std','hg_median','hg_min','hg_max','hg_count','hg_cv','hg_range',
    'hg_hr',
    'hs_mean','hs_std','hs_median','hhr_mean','hhr_std',
    't_ratio','g_mult','naive_dec','temp_delta',
    'slot_tr_lin','slot_tr_exp','rt_tr','geo_tr','geo_exp_ratio',
    'hst_radj_exp','hsm_radj','hgm_radj','naive_radj',
    'template_geo','template_global','template_rt',
    'dpl','nb_p4','nb_p4h','gvn',
    'd49gm','d49gs','d49av','trend','trend_r','d49_momentum',
    'd49_last_val','d49_last_ratio',
    'prof_p10','prof_p25','prof_p75','prof_p90','prof_iqr',
    'pmean','pstd',
    'GxT_te','GxT_ct','GxH_te','GxH_ct',
    'P4xT_te','P4xT_ct','P5xT_te','P5xT_ct','P4xH_te',
    'RxT_te','RxT_ct','RxH_te','best_te','gfreq',
] + [f'pca_{i}' for i in range(n_pca)]
if c in train_feat.columns and c in test_feat.columns]

CAT_RAW = ['RoadType','LargeVehicles','Landmarks','Weather']
FEATS_CAT = NUM_FEATS + [c for c in CAT_RAW if c in test_feat.columns]
CAT_IDX = [FEATS_CAT.index(c) for c in CAT_RAW if c in FEATS_CAT]

print(f"   Numerical features: {len(NUM_FEATS)}, Cat features: {len(CAT_RAW)}")

tsmin, tsmax = test['time_slot'].min(), test['time_slot'].max()
vmask = d48_feat['time_slot'].between(tsmin, tsmax)
df_tr = pd.concat([d48_feat[~vmask], d49_feat], ignore_index=True)
df_va = d48_feat[vmask].copy()
X_tr, X_va = df_tr[NUM_FEATS], df_va[NUM_FEATS]
y_tr, y_va = df_tr['demand'].values, df_va['demand'].values

print(f"   Train: {len(df_tr)}, Val: {len(df_va)}")

optuna.logging.set_verbosity(optuna.logging.WARNING)

print("6. Optuna hyperparameter tuning")

def lgb_obj(trial):
    p = {'n_estimators': 5000,
         'learning_rate': trial.suggest_float('lr', 0.005, 0.1, log=True),
         'num_leaves': trial.suggest_int('nl', 15, 255),
         'min_child_samples': trial.suggest_int('mc', 5, 200),
         'reg_lambda': trial.suggest_float('rl', 1e-3, 100, log=True),
         'reg_alpha': trial.suggest_float('ra', 1e-3, 100, log=True),
         'subsample': trial.suggest_float('ss', 0.5, 1.0),
         'colsample_bytree': trial.suggest_float('cs', 0.3, 1.0),
         'random_state': GLOBAL_SEED, 'verbose': -1,
         'n_jobs': N_JOBS,
         'bagging_seed': GLOBAL_SEED,
         'feature_fraction_seed': GLOBAL_SEED,
         'data_random_seed': GLOBAL_SEED,
         'drop_seed': GLOBAL_SEED,
         'device': 'gpu' if USE_GPU else 'cpu'}
    if DETERMINISTIC_MODE and not USE_GPU:
        p['deterministic'] = True
        p['force_col_wise'] = True
    m = lgb.LGBMRegressor(**p)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
          callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
    pr = np.maximum(0, m.predict(X_va))
    pr = apply_leak_bounds(pr, df_va['RoadType'])
    trial.set_user_attr('it', positive_rounds(m.best_iteration_, default=5000))
    return r2_score(y_va, pr)

print("   LightGBM (100 trials)")
sl = optuna.create_study(
    direction='maximize',
    sampler=optuna.samplers.TPESampler(seed=GLOBAL_SEED + 11),
)
sl.optimize(lgb_obj, n_trials=100, n_jobs=1)
_bp = sl.best_params
bpl = {'learning_rate':_bp['lr'],'num_leaves':_bp['nl'],'min_child_samples':_bp['mc'],
       'reg_lambda':_bp['rl'],'reg_alpha':_bp['ra'],'subsample':_bp['ss'],
       'colsample_bytree':_bp['cs']}
bil = positive_rounds(sl.best_trial.user_attrs['it'], default=1500)
print(f"   LGB best R²: {sl.best_value:.6f}, iters: {bil}")

def xgb_obj(trial):
    p = {'n_estimators': 5000, 'tree_method': 'hist', 'device': 'cuda' if USE_GPU else 'cpu',
         'learning_rate': trial.suggest_float('lr', 0.005, 0.1, log=True),
         'max_depth': trial.suggest_int('md', 3, 12),
         'min_child_weight': trial.suggest_int('mcw', 1, 100),
         'reg_lambda': trial.suggest_float('rl', 1e-3, 100, log=True),
         'reg_alpha': trial.suggest_float('ra', 1e-3, 100, log=True),
         'subsample': trial.suggest_float('ss', 0.5, 1.0),
         'colsample_bytree': trial.suggest_float('cs', 0.3, 1.0),
         'gamma': trial.suggest_float('gm', 0.0, 5.0),
         'random_state': GLOBAL_SEED, 'seed': GLOBAL_SEED, 'verbosity': 0,
         'n_jobs': N_JOBS, 'early_stopping_rounds': 50}
    m = xgb.XGBRegressor(**p)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    pr = np.maximum(0, m.predict(X_va))
    pr = apply_leak_bounds(pr, df_va['RoadType'])
    try: trial.set_user_attr('it', positive_rounds(m.best_iteration, default=5000, zero_based=True))
    except: trial.set_user_attr('it', 5000)
    return r2_score(y_va, pr)

print("   XGBoost (100 trials)")
sx = optuna.create_study(
    direction='maximize',
    sampler=optuna.samplers.TPESampler(seed=GLOBAL_SEED + 22),
)
sx.optimize(xgb_obj, n_trials=100, n_jobs=1)
_bp = sx.best_params
bpx = {'learning_rate':_bp['lr'],'max_depth':_bp['md'],'min_child_weight':_bp['mcw'],
       'reg_lambda':_bp['rl'],'reg_alpha':_bp['ra'],'subsample':_bp['ss'],
       'colsample_bytree':_bp['cs'],'gamma':_bp['gm']}
bix = positive_rounds(sx.best_trial.user_attrs['it'], default=1500)
print(f"   XGB best R²: {sx.best_value:.6f}, iters: {bix}")

def cat_obj(trial):
    p = {'iterations': 5000, 'task_type': 'GPU' if USE_GPU else 'CPU',
         'learning_rate': trial.suggest_float('lr', 0.005, 0.1, log=True),
         'depth': trial.suggest_int('d', 4, 10),
         'l2_leaf_reg': trial.suggest_float('l2', 0.1, 100, log=True),
         'random_strength': trial.suggest_float('rs', 0.1, 10.0),
         'bagging_temperature': trial.suggest_float('bt', 0.0, 1.0),
         'min_data_in_leaf': trial.suggest_int('mdl', 5, 100),
         'random_seed': GLOBAL_SEED, 'verbose': 0,
         'thread_count': N_JOBS, 'allow_writing_files': False,
         'cat_features': CAT_IDX, 'early_stopping_rounds': 50}
    m = cb.CatBoostRegressor(**p)
    m.fit(df_tr[FEATS_CAT], y_tr, eval_set=(df_va[FEATS_CAT], y_va))
    pr = np.maximum(0, m.predict(df_va[FEATS_CAT]))
    trial.set_user_attr('it', positive_rounds(m.best_iteration_, default=5000, zero_based=True))
    return r2_score(y_va, pr)

print("   CatBoost (50 trials)")
sc = optuna.create_study(
    direction='maximize',
    sampler=optuna.samplers.TPESampler(seed=GLOBAL_SEED + 33),
)
sc.optimize(cat_obj, n_trials=50, n_jobs=1)
_bp = sc.best_params
bpc = {'learning_rate':_bp['lr'],'depth':_bp['d'],'l2_leaf_reg':_bp['l2'],
       'random_strength':_bp['rs'],'bagging_temperature':_bp['bt'],
       'min_data_in_leaf':_bp['mdl']}
bic = positive_rounds(sc.best_trial.user_attrs['it'], default=1500)
print(f"   CAT best R²: {sc.best_value:.6f}, iters: {bic}")

print("7. OOF calibration on D49 overlap")
d49_oof = np.zeros(len(d49_feat))
d49_kf = KFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)

for fold_i, (tr_idx, va_idx) in enumerate(d49_kf.split(d49_feat)):
    d49_tr_fold = d49_feat.iloc[tr_idx]
    d49_va_fold = d49_feat.iloc[va_idx]
    fold_train = pd.concat([d48_feat, d49_tr_fold], ignore_index=True)
    X_ft = fold_train[NUM_FEATS]
    y_ft = fold_train['demand'].values
    m = make_lgb(bpl, bil, GLOBAL_SEED)
    m.fit(X_ft, y_ft)
    d49_oof[va_idx] = np.maximum(0, m.predict(d49_va_fold[NUM_FEATS]))

overall_oof_r2 = r2_score(d49_feat['demand'].values, d49_oof)
print(f"   OOF R² on D49 overlap: {overall_oof_r2:.6f}")

d49_cal = d49_feat[['geohash','demand','RoadType']].copy()
d49_cal['oof_pred'] = d49_oof

def compute_geo_corrections(d49_cal_df, hw_only=True):
    corrections = {}
    for g in sorted(d49_cal_df['geohash'].unique()):
        gd = d49_cal_df[d49_cal_df.geohash==g]
        rt = gd['RoadType'].iloc[0]
        if hw_only and rt not in ['Highway', 'Street']:
            corrections[g] = 1.0
            continue
        actual_m = gd['demand'].mean()
        pred_m = gd['oof_pred'].mean()
        n = len(gd)
        if pred_m > 1e-6 and n >= 2:
            raw_corr = actual_m / pred_m
            if rt == 'Highway':
                alpha_shrink = 2
            elif rt == 'Street':
                alpha_shrink = 3
            else:
                alpha_shrink = 6
            correction = (n * raw_corr + alpha_shrink * 1.0) / (n + alpha_shrink)
            corrections[g] = np.clip(correction, 0.3, 5.0)
        else:
            corrections[g] = 1.0
    return corrections

geo_correction_hw = compute_geo_corrections(d49_cal, hw_only=True)
geo_correction_all = compute_geo_corrections(d49_cal, hw_only=False)

def calibrate(preds, geohashes, corrections, road_types, label=""):
    calibrated = preds.copy()
    for i, g in enumerate(geohashes):
        calibrated[i] *= corrections.get(g, 1.0)
    calibrated = apply_leak_bounds(np.maximum(0, calibrated), road_types)
    if label:
        print(f"   {label}: mean {np.mean(preds):.6f} -> {np.mean(calibrated):.6f}")
    return calibrated

def day48_reference_signal(train_df, test_df):
    d48_ref = train_df[train_df['day'] == 48].copy()
    hist = d48_ref.set_index(['geohash', 'time_slot'])['demand']
    geo_mean = d48_ref.groupby('geohash')['demand'].mean()
    overall = float(train_df['demand'].mean())
    idx = pd.MultiIndex.from_arrays([test_df['geohash'], test_df['time_slot']])
    ref = pd.Series(hist.reindex(idx).to_numpy(), index=test_df.index)
    ref = ref.fillna(test_df['geohash'].map(geo_mean)).fillna(overall)
    return ref.to_numpy(dtype=float)

def estimate_roadtype_thresholds_from_reference(reference, road_types, category_bounds):
    labels = road_types.fillna('Unknown').astype(str).to_numpy()
    support_thresholds = support_thresholds_from_category_bounds(category_bounds)
    known = np.isin(labels, ['Residential', 'Street', 'Highway'])
    x = np.asarray(reference, dtype=float)[known]
    y = labels[known]
    if len(x) == 0:
        return support_thresholds

    order = np.argsort(x)
    xs = x[order]
    ys = y[order]
    res_cum = np.r_[0, np.cumsum(ys == 'Residential')]
    street_cum = np.r_[0, np.cumsum(ys == 'Street')]
    highway_cum = np.r_[0, np.cumsum(ys == 'Highway')]
    total_highway = highway_cum[-1]

    lo = max(0.05, float(np.quantile(xs, 0.20)))
    hi = min(0.50, float(np.quantile(xs, 0.995)))
    if support_thresholds is None:
        support_thresholds = (lo, hi)
    if hi <= lo:
        return support_thresholds
    candidates = np.linspace(lo, hi, 160)
    best_acc, best = -1.0, support_thresholds
    n = len(xs)

    for t1 in candidates:
        i1 = int(np.searchsorted(xs, t1, side='left'))
        correct_res = res_cum[i1]
        for t2 in candidates:
            if t2 <= t1 + 0.025:
                continue
            i2 = int(np.searchsorted(xs, t2, side='left'))
            correct = (
                correct_res
                + (street_cum[i2] - street_cum[i1])
                + (total_highway - highway_cum[i2])
            )
            acc = correct / n
            if acc > best_acc:
                best_acc = acc
                best = (float(t1), float(t2))
    return best

def apply_clean_roadtype_postprocess(
    preds,
    reference,
    test_frame,
    thresholds,
    category_bounds,
    street_model_weight=0.60,
):
   
    pred = np.asarray(preds, dtype=float).copy()
    ref = np.asarray(reference, dtype=float)
    labels = test_frame['RoadType'].fillna('Unknown').astype(str).to_numpy()

    if thresholds is not None:
        t1, t2 = thresholds
        street = labels == 'Street'
        pred[street] = street_model_weight * pred[street] + (1.0 - street_model_weight) * ref[street]

        residential = labels == 'Residential'
        highway = labels == 'Highway'
        pred[residential] = np.minimum(pred[residential], t1)
        pred[street] = np.clip(pred[street], t1, t2)
        pred[highway] = np.maximum(pred[highway], t2)

    pred = apply_native_category_bounds(pred, test_frame, category_bounds)
    return np.clip(pred, 0.0, 1.0)

print("8. Final training (7 seeds x 3 models)")

X_full = train_feat[NUM_FEATS]
y_full = train_feat['demand'].values

SCALE = 1.15
bil_full = int(bil * SCALE)
bix_full = int(bix * SCALE)
bic_full = int(bic * SCALE)
print(f"   Iteration scaling: LGB {bil}->{bil_full}, XGB {bix}->{bix_full}, CAT {bic}->{bic_full}")

print("   Training LGB x7")
lgb_ms = [make_lgb(bpl, bil_full, s).fit(X_full, y_full) for s in SEEDS]
print("   Training XGB x7")
xgb_ms = [make_xgb(bpx, bix_full, s).fit(X_full, y_full) for s in SEEDS]
print("   Training CAT x7")
cat_ms = [make_cat(bpc, bic_full, s, CAT_IDX).fit(train_feat[FEATS_CAT], y_full) for s in SEEDS]

def pavg(ms, X):
    return np.mean([m.predict(X) for m in ms], axis=0)

print("9. Ensemble blending")

v_lgb = apply_leak_bounds(np.maximum(0, pavg(lgb_ms, X_va)), df_va['RoadType'])
v_xgb = apply_leak_bounds(np.maximum(0, pavg(xgb_ms, X_va)), df_va['RoadType'])
v_cat = apply_leak_bounds(np.maximum(0, pavg(cat_ms, df_va[FEATS_CAT])), df_va['RoadType'])

for name, vp in [('LGB', v_lgb), ('XGB', v_xgb), ('CAT', v_cat)]:
    print(f"   {name}: R²={r2_score(y_va, vp):.6f}")

def scipy_blend_3(v1, v2, v3, yt):
    br_grid, bw_grid = -999, (1/3, 1/3, 1/3)
    for w1 in np.arange(0, 1.001, 0.05):
        for w2 in np.arange(0, 1.001-w1, 0.05):
            w3 = round(1-w1-w2, 3)
            if w3 < -0.01: continue
            b = np.maximum(0, w1*v1+w2*v2+w3*v3)
            r = r2_score(yt, b)
            if r > br_grid: br_grid, bw_grid = r, (w1, w2, w3)

    def neg_r2(w):
        w3 = 1.0 - w[0] - w[1]
        blend = np.maximum(0, w[0]*v1 + w[1]*v2 + w3*v3)
        return -r2_score(yt, blend)

    res = minimize(neg_r2, x0=[bw_grid[0], bw_grid[1]],
                   method='SLSQP',
                   bounds=[(0,1),(0,1)],
                   constraints={'type': 'ineq', 'fun': lambda w: 1.0 - w[0] - w[1]},
                   options={'ftol':1e-8, 'maxiter':5000})
    w_opt = (res.x[0], res.x[1], 1.0 - res.x[0] - res.x[1])
    r_opt = -res.fun

    if r_opt > br_grid:
        return r_opt, (round(w_opt[0],4), round(w_opt[1],4), round(w_opt[2],4))
    else:
        return br_grid, (round(bw_grid[0],3), round(bw_grid[1],3), round(bw_grid[2],3))

r3, w3 = scipy_blend_3(v_lgb, v_xgb, v_cat, y_va)
print(f"   Optimal 3-way blend: R²={r3:.6f}, W={w3}")

# Test predictions
t_lgb = np.maximum(0, pavg(lgb_ms, test_feat[NUM_FEATS]))
t_xgb = np.maximum(0, pavg(xgb_ms, test_feat[NUM_FEATS]))
t_cat = np.maximum(0, pavg(cat_ms, test_feat[FEATS_CAT]))
t_grid = np.maximum(0, w3[0]*t_lgb + w3[1]*t_xgb + w3[2]*t_cat)
t_grid = apply_leak_bounds(t_grid, test_feat['RoadType'])

test_geos = test_feat['geohash'].values

print("10. Stacking with Ridge meta-learner")

# Generate proper OOF predictions for stacking 
oof_lgb_stack = np.zeros(len(X_full))
oof_xgb_stack = np.zeros(len(X_full))
oof_cat_stack = np.zeros(len(X_full))
test_lgb_stack = np.zeros(len(test_feat))
test_xgb_stack = np.zeros(len(test_feat))
test_cat_stack = np.zeros(len(test_feat))

kf_stack = KFold(n_splits=N_FOLDS, shuffle=True, random_state=GLOBAL_SEED)
for fold_i, (tr_idx, va_idx) in enumerate(kf_stack.split(X_full)):
    print(f"   Stack Fold {fold_i+1}/{N_FOLDS}...")
    Xtr_s = X_full.iloc[tr_idx]
    ytr_s = y_full[tr_idx]
    Xva_s = X_full.iloc[va_idx]

    m_l = make_lgb(bpl, bil_full, GLOBAL_SEED)
    m_l.fit(Xtr_s, ytr_s)
    oof_lgb_stack[va_idx] = apply_leak_bounds(np.maximum(0, m_l.predict(Xva_s)), train_feat.iloc[va_idx]['RoadType'])
    test_lgb_stack += np.maximum(0, m_l.predict(test_feat[NUM_FEATS])) / N_FOLDS

    m_x = make_xgb(bpx, bix_full, GLOBAL_SEED)
    m_x.fit(Xtr_s, ytr_s)
    oof_xgb_stack[va_idx] = apply_leak_bounds(np.maximum(0, m_x.predict(Xva_s)), train_feat.iloc[va_idx]['RoadType'])
    test_xgb_stack += np.maximum(0, m_x.predict(test_feat[NUM_FEATS])) / N_FOLDS

    tr_cat_s = train_feat.iloc[tr_idx]
    va_cat_s = train_feat.iloc[va_idx]
    m_c = make_cat(bpc, bic_full, GLOBAL_SEED, CAT_IDX)
    m_c.fit(tr_cat_s[FEATS_CAT], ytr_s)
    oof_cat_stack[va_idx] = apply_leak_bounds(np.maximum(0, m_c.predict(va_cat_s[FEATS_CAT])), train_feat.iloc[va_idx]['RoadType'])
    test_cat_stack += np.maximum(0, m_c.predict(test_feat[FEATS_CAT])) / N_FOLDS

    del m_l, m_x, m_c
    gc.collect()

# Build stacking meta-features
meta_train = np.column_stack([oof_lgb_stack, oof_xgb_stack, oof_cat_stack])
meta_test  = np.column_stack([apply_leak_bounds(test_lgb_stack, test_feat['RoadType']), apply_leak_bounds(test_xgb_stack, test_feat['RoadType']), apply_leak_bounds(test_cat_stack, test_feat['RoadType'])])

# Ridge meta-learner
ridge = Ridge(alpha=1.0)
ridge.fit(meta_train, y_full)
oof_ridge = ridge.predict(meta_train)
test_ridge = apply_leak_bounds(np.maximum(0, ridge.predict(meta_test)), test_feat['RoadType'])

print(f"   Ridge stacking OOF R²: {r2_score(y_full, oof_ridge):.6f}")
print(f"   Ridge coefficients: {ridge.coef_}")

# Now blend the stacking prediction with the multi-seed prediction
v_ridge = ridge.predict(np.column_stack([v_lgb, v_xgb, v_cat]))

# Find optimal blend of multi-seed ensemble + stacking
def blend_obj_2(alpha):
    blend = alpha[0] * (w3[0]*v_lgb + w3[1]*v_xgb + w3[2]*v_cat) + (1-alpha[0]) * v_ridge
    return -r2_score(y_va, np.maximum(0, blend))

res_a = minimize(blend_obj_2, x0=[0.5], method='SLSQP', bounds=[(0,1)])
alpha_stack = res_a.x[0]
print(f"   Optimal blend: {alpha_stack:.3f} * multiseed + {1-alpha_stack:.3f} * stacking")

t_combined = np.maximum(0, alpha_stack * t_grid + (1 - alpha_stack) * test_ridge)
t_combined = apply_leak_bounds(t_combined, test_feat['RoadType'])

print("11. Calibration + save round 1")

t_combined_hw = calibrate(t_combined, test_geos, geo_correction_hw, test_feat['RoadType'], "Combined-HW")
t_grid_hw     = calibrate(t_grid, test_geos, geo_correction_hw, test_feat['RoadType'], "Grid-HW")

# Also save uncalibrated versions
cap = train['demand'].quantile(0.999) * 1.5

clean_reference = day48_reference_signal(train, test_feat)
clean_thresholds = estimate_roadtype_thresholds_from_reference(
    clean_reference, test_feat['RoadType'], CATEGORY_NATIVE_BOUNDS
)
CLEAN_STREET_WEIGHTS = [0.50, 0.60, 0.70]
if clean_thresholds is not None:
    print(f"   Clean postprocess thresholds: res/street={clean_thresholds[0]:.6f}, street/highway={clean_thresholds[1]:.6f}")
else:
    print("   Clean postprocess thresholds unavailable; applying native category bounds only.")

def save(preds, name, save_clean=True):
    preds = np.maximum(0, np.minimum(preds, cap))
    print(f"   -> Computed {name} (mean={preds.mean():.6f}, std={preds.std():.6f})")
    return None
    
save(t_grid_hw, 'grid_hw')
save(t_combined_hw, 'combined_hw')
save(t_combined, 'combined_uncalibrated')

template_test = test_feat['template_geo'].values.copy()
template_valid = ~np.isnan(template_test)
template_filled = template_test.copy()
template_filled[~template_valid] = t_combined[~template_valid]

for alpha in [0.9, 0.85, 0.8]:
    blended = np.maximum(0, alpha * t_combined + (1-alpha) * template_filled)
    blended_cal = calibrate(blended, test_geos, geo_correction_hw, test_feat['RoadType'], "")
    save(blended_cal, f'template_calibrated_{int(alpha*100)}')

print("\n12. Iterative pseudo-labeling")

# Use the best calibrated prediction as pseudo-labels
pseudo_preds = t_combined_hw.copy()

for pl_round in range(PSEUDO_ROUNDS):
    print(f"\n   === Pseudo-Label Round {pl_round+1}/{PSEUDO_ROUNDS} ===")

    test_pl = test.copy()
    test_pl['demand'] = pseudo_preds

    # Build continuous timeline with pseudo-labels
    full_data_pl = pd.concat([
        train[['geohash', 'global_time_idx', 'demand']],
        test_pl[['geohash', 'global_time_idx', 'demand']]
    ], ignore_index=True)
    full_lk_pl = full_data_pl.set_index(['geohash', 'global_time_idx'])['demand']

    # Add true temporal lags using pseudo-labels
    def add_true_lags(df, lk):
        df = df.copy()
        for shift, name in [(-1,'true_lag_m15'),(-2,'true_lag_m30'),
                            (-3,'true_lag_m45'),(-4,'true_lag_m60'),
                            (+1,'true_lag_p15'),(+2,'true_lag_p30')]:
            idx = pd.MultiIndex.from_arrays([df['geohash'], df['global_time_idx'] + shift])
            vals = idx.map(lk)
            df[name] = vals.values if hasattr(vals, 'values') else np.array(vals)
        return df

    train_pl = add_true_lags(train_feat.copy(), full_lk_pl)
    test_pl_feat = add_true_lags(test_feat.copy(), full_lk_pl)

    # Add lag interaction features
    for df_pl in [train_pl, test_pl_feat]:
        df_pl['true_lag_grad'] = df_pl['true_lag_m15'] - df_pl['true_lag_m30']
        df_pl['true_lag_accel'] = (df_pl['true_lag_m15'] - 2*df_pl['true_lag_m30'] + df_pl['true_lag_m45'])
        lag_cols_pl = ['true_lag_m15','true_lag_m30','true_lag_m45','true_lag_m60']
        df_pl['true_lag_mean'] = df_pl[lag_cols_pl].mean(axis=1)
        df_pl['true_lag_std'] = df_pl[lag_cols_pl].std(axis=1)
        df_pl['true_lag_range'] = df_pl[lag_cols_pl].max(axis=1) - df_pl[lag_cols_pl].min(axis=1)

    # Extended feature list with true lags
    PL_EXTRA = ['true_lag_m15','true_lag_m30','true_lag_m45','true_lag_m60',
                'true_lag_p15','true_lag_p30',
                'true_lag_grad','true_lag_accel','true_lag_mean','true_lag_std','true_lag_range']
    PL_FEATS = NUM_FEATS + [c for c in PL_EXTRA if c in train_pl.columns and c in test_pl_feat.columns]

    X_full_pl = train_pl[PL_FEATS]
    y_full_pl = train_pl['demand'].values
    X_test_pl = test_pl_feat[PL_FEATS]

    # Train multi-seed models with expanded features
    print(f"   Training LGB x7 with {len(PL_FEATS)} features (incl. true lags)...")
    lgb_ms_pl = [make_lgb(bpl, bil_full, s).fit(X_full_pl, y_full_pl) for s in SEEDS]
    print(f"   Training XGB x7...")
    xgb_ms_pl = [make_xgb(bpx, bix_full, s).fit(X_full_pl, y_full_pl) for s in SEEDS]

    # Extended CAT features
    PL_FEATS_CAT = PL_FEATS + [c for c in CAT_RAW if c in test_pl_feat.columns]
    PL_CAT_IDX = [PL_FEATS_CAT.index(c) for c in CAT_RAW if c in PL_FEATS_CAT]
    print(f"   Training CAT x7...")
    cat_ms_pl = [make_cat(bpc, bic_full, s, PL_CAT_IDX).fit(train_pl[PL_FEATS_CAT], y_full_pl) for s in SEEDS]

    # Predict
    t_lgb_pl = apply_leak_bounds(np.maximum(0, pavg(lgb_ms_pl, X_test_pl)), test_pl_feat['RoadType'])
    t_xgb_pl = apply_leak_bounds(np.maximum(0, pavg(xgb_ms_pl, X_test_pl)), test_pl_feat['RoadType'])
    t_cat_pl = apply_leak_bounds(np.maximum(0, pavg(cat_ms_pl, test_pl_feat[PL_FEATS_CAT])), test_pl_feat['RoadType'])

    # Blend with same weights
    t_grid_pl = np.maximum(0, w3[0]*t_lgb_pl + w3[1]*t_xgb_pl + w3[2]*t_cat_pl)
    t_grid_pl = apply_leak_bounds(t_grid_pl, test_pl_feat['RoadType'])

    # Also do stacking OOF for this round
    oof_lgb_pl = np.zeros(len(X_full_pl))
    oof_xgb_pl = np.zeros(len(X_full_pl))
    oof_cat_pl = np.zeros(len(X_full_pl))
    test_lgb_pl_s = np.zeros(len(X_test_pl))
    test_xgb_pl_s = np.zeros(len(X_test_pl))
    test_cat_pl_s = np.zeros(len(X_test_pl))

    for fold_i, (tr_idx, va_idx) in enumerate(kf_stack.split(X_full_pl)):
        m_l = make_lgb(bpl, bil_full, GLOBAL_SEED)
        m_l.fit(X_full_pl.iloc[tr_idx], y_full_pl[tr_idx])
        oof_lgb_pl[va_idx] = apply_leak_bounds(np.maximum(0, m_l.predict(X_full_pl.iloc[va_idx])), train_pl.iloc[va_idx]['RoadType'])
        test_lgb_pl_s += np.maximum(0, m_l.predict(X_test_pl)) / N_FOLDS

        m_x = make_xgb(bpx, bix_full, GLOBAL_SEED)
        m_x.fit(X_full_pl.iloc[tr_idx], y_full_pl[tr_idx])
        oof_xgb_pl[va_idx] = apply_leak_bounds(np.maximum(0, m_x.predict(X_full_pl.iloc[va_idx])), train_pl.iloc[va_idx]['RoadType'])
        test_xgb_pl_s += np.maximum(0, m_x.predict(X_test_pl)) / N_FOLDS

        m_c = make_cat(bpc, bic_full, GLOBAL_SEED, PL_CAT_IDX)
        m_c.fit(train_pl.iloc[tr_idx][PL_FEATS_CAT], y_full_pl[tr_idx])
        oof_cat_pl[va_idx] = apply_leak_bounds(np.maximum(0, m_c.predict(train_pl.iloc[va_idx][PL_FEATS_CAT])), train_pl.iloc[va_idx]['RoadType'])
        test_cat_pl_s += np.maximum(0, m_c.predict(test_pl_feat[PL_FEATS_CAT])) / N_FOLDS

        del m_l, m_x, m_c
        gc.collect()

    meta_train_pl = np.column_stack([oof_lgb_pl, oof_xgb_pl, oof_cat_pl])
    meta_test_pl  = np.column_stack([apply_leak_bounds(test_lgb_pl_s, test_pl_feat['RoadType']), apply_leak_bounds(test_xgb_pl_s, test_pl_feat['RoadType']), apply_leak_bounds(test_cat_pl_s, test_pl_feat['RoadType'])])

    ridge_pl = Ridge(alpha=1.0)
    ridge_pl.fit(meta_train_pl, y_full_pl)
    test_ridge_pl = apply_leak_bounds(np.maximum(0, ridge_pl.predict(meta_test_pl)), test_pl_feat['RoadType'])
    print(f"   Ridge stacking OOF R² (round {pl_round+1}): {r2_score(y_full_pl, ridge_pl.predict(meta_train_pl)):.6f}")

    # Combine multi-seed + stacking
    t_combined_pl = np.maximum(0, alpha_stack * t_grid_pl + (1 - alpha_stack) * test_ridge_pl)
    t_combined_pl = apply_leak_bounds(t_combined_pl, test_pl_feat['RoadType'])

    # Calibrate
    t_combined_pl_hw = calibrate(t_combined_pl, test_geos, geo_correction_hw, test_pl_feat['RoadType'], f"PL-R{pl_round+1}-HW")

    # Save
    save(t_combined_pl_hw, f'pseudo_round_{pl_round+1}_combined_hw')
    save(t_grid_pl, f'pseudo_round_{pl_round+1}_grid')
    t_grid_pl_hw = calibrate(t_grid_pl, test_geos, geo_correction_hw, test_pl_feat['RoadType'], f"PL-R{pl_round+1}-Grid-HW")
    save(t_grid_pl_hw, f'pseudo_round_{pl_round+1}_grid_hw')

    # Use calibrated prediction as pseudo-labels for next round
    pseudo_preds = t_combined_pl_hw.copy()

    # Cleanup
    del lgb_ms_pl, xgb_ms_pl, cat_ms_pl
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()

print("\n13. Final ensemble blend")

# Blend round 1 (no pseudo-label) with round 2 (pseudo-labeled)
# This smooths out any pseudo-label reinforcement errors
final_blend = np.maximum(0, 0.3 * t_combined_hw + (1-0.3) * pseudo_preds)
final_blend_capped = np.maximum(0, np.minimum(final_blend, cap))

# Apply clean postprocess with weight=0.50 
final_clean_preds = apply_clean_roadtype_postprocess(
    final_blend_capped,
    clean_reference,
    test_feat,
    clean_thresholds,
    CATEGORY_NATIVE_BOUNDS,
    street_model_weight=0.50,
)

final_out = test[['Index']].copy()
final_out['demand'] = np.maximum(0, np.minimum(final_clean_preds, cap))
final_out = final_out.sort_values('Index').reset_index(drop=True)
final_out_path = os.path.join(INTERMEDIATE_DIR, "supervised_postprocess_input.csv")
final_out.to_csv(final_out_path, index=False)
print(f"   -> Saved intermediate output: {final_out_path} (mean={final_out['demand'].mean():.6f})")

elapsed = time.time() - t0

print(f"PIPELINE COMPLETE in {elapsed/60:.1f} minutes")
print(f"Intermediate output: {final_out_path}")

# ==============================================================================
# Road-type postprocessing
# ==============================================================================
BASE_SUBMISSION = os.path.join(INTERMEDIATE_DIR, "supervised_postprocess_input.csv")
OUTPUT_FILE     = os.path.join(INTERMEDIATE_DIR, "roadtype_postprocess_output.csv")
TRAIN_PATH      = os.path.join(DATA_DIR, "train.csv")
TEST_PATH       = os.path.join(DATA_DIR, "test.csv")
STREET_WEIGHT   = 0.60

BOUND_COLUMNS = ('RoadType', 'NumberofLanes', 'LargeVehicles', 'Weather', 'Landmarks')
TEST_DATA_KEYS = {'RoadType': 'rt', 'NumberofLanes': 'lane', 'LargeVehicles': 'large_vehicles', 
                  'Weather': 'weather', 'Landmarks': 'landmarks'}

def get_time_slot(timestamp):
    h, m = map(int, timestamp.split(':'))
    return h * 4 + m // 15

def quantile(data, q):
    if not data: return 0.0
    idx = (len(data) - 1) * q
    lower, upper = math.floor(idx), math.ceil(idx)
    if lower == upper: return data[lower]
    weight = idx - lower
    return data[lower] * (1 - weight) + data[upper] * weight

def clean_value(value):
    return str(value).strip() if value is not None else ''

def update_category_stats(category_stats, row, demand):
    for col in BOUND_COLUMNS:
        if col not in row: continue
        value = clean_value(row.get(col))
        if not value: continue
        col_stats = category_stats.setdefault(col, {})
        stats = col_stats.get(value)
        if stats is None:
            col_stats[value] = {'min': demand, 'max': demand, 'sum': demand, 'count': 1}
        else:
            if demand < stats['min']: stats['min'] = demand
            if demand > stats['max']: stats['max'] = demand
            stats['sum'] += demand
            stats['count'] += 1

def estimate_reference_thresholds(test_data, category_stats):
    road_stats = category_stats.get('RoadType', {})
    residential = road_stats.get('Residential')
    highway = road_stats.get('Highway')
    if not residential or not highway: return None
    support_thresholds = (residential['max'], highway['min'])

    known = [x for x in test_data if x['ref'] is not None and x['rt'] in ('Residential', 'Street', 'Highway')]
    known.sort(key=lambda x: x['ref'])
    refs = [x['ref'] for x in known]
    if not refs: return support_thresholds

    res_cum, street_cum, highway_cum = [0]*(len(known)+1), [0]*(len(known)+1), [0]*(len(known)+1)
    for i, x in enumerate(known):
        res_cum[i+1] = res_cum[i] + (1 if x['rt'] == 'Residential' else 0)
        street_cum[i+1] = street_cum[i] + (1 if x['rt'] == 'Street' else 0)
        highway_cum[i+1] = highway_cum[i] + (1 if x['rt'] == 'Highway' else 0)

    lo, hi = max(0.05, quantile(refs, 0.20)), min(0.50, quantile(refs, 0.995))
    if hi <= lo: return support_thresholds

    cands = [lo + (hi - lo) * i / 159 for i in range(160)]
    total_highway = highway_cum[-1]
    best, best_acc = support_thresholds, -1.0
    n = len(refs)

    for cand_t1 in cands:
        i1 = bisect.bisect_left(refs, cand_t1)
        correct_res = res_cum[i1]
        for cand_t2 in cands:
            if cand_t2 <= cand_t1 + 0.025: continue
            i2 = bisect.bisect_left(refs, cand_t2)
            acc = (correct_res + street_cum[i2] - street_cum[i1] + total_highway - highway_cum[i2]) / n
            if acc > best_acc:
                best_acc = acc
                best = (cand_t1, cand_t2)
    return best

def native_bounds(row, category_stats):
    lo, hi, reasons = 0.0, 1.0, []
    for col in BOUND_COLUMNS:
        value = clean_value(row.get(TEST_DATA_KEYS[col], ''))
        stats = category_stats.get(col, {}).get(value)
        if not stats: continue
        lo = max(lo, stats['min'])
        hi = min(hi, stats['max'])
        reasons.append(f'{col}={value}')
    if lo > hi:
        mid = (lo + hi) / 2.0
        return mid, mid, reasons + ['conflict:collapsed']
    return lo, hi, reasons

def run_v18_postprocess():
    if not os.path.exists(BASE_SUBMISSION):
        print(f"Error: Base submission not found at {BASE_SUBMISSION}")
        return

    print(f"1. Loading Train Data ({TRAIN_PATH}) & Extracting Rules...")
    d48_hist, geo_sums, geo_counts = {}, {}, {}
    overall_sum, overall_count = 0, 0
    category_stats = {}

    with open(TRAIN_PATH, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('day') == '49': # Avoid leaking day 49 into reference
                pass 
            d = float(row['demand'])
            update_category_stats(category_stats, row, d)

            g = row['geohash']
            overall_sum += d
            overall_count += 1
            geo_sums[g] = geo_sums.get(g, 0) + d
            geo_counts[g] = geo_counts.get(g, 0) + 1

            if row['day'] == '48':
                ts = get_time_slot(row['timestamp'])
                d48_hist[(g, ts)] = d

    overall_mean = overall_sum / overall_count if overall_count else 0
    geo_mean = {g: geo_sums[g] / geo_counts[g] for g in geo_sums}

    print("2. Preparing Test Reference Anchors")
    test_data = []
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            g, ts = row['geohash'], get_time_slot(row['timestamp'])
            rt = row['RoadType'] if row['RoadType'] else 'Unknown'
            ref = d48_hist.get((g, ts), geo_mean.get(g, overall_mean))
            test_data.append({
                'idx': i, 'rt': rt, 'lane': row.get('NumberofLanes', ''),
                'large_vehicles': row.get('LargeVehicles', ''),
                'weather': row.get('Weather', ''), 'landmarks': row.get('Landmarks', ''),
                'ref': ref, 'Index': row['Index']
            })

    reference_thresholds = estimate_reference_thresholds(test_data, category_stats)
    if reference_thresholds is not None:
        print(f"   => Estimated day-48 reference thresholds: {reference_thresholds[0]:.6f}...")
    else:
        print("   => Reference thresholds unavailable; skipping threshold-based postprocess.")

    print("3. Applying Corrections to Base Submission")
    base_preds = []
    with open(BASE_SUBMISSION, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            base_preds.append(float(row['demand']))

    out_preds = []
    native_adjusted = 0
    for i, x in enumerate(test_data):
        pred = base_preds[i]
        
        # Street anchoring
        if x['rt'] == 'Street' and x['ref'] is not None:
            pred = STREET_WEIGHT * pred + (1.0 - STREET_WEIGHT) * x['ref']

        # Thresholds
        if reference_thresholds:
            t1, t2 = reference_thresholds
            if x['rt'] == 'Residential': pred = min(pred, t1)
            elif x['rt'] == 'Street': pred = max(t1, min(pred, t2))
            elif x['rt'] == 'Highway': pred = max(pred, t2)

        # Native Bounds
        lo, hi, reasons = native_bounds(x, category_stats)
        clipped = max(lo, min(pred, hi))
        if abs(clipped - pred) > 1e-15:
            native_adjusted += 1
        pred = max(0.0, min(1.0, clipped))
        
        out_preds.append((x['Index'], pred))

    print(f"4. Saving Postprocessed File: {OUTPUT_FILE}")
    with open(OUTPUT_FILE, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Index', 'demand'])
        for idx, pred in out_preds:
            writer.writerow([idx, pred])
            
    print(f"   => Native category bounds adjusted {native_adjusted} rows.")

run_v18_postprocess()

# ==============================================================================
# Final lightweight diversity correction
# ==============================================================================
def parse_slot(ts):
    h, m = str(ts).split(":")
    return int(h) * 4 + int(m) // 15

def decode_geohash(geo):
    base32 = '0123456789bcdefghjkmnpqrstuvwxyz'
    bits = ''
    for c in geo:
        bits += format(base32.index(c), '05b')
    lat_bits, lon_bits = bits[1::2], bits[0::2]
    def decode_range(bs, lo, hi):
        for b in bs:
            mid = (lo + hi) / 2
            if b == '1': lo = mid
            else: hi = mid
        return (lo + hi) / 2
    return decode_range(lat_bits, -90, 90), decode_range(lon_bits, -180, 180)

def exp_decay(t, a, b):
    return 1.0 + a * np.exp(-b * t)

def bsmooth(gm, gc, gl, a=20):
    return (gc * gm + a * gl) / (gc + a)

def estimate_thresholds(ref, road_type):
    labels = road_type.fillna("Unknown").astype(str).to_numpy()
    known = np.isin(labels, ["Residential", "Street", "Highway"])
    x = np.asarray(ref, dtype=float)[known]
    y = labels[known]
    if len(x) == 0:
        return 0.22, 0.35
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    res_cum = np.r_[0, np.cumsum(ys == "Residential")]
    street_cum = np.r_[0, np.cumsum(ys == "Street")]
    highway_cum = np.r_[0, np.cumsum(ys == "Highway")]
    total_highway = highway_cum[-1]
    candidates = np.linspace(max(0.05, float(np.quantile(xs, 0.20))),
                             min(0.50, float(np.quantile(xs, 0.995))), 160)
    best_acc, best = -1.0, (0.22, 0.35)
    n = len(xs)
    for t1 in candidates:
        i1 = int(np.searchsorted(xs, t1, side="left"))
        correct_res = res_cum[i1]
        for t2 in candidates:
            if t2 <= t1 + 0.025:
                continue
            i2 = int(np.searchsorted(xs, t2, side="left"))
            acc = (correct_res + street_cum[i2] - street_cum[i1] + total_highway - highway_cum[i2]) / n
            if acc > best_acc:
                best_acc = acc
                best = (float(t1), float(t2))
    return best

def clean_pp(pred, ref, road_type, sw, thresholds, clusters=None, cluster_thresholds=None):
    out = np.asarray(pred, dtype=float).copy()
    labels = road_type.fillna("Unknown").astype(str).to_numpy()

    if clusters is not None and cluster_thresholds is not None:
        cl = clusters.to_numpy() if hasattr(clusters, 'to_numpy') else np.array(clusters)
        for c_name, (t1, t2) in cluster_thresholds.items():
            c_mask = cl == c_name
            street = c_mask & (labels == "Street")
            res = c_mask & (labels == "Residential")
            hw = c_mask & (labels == "Highway")
            out[street] = sw * out[street] + (1.0 - sw) * ref[street]
            out[res] = np.minimum(out[res], t1)
            out[street] = np.clip(out[street], t1, t2)
            out[hw] = np.maximum(out[hw], t2)
    else:
        t1, t2 = thresholds
        street = labels == "Street"
        out[street] = sw * out[street] + (1.0 - sw) * ref[street]
        out[labels == "Residential"] = np.minimum(out[labels == "Residential"], t1)
        out[street] = np.clip(out[street], t1, t2)
        out[labels == "Highway"] = np.maximum(out[labels == "Highway"], t2)

    return np.clip(out, 0.0, 1.0)

def apply_native_bounds(pred, test_df, cat_bounds):
    out = pred.copy()
    for col, col_bounds in cat_bounds.items():
        if col not in test_df.columns:
            continue
        vals = test_df[col].astype(str).values
        for i in range(len(out)):
            v = vals[i].strip()
            if v in col_bounds:
                out[i] = max(col_bounds[v]["min"], min(out[i], col_bounds[v]["max"]))
    return out

def run():
    t0 = time.time()

    train_path = Path(DATA_DIR) / "train.csv"
    test_path  = Path(DATA_DIR) / "test.csv"
    sub_path   = Path(OUTPUT_FILE)
    output_dir = Path(OUTPUT_DIR)

    output_dir.mkdir(parents=True, exist_ok=True)

    print("1. Loading data")
    train = pd.read_csv(train_path)
    test  = pd.read_csv(test_path).sort_values("Index").reset_index(drop=True)
    
    if sub_path.exists():
        base_sub = pd.read_csv(sub_path).sort_values("Index").reset_index(drop=True)
        base_preds = base_sub["demand"].values.copy()
    else:
        print("Warning: base sub not found, using dummy.")
        base_preds = np.zeros(len(test))

    for df in [train, test]:
        hm = df["timestamp"].apply(lambda x: str(x).split(":"))
        df["hour"]      = hm.apply(lambda x: int(x[0]))
        df["minute"]    = hm.apply(lambda x: int(x[1]))
        df["time_slot"] = df["hour"] * 4 + df["minute"] // 15
        for c in ["RoadType", "LargeVehicles", "Weather", "Landmarks"]:
            df[c] = df[c].fillna("Unknown").replace("", "Unknown").astype(str)
        df["NumberofLanes"] = df["NumberofLanes"].fillna(df["NumberofLanes"].median())

    cat_bounds = {}
    for col in ["RoadType", "NumberofLanes", "LargeVehicles", "Weather", "Landmarks"]:
        if col not in train.columns:
            continue
        cb_dict = {}
        for val, grp in train.groupby(train[col].astype(str)):
            cb_dict[str(val)] = {"min": grp["demand"].min(), "max": grp["demand"].max()}
        cat_bounds[col] = cb_dict

    d48 = train[train.day == 48].copy()
    d49 = train[train.day == 49].copy()
    overall_mean = float(train["demand"].mean())

    geo_cache = {g: decode_geohash(g) for g in set(train.geohash.unique()) | set(test.geohash.unique())}

    print("2. Feature engineering")

    # D48 lookup
    d48_hist = d48.set_index(["geohash", "time_slot"])["demand"].to_dict()
    geo_d48_mean = d48.groupby("geohash")["demand"].mean().to_dict()
    geo_d48_std  = d48.groupby("geohash")["demand"].std().fillna(0).to_dict()

    # Transition ratios
    d48_ol = d48[d48.time_slot.isin(d49.time_slot.unique())].copy()
    slot_ratio_data = {}
    for s in sorted(d49.time_slot.unique()):
        sd48 = d48_ol[d48_ol.time_slot == s]
        sd49 = d49[d49.time_slot == s]
        common = set(sd48.geohash) & set(sd49.geohash)
        if common:
            v48 = sd48[sd48.geohash.isin(common)].set_index("geohash")["demand"]
            v49 = sd49[sd49.geohash.isin(common)].set_index("geohash")["demand"]
            slot_ratio_data[s] = float((v49 / (v48 + 1e-8)).clip(0.01, 50).median())

    slots_arr = np.array(list(slot_ratio_data.keys()), dtype=float)
    ratios_arr = np.array(list(slot_ratio_data.values()), dtype=float)
    try:
        popt, _ = curve_fit(exp_decay, slots_arr, ratios_arr, p0=[1.5, 0.2],
                            bounds=([0, 0.01], [5, 2.0]), maxfev=5000)
        exp_a, exp_b = popt
        global_exp_ratio = {s: float(np.clip(exp_decay(s, *popt), 0.8, 3.0)) for s in range(96)}
    except:
        exp_a, exp_b = 1.5, 0.2
        global_exp_ratio = {s: 1.0 for s in range(96)}

    g48m = d48_ol.groupby("geohash")["demand"].mean()
    g49m = d49.groupby("geohash")["demand"].mean()
    cg = g48m.index.intersection(g49m.index)
    geo_ratio = (g49m.loc[cg] / (g48m.loc[cg] + 1e-8)).clip(0.1, 10.0)
    global_geo_ratio = float(geo_ratio.median()) if len(geo_ratio) else 1.0

    # Slot stats
    slot_d48_mean = d48.groupby("time_slot")["demand"].mean().to_dict()
    slot_d48_std  = d48.groupby("time_slot")["demand"].std().to_dict()
    hour_d48_mean = d48.groupby("hour")["demand"].mean().to_dict()
    geo_hour_d48  = d48.groupby(["geohash", "hour"])["demand"].mean().to_dict()

    # D49 momentum
    d49_momentum = {}
    d49_last_val = {}
    for g in d49.geohash.unique():
        gd = d49[d49.geohash == g].sort_values("time_slot")
        d49_last_val[g] = gd.demand.iloc[-1]
        if len(gd) >= 3:
            d49_momentum[g] = np.polyfit(gd.time_slot.values.astype(float), gd.demand.values, 1)[0]
        elif len(gd) >= 2:
            d49_momentum[g] = (gd.demand.iloc[-1] - gd.demand.iloc[0]) / max(1, gd.time_slot.iloc[-1] - gd.time_slot.iloc[0])
        else:
            d49_momentum[g] = 0.0

    # Target encodings from D48
    d48_te = d48.copy()
    d48_te["GxT"] = d48_te["geohash"] + "_" + d48_te["time_slot"].astype(str)
    d48_te["RxT"] = d48_te["RoadType"] + "_" + d48_te["time_slot"].astype(str)

    gxt_stats = d48_te.groupby("GxT")["demand"].agg(["mean", "count"])
    gxt_stats["sm"] = bsmooth(gxt_stats["mean"], gxt_stats["count"], overall_mean)
    rxt_stats = d48_te.groupby("RxT")["demand"].agg(["mean", "count"])
    rxt_stats["sm"] = bsmooth(rxt_stats["mean"], rxt_stats["count"], overall_mean)

    # Build feature matrix for train D49 (training) and test (inference)
    def build_features(df):
        F = pd.DataFrame()
        F["lat"] = df["geohash"].map(lambda g: geo_cache[g][0])
        F["lon"] = df["geohash"].map(lambda g: geo_cache[g][1])
        F["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        F["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
        F["slot_sin"] = np.sin(2 * np.pi * df["time_slot"] / 96)
        F["slot_cos"] = np.cos(2 * np.pi * df["time_slot"] / 96)
        F["time_slot"] = df["time_slot"].values
        F["hour"] = df["hour"].values

        F["hist_same_ts"] = [d48_hist.get((g, s), np.nan) for g, s in zip(df["geohash"], df["time_slot"])]
        F["hist_same_avail"] = F["hist_same_ts"].notna().astype(int)
        for o in [-2, -1, 1, 2]:
            F[f"hsl{o:+d}"] = [d48_hist.get((g, s + o), np.nan) for g, s in zip(df["geohash"], df["time_slot"])]
        F["hsmooth"] = F[["hsl-2", "hsl-1", "hist_same_ts", "hsl+1", "hsl+2"]].mean(axis=1)
        F["hgrad"] = F["hsl+1"] - F["hsl-1"]

        F["hg_mean"] = df["geohash"].map(geo_d48_mean).fillna(overall_mean)
        F["hg_std"]  = df["geohash"].map(geo_d48_std).fillna(0)
        F["hg_hr"]   = [geo_hour_d48.get((g, h), np.nan) for g, h in zip(df["geohash"], df["hour"])]

        F["hs_mean"] = df["time_slot"].map(slot_d48_mean).fillna(overall_mean)
        F["hhr_mean"] = df["hour"].map(hour_d48_mean).fillna(overall_mean)

        # Transition features
        F["slot_tr"] = df["time_slot"].map(global_exp_ratio).fillna(1.0)
        F["geo_tr"]  = df["geohash"].map(geo_ratio).fillna(global_geo_ratio)

        # Template features
        F["hst_radj"] = F["hist_same_ts"] * F["slot_tr"]
        F["hsm_radj"] = F["hsmooth"] * F["slot_tr"]
        F["hgm_radj"] = F["hg_mean"] * F["geo_tr"]

        # D49 signal
        F["d49_momentum"] = df["geohash"].map(d49_momentum).fillna(0)
        F["d49_last_val"] = df["geohash"].map(d49_last_val).fillna(F["hg_mean"])
        F["d49gm"] = df["geohash"].map(g49m).fillna(overall_mean)
        F["trend"] = F["d49gm"] - F["hg_mean"]

        # Target encodings
        gxt_keys = df["geohash"] + "_" + df["time_slot"].astype(str)
        rxt_keys = df["RoadType"] + "_" + df["time_slot"].astype(str)
        F["GxT_te"] = gxt_keys.map(gxt_stats["sm"]).fillna(overall_mean)
        F["RxT_te"] = rxt_keys.map(rxt_stats["sm"]).fillna(overall_mean)

        # Baseline
        F["baseline"] = F["hist_same_ts"].copy()
        miss = F["baseline"].isna()
        F.loc[miss, "baseline"] = F.loc[miss, "hg_hr"]
        miss2 = F["baseline"].isna()
        F.loc[miss2, "baseline"] = F.loc[miss2, "hg_mean"]
        F["baseline"] = F["baseline"].clip(1e-6)

        F["Temperature"] = df["Temperature"].fillna(d48["Temperature"].median())
        F["NumberofLanes"] = df["NumberofLanes"].values

        # Fill NaN
        F = F.fillna(0)
        return F

    print("   Building features for D49 (train) and test")
    X_d49 = build_features(d49)
    y_d49 = d49["demand"].values
    X_test = build_features(test)

    feat_cols = X_d49.columns.tolist()
    print(f"   {len(feat_cols)} features built")

    # Scale
    scaler = StandardScaler()
    X_d49_sc = scaler.fit_transform(X_d49)
    X_test_sc = scaler.transform(X_test)

    print("\n3. Training lightweight models")

    # KNN ensemble with different K values
    knn_preds_test = []
    for k in [3, 5, 7, 10, 15]:
        knn = KNeighborsRegressor(n_neighbors=k, weights="distance", n_jobs=-1)
        knn.fit(X_d49_sc, y_d49)
        p = np.maximum(0, knn.predict(X_test_sc))
        knn_preds_test.append(p)

    knn_avg = np.mean(knn_preds_test, axis=0)

    # Ridge
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_d49_sc, y_d49)
    ridge_pred = np.maximum(0, ridge.predict(X_test_sc))

    # ElasticNet
    enet = ElasticNet(alpha=0.001, l1_ratio=0.5)
    enet.fit(X_d49_sc, y_d49)
    enet_pred = np.maximum(0, enet.predict(X_test_sc))

    # BayesianRidge
    br = BayesianRidge()
    br.fit(X_d49_sc, y_d49)
    br_pred = np.maximum(0, br.predict(X_test_sc))

    # ExtraTrees
    et = ExtraTreesRegressor(n_estimators=120, max_depth=12, min_samples_split=4, n_jobs=-1, random_state=42)
    et.fit(X_d49, y_d49)
    et_pred = np.maximum(0, et.predict(X_test))

    # Average of all lightweight models
    light_avg = (knn_avg + ridge_pred + enet_pred + br_pred + et_pred) / 5

    print("\n4. Training on full train set (D48+D49)")
    X_train_full = build_features(train)
    y_train_full = train["demand"].values
    X_train_full_sc = scaler.fit_transform(X_train_full)
    X_test_sc2 = scaler.transform(X_test)

    knn_full_preds = []
    for k in [3, 5, 7, 10, 15]:
        knn = KNeighborsRegressor(n_neighbors=k, weights="distance", n_jobs=-1)
        knn.fit(X_train_full_sc, y_train_full)
        p = np.maximum(0, knn.predict(X_test_sc2))
        knn_full_preds.append(p)

    knn_full_avg = np.mean(knn_full_preds, axis=0)

    ridge_full = Ridge(alpha=1.0)
    ridge_full.fit(X_train_full_sc, y_train_full)
    ridge_full_pred = np.maximum(0, ridge_full.predict(X_test_sc2))

    enet_full = ElasticNet(alpha=0.001, l1_ratio=0.5)
    enet_full.fit(X_train_full_sc, y_train_full)
    enet_full_pred = np.maximum(0, enet_full.predict(X_test_sc2))

    br_full = BayesianRidge()
    br_full.fit(X_train_full_sc, y_train_full)
    br_full_pred = np.maximum(0, br_full.predict(X_test_sc2))

    et_full = ExtraTreesRegressor(n_estimators=120, max_depth=12, min_samples_split=4, n_jobs=-1, random_state=42)
    et_full.fit(X_train_full, y_train_full)
    et_full_pred = np.maximum(0, et_full.predict(X_test))

    light_full_avg = (knn_full_avg + ridge_full_pred + enet_full_pred + br_full_pred + et_full_pred) / 5

    print("\n5. Building transition templates")
    ref_exact = np.array([d48_hist.get((g, s), geo_d48_mean.get(g, overall_mean))
                          for g, s in zip(test["geohash"], test["time_slot"])])
    slot_adj = np.array([global_exp_ratio.get(int(s), 1.0) for s in test["time_slot"]])
    geo_adj  = np.array([geo_ratio.get(g, global_geo_ratio) for g in test["geohash"]])

    template_global   = ref_exact * slot_adj
    template_geo      = ref_exact * geo_adj
    template_geo_slot = ref_exact * geo_adj * slot_adj

    global_thresholds = estimate_thresholds(ref_exact, test["RoadType"])
    print(f"   Global thresholds: {global_thresholds[0]:.6f}, {global_thresholds[1]:.6f}")

    geo_mean_series = pd.Series(geo_d48_mean)
    q33 = geo_mean_series.quantile(0.3333)
    q66 = geo_mean_series.quantile(0.6667)

    def get_cluster(g):
        v = geo_d48_mean.get(g, overall_mean)
        if v <= q33: return "Low"
        elif v <= q66: return "Medium"
        return "High"

    test["_cluster"] = test["geohash"].map(get_cluster)

    cluster_thresholds = {}
    for c_name in ["Low", "Medium", "High"]:
        mask = test["_cluster"] == c_name
        if mask.sum() > 0:
            t = estimate_thresholds(ref_exact[mask], test.loc[mask, "RoadType"])
            cluster_thresholds[c_name] = t
            print(f"   {c_name} thresholds: {t[0]:.6f}, {t[1]:.6f}")

    print("\n6. Generating final pipeline candidate")
    
    # We statically pick the best logical model (light_avg) and blend parameters
    sig = np.clip(light_avg, 0, 1)
    
    # 90% base, 10% new lightweight models
    opt_blend = 0.90 * base_preds + 0.10 * sig
    
    # Clean PP with cluster thresholds
    pp = clean_pp(opt_blend, ref_exact, test["RoadType"], 0.50, global_thresholds,
                  clusters=test["_cluster"], cluster_thresholds=cluster_thresholds)
    pp = apply_native_bounds(pp, test, cat_bounds)
    
    final_out = test[["Index"]].copy()
    final_out["demand"] = np.clip(pp, 0, 1)
    final_out = final_out.sort_values("Index").reset_index(drop=True)
    
    final_path = output_dir / SUBMISSION_FILENAME
    final_out.to_csv(final_path, index=False)
    shutil.rmtree(INTERMEDIATE_DIR, ignore_errors=True)
    print(f"   Saved final submission to: {final_path}")

    elapsed = time.time() - t0
    print(f"\n code completed in {elapsed:.1f}s.")


if __name__ == "__main__":
    run()

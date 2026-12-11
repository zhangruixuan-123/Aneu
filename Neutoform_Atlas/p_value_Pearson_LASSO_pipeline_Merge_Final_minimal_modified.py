import os as _path_os

_RESEARCH_ROOT = _path_os.environ.get(
    "ANEUDSAPILOT_RESEARCH_ROOT",
    _path_os.path.abspath(_path_os.path.join(_path_os.path.dirname(__file__), "..", "data", "research")),
)

#!/usr/bin/env python3



from pathlib import Path
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from scipy.stats import pearsonr
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list
from scipy.spatial.distance import squareform

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss


warnings.filterwarnings("ignore")



LABEL_PATH = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', '\u6570\u636e\u6c47\u603b', 'Interal', 'Train_Origin', 'Interal_Train_label.xlsx')
)

INPUT_DIR = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Neutoform_Atlas', 'Data', 'Z-score_p-value_Pearson_LASSO_Data', 'Interal', 'Origin', 'train', 'Merge_Final')
)

LASSO_ROOT = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Neutoform_Atlas', 'Data', 'Z-score_p-value_Pearson_LASSO_Data', 'Interal', 'Origin', 'train', 'Merge_LASSO')
)
PVALUE_ROOT = LASSO_ROOT / "_Intermediate_p_value"
PEARSON_ROOT = LASSO_ROOT / "_Intermediate_Pearson"
LASSO_DIAGNOSTIC_ROOT = LASSO_ROOT / "_Diagnostics_LASSO"

TARGET_COL = "intracranial_stent"
ID_COL = "ID"

TASK_SPECS = [
    {
        "base": "Interal_Train_Origin_WholeROI-Rad_MaxROI-Rad",
        "input_filename": "Interal_Train_Origin_WholeROI-Rad_MaxROI-Rad.csv",
        "display": "WholeROI-Rad + MaxROI-Rad",
    },
    {
        "base": "Interal_Train_Origin_WholeROI-Rad_MaxROI-Rad_PeriROI-Rad",
        "input_filename": "Interal_Train_Origin_WholeROI-Rad_MaxROI-Rad_PeriROI-Rad.csv",
        "display": "WholeROI-Rad + MaxROI-Rad + PeriROI-Rad",
    },
]


P_THRESHOLD = 0.05
CORR_THRESHOLD = 0.90

RANDOM_STATE = 42
CV_FOLDS = 10
N_LAMBDAS = 100

N_JOBS = 10
PATH_PROGRESS_EVERY = 10

CV_LAMBDA_CHUNK_SIZE = 10
CV_SLOW_FIT_SECONDS = 10.0

LAMBDA_MAX_VALUE = 1e3
LAMBDA_MIN_VALUE = 1e-1
MAX_ITER = 50000
TOL = 1e-5
COEF_EPS = 1e-12

ENCODING = "utf-8-sig"

CORR_CMAP = "viridis"

COLOR_POS = "#D55E00"
COLOR_NEG = "#0072B2"
COLOR_NS = "#B3B3B3"
COLOR_MIN = "#D55E00"
COLOR_1SE = "#0072B2"
COLOR_CV = "#009E73"
COLOR_ERROR = "#7F7F7F"
COLOR_PATH = "#4D4D4D"
COLOR_THRESHOLD = "#000000"

LASSO_COLOR_MIN = "#E64B35"
LASSO_COLOR_1SE = "#3C5488"
LASSO_COLOR_CV = "#4DBBD5"
LASSO_COLOR_ERROR = "#8491B4"
LASSO_COLOR_POS = "#E64B35"
LASSO_COLOR_NEG = "#3C5488"

FIG_W = 7.2
FIG_H = 5.6

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})



def build_tasks(input_dir=INPUT_DIR,
                pvalue_root=PVALUE_ROOT,
                pearson_root=PEARSON_ROOT,
                lasso_root=LASSO_ROOT):
    tasks = []

    for spec in TASK_SPECS:
        base = spec["base"]
        input_filename = spec["input_filename"]
        display = spec["display"]

        p_dir = pvalue_root / base
        pearson_dir = pearson_root / base
        lasso_dir = LASSO_DIAGNOSTIC_ROOT / base

        zscore_file = input_dir / input_filename

        pvalue_file = p_dir / f"{base}_p_value.csv"
        pearson_file = pearson_dir / f"{base}_p_value_Pearson.csv"

        lasso_min_file = lasso_root / f"{base}_LASSO_lambda_min.csv"
        lasso_1se_file = lasso_root / f"{base}_LASSO_lambda_1se.csv"

        tasks.append({
            "base": base,
            "display": display,
            "zscore_file": zscore_file,
            "p_dir": p_dir,
            "pvalue_file": pvalue_file,
            "pearson_dir": pearson_dir,
            "pearson_file": pearson_file,
            "lasso_dir": lasso_dir,
            "lasso_min_file": lasso_min_file,
            "lasso_1se_file": lasso_1se_file,
        })

    return tasks



def check_file(path: Path, description: str):
    if not path.exists():
        raise FileNotFoundError(f'{description} not found: {path}')
    if not path.is_file():
        raise FileNotFoundError(f'{description} is not a file: {path}')


def normalize_id(value):
    
    s = str(value).strip()

    if s.lower().endswith(".nii.gz"):
        s = s[:-7]
    elif s.lower().endswith(".nii"):
        s = s[:-4]

    return s.strip()


def save_figure(fig, output_dir: Path, basename: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{basename}.pdf")
    fig.savefig(output_dir / f"{basename}.svg")
    plt.close(fig)

def format_seconds(seconds):
    
    seconds = float(seconds)

    if seconds < 60:
        return f"{seconds:.1f} s"

    minutes, sec = divmod(seconds, 60)

    if minutes < 60:
        return f"{int(minutes)} min {sec:.1f} s"

    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)} h {int(minutes)} min {sec:.1f} s"



def read_label_table(label_path: Path) -> pd.DataFrame:
    check_file(label_path, 'Label file')

    label_df = pd.read_excel(label_path)

    if label_df.shape[1] < 2:
        raise ValueError('label.xlsx must contain an ID and a label column.')

    if label_df.columns[0] != ID_COL:
        label_df = label_df.rename(columns={label_df.columns[0]: ID_COL})

    if TARGET_COL not in label_df.columns:
        raise ValueError(
            f"Label file has no column named '{TARGET_COL}'. Current columns: {label_df.columns.tolist()}"
        )

    label_df = label_df[[ID_COL, TARGET_COL]].copy()
    label_df[ID_COL] = label_df[ID_COL].astype(str).str.strip()
    label_df["_match_id"] = label_df[ID_COL].map(normalize_id)

    if label_df["_match_id"].eq("").any():
        raise ValueError('Label file contains empty IDs.')

    if label_df["_match_id"].duplicated().any():
        dup = label_df.loc[
            label_df["_match_id"].duplicated(keep=False), "_match_id"
        ].tolist()
        raise ValueError(f'Label file contains duplicate IDs; examples: {dup[:20]}')

    y = pd.to_numeric(label_df[TARGET_COL], errors="coerce")
    y = y.replace([np.inf, -np.inf], np.nan)

    if y.isna().any():
        bad = label_df.loc[y.isna(), ID_COL].tolist()
        raise ValueError(
            f"'{TARGET_COL}' contains missing, nonnumeric, or infinite values; example IDs: {bad[:20]}"
        )

    unique_y = sorted(pd.unique(y).tolist())
    if unique_y != [0, 1]:
        raise ValueError(
            f"'{TARGET_COL}' must be 0 or 1; unique values: {unique_y}"
        )

    label_df[TARGET_COL] = y.astype(int)

    return label_df


def read_feature_table(path: Path) -> pd.DataFrame:
    check_file(path, 'Feature file')

    df = pd.read_csv(path, low_memory=False)

    if df.shape[1] < 2:
        raise ValueError(f'Feature file needs ID and at least one feature: {path}')

    if df.columns[0] != ID_COL:
        df = df.rename(columns={df.columns[0]: ID_COL})

    df[ID_COL] = df[ID_COL].astype(str).str.strip()
    df["_match_id"] = df[ID_COL].map(normalize_id)

    if df["_match_id"].eq("").any():
        raise ValueError(f'Feature file contains empty IDs: {path}')

    if df["_match_id"].duplicated().any():
        dup = df.loc[
            df["_match_id"].duplicated(keep=False), "_match_id"
        ].tolist()
        raise ValueError(f'Feature file contains duplicate IDs; examples: {dup[:20]}')

    feature_names = pd.Series([
        c for c in df.columns if c not in {ID_COL, "_match_id"}
    ])

    dup_features = feature_names[feature_names.duplicated()].tolist()
    if dup_features:
        raise ValueError(f'Duplicate feature names found; examples: {dup_features[:20]}')

    return df


def strict_merge_label_and_features(label_df, feature_df):
    label_ids = set(label_df["_match_id"])
    feature_ids = set(feature_df["_match_id"])

    if label_ids != feature_ids:
        missing_label = sorted(feature_ids - label_ids)
        missing_feature = sorted(label_ids - feature_ids)

        raise ValueError(
            f'Label and feature ID sets differ.\nFeature IDs missing from the label table: {len(missing_label)}, examples: {missing_label[:10]}\nLabel IDs missing from the feature table: {len(missing_feature)}, examples: {missing_feature[:10]}'
        )

    merged = feature_df.merge(
        label_df[["_match_id", TARGET_COL]],
        on="_match_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if merged["_match_id"].tolist() != feature_df["_match_id"].tolist():
        raise RuntimeError('ID order changed after merging.')

    feature_cols = [
        c for c in feature_df.columns
        if c not in {ID_COL, "_match_id"}
    ]

    X = merged[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    y = pd.to_numeric(merged[TARGET_COL], errors="coerce")
    y = y.replace([np.inf, -np.inf], np.nan)

    if y.isna().any():
        raise ValueError('The merged labels contain missing or invalid values.')

    return merged, X, y.astype(int), feature_cols


def impute_train_predictors(X: pd.DataFrame):
    
    X_imp = X.copy()
    records = []

    for col in X_imp.columns:
        s = pd.to_numeric(X_imp[col], errors="coerce")
        n_missing = int(s.isna().sum())

        if n_missing == 0:
            continue

        observed = s.dropna()

        if observed.empty:
            raise ValueError(f"Feature '{col}' contains only missing values and cannot be imputed.")

        unique_values = set(observed.unique().tolist())

        if unique_values.issubset({0, 1}):
            mode_values = observed.mode()
            fill_value = float(mode_values.iloc[0])
            strategy = "mode_binary"
        else:
            fill_value = float(observed.median())
            strategy = "median"

        X_imp[col] = s.fillna(fill_value)

        records.append({
            "feature": col,
            "n_missing_train": n_missing,
            "strategy": strategy,
            "fill_value_train": fill_value,
        })

    X_imp = X_imp.apply(pd.to_numeric, errors="coerce")
    if X_imp.isna().any().any():
        bad = X_imp.columns[X_imp.isna().any()].tolist()
        raise ValueError(f'Missing or nonnumeric feature values remain after imputation: {bad[:20]}')

    arr = X_imp.to_numpy(dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError('Features still contain NaN or Inf after imputation.')

    imputation_df = pd.DataFrame(
        records,
        columns=[
            "feature",
            "n_missing_train",
            "strategy",
            "fill_value_train",
        ],
    )

    return X_imp, imputation_df



def compute_univariate_pvalues(X: pd.DataFrame, y: pd.Series):
    y_array = y.to_numpy(dtype=np.float64)

    if np.std(y_array, ddof=0) == 0:
        raise ValueError('Label standard deviation is zero; univariate screening cannot run.')

    records = []

    for feature in X.columns:
        x = X[feature].to_numpy(dtype=np.float64)

        if np.std(x, ddof=0) == 0:
            r_value = 0.0
            p_value = 1.0
            status = "ZERO_VARIANCE"
        else:
            r_value, p_value = pearsonr(x, y_array)

            if not np.isfinite(r_value):
                r_value = 0.0
            if not np.isfinite(p_value):
                p_value = 1.0

            status = "OK"

        records.append({
            "feature": feature,
            "pearson_r": float(r_value),
            "abs_pearson_r": float(abs(r_value)),
            "p_value": float(p_value),
            "selected_p_lt_0.05": bool(p_value < P_THRESHOLD),
            "status": status,
        })

    stats = pd.DataFrame(records).sort_values(
        ["p_value", "abs_pearson_r"],
        ascending=[True, False],
    ).reset_index(drop=True)

    return stats


def plot_pvalue_volcano(stats_df, output_dir, display_name):
    p = stats_df["p_value"].to_numpy(dtype=float)
    r = stats_df["pearson_r"].to_numpy(dtype=float)

    y_axis = -np.log10(np.maximum(p, 1e-300))
    y_axis = np.clip(y_axis, 0, 50)

    sig = p < P_THRESHOLD
    sig_pos = sig & (r >= 0)
    sig_neg = sig & (r < 0)
    ns = ~sig

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

    ax.scatter(
        r[ns], y_axis[ns],
        s=11, alpha=0.45,
        color=COLOR_NS,
        edgecolors="none",
        label=f"p ≥ {P_THRESHOLD}",
    )

    ax.scatter(
        r[sig_pos], y_axis[sig_pos],
        s=16, alpha=0.80,
        color=COLOR_POS,
        edgecolors="none",
        label="p < 0.05, positive",
    )

    ax.scatter(
        r[sig_neg], y_axis[sig_neg],
        s=16, alpha=0.80,
        color=COLOR_NEG,
        edgecolors="none",
        label="p < 0.05, negative",
    )

    ax.axhline(
        -np.log10(P_THRESHOLD),
        color=COLOR_THRESHOLD,
        linestyle="--",
        linewidth=1.1,
    )

    ax.axvline(0, color="#666666", linewidth=0.7)

    ax.set_xlabel("Pearson correlation coefficient (r)")
    ax.set_ylabel(r"$-\log_{10}(p)$")
    ax.set_title(f"Univariate feature screening — {display_name}", pad=10)
    ax.legend(frameon=False)

    fig.tight_layout()
    save_figure(fig, output_dir, "pvalue_volcano")


def plot_top20_pvalue_features(stats_df, output_dir, display_name):
    top = stats_df.loc[
        stats_df["p_value"] < P_THRESHOLD
    ].head(20).copy()

    fig_height = max(4.8, 0.28 * max(len(top), 1) + 1.2)
    fig, ax = plt.subplots(figsize=(7.8, fig_height))

    if top.empty:
        ax.text(
            0.5, 0.5,
            "No feature satisfied p < 0.05",
            ha="center", va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
    else:
        top = top.sort_values("pearson_r", ascending=True)

        colors = [
            COLOR_POS if value >= 0 else COLOR_NEG
            for value in top["pearson_r"]
        ]

        ax.barh(
            top["feature"],
            top["pearson_r"],
            color=colors,
            edgecolor="white",
            linewidth=0.4,
        )

        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set_xlabel("Pearson correlation coefficient (r)")
        ax.set_ylabel("Feature")
        ax.set_title(
            f"Top {len(top)} univariate associations — {display_name}",
            pad=10,
        )

        handles = [
            Patch(color=COLOR_POS, label="Positive"),
            Patch(color=COLOR_NEG, label="Negative"),
        ]
        ax.legend(handles=handles, frameon=False)

    fig.tight_layout()
    save_figure(
        fig,
        output_dir,
        "top20_significant_features_pearson_r"
    )


def run_pvalue_stage(label_df, task):
    task["p_dir"].mkdir(parents=True, exist_ok=True)

    feature_df = read_feature_table(task["zscore_file"])
    merged, X, y, feature_cols = strict_merge_label_and_features(
        label_df, feature_df
    )

    X_imp, imputation_df = impute_train_predictors(X)

    imputation_path = (
        task["p_dir"] / f"{task['base']}_imputation_parameters.csv"
    )
    imputation_df.to_csv(
        imputation_path,
        index=False,
        encoding=ENCODING,
        float_format="%.10g",
    )

    stats = compute_univariate_pvalues(X_imp, y)

    stats_path = (
        task["p_dir"] / f"{task['base']}_Zscore_p_value_statistics.csv"
    )
    stats.to_csv(
        stats_path,
        index=False,
        encoding=ENCODING,
        float_format="%.10g",
    )

    selected_features = stats.loc[
        stats["p_value"] < P_THRESHOLD, "feature"
    ].tolist()

    if len(selected_features) == 0:
        raise ValueError(
            f"{task['display']}: no features meet p < {P_THRESHOLD}。"
        )

    out_df = pd.concat(
        [
            merged[[ID_COL]].reset_index(drop=True),
            X_imp[selected_features].reset_index(drop=True),
        ],
        axis=1,
    )

    out_df.to_csv(
        task["pvalue_file"],
        index=False,
        encoding=ENCODING,
        float_format="%.10f",
    )

    plot_pvalue_volcano(
        stats,
        task["p_dir"],
        task["display"],
    )

    plot_top20_pvalue_features(
        stats,
        task["p_dir"],
        task["display"],
    )

    return {
        "pvalue_input_features": int(len(feature_cols)),
        "pvalue_selected_features": int(len(selected_features)),
        "imputed_features": int(len(imputation_df)),
        "positive_count": int((y == 1).sum()),
        "negative_count": int((y == 0).sum()),
    }



def correlation_matrix_abs(X: pd.DataFrame):
    corr = X.corr(method="pearson").abs()
    corr = corr.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    corr = corr.clip(lower=0.0, upper=1.0)
    np.fill_diagonal(corr.values, 1.0)
    return corr


def pearson_greedy_filter(X: pd.DataFrame):
    
    stds = X.std(axis=0, ddof=0)
    zero_std_cols = stds.index[stds == 0].tolist()

    X_nonconstant = X.drop(columns=zero_std_cols)

    if X_nonconstant.shape[1] == 0:
        raise ValueError('No features remain for Pearson correlation filtering after constant columns were removed.')

    corr = correlation_matrix_abs(X_nonconstant)

    upper = corr.where(
        np.triu(np.ones(corr.shape), k=1).astype(bool)
    )

    to_drop = [
        column for column in upper.columns
        if (upper[column] > CORR_THRESHOLD).any()
    ]

    selected = [
        column for column in X_nonconstant.columns
        if column not in to_drop
    ]

    removed_records = []
    for removed_feature in to_drop:
        high = upper.index[
            upper[removed_feature] > CORR_THRESHOLD
        ].tolist()

        if high:
            correlations = upper.loc[high, removed_feature]
            strongest_feature = correlations.idxmax()
            strongest_r = float(correlations.loc[strongest_feature])
        else:
            strongest_feature = ""
            strongest_r = np.nan

        removed_records.append({
            "removed_feature": removed_feature,
            "earlier_correlated_feature": strongest_feature,
            "max_abs_pearson_r_with_earlier_feature": strongest_r,
            "threshold": CORR_THRESHOLD,
        })

    removed_df = pd.DataFrame(
        removed_records,
        columns=[
            "removed_feature",
            "earlier_correlated_feature",
            "max_abs_pearson_r_with_earlier_feature",
            "threshold",
        ],
    )

    return X_nonconstant, corr, selected, zero_std_cols, removed_df


def calc_corr_figsize(n_features):
    if n_features <= 30:
        return 8.0
    if n_features <= 80:
        return 10.0
    if n_features <= 200:
        return 12.5
    if n_features <= 500:
        return 15.0
    return 18.0


def make_linkage_from_abs_corr(corr: pd.DataFrame):
    if corr.shape[0] < 2:
        return None

    distance = 1.0 - corr
    distance = distance.clip(lower=0.0, upper=1.0)
    np.fill_diagonal(distance.values, 0.0)

    condensed = squareform(distance.values, checks=False)
    condensed = np.clip(condensed, 0.0, None)

    return linkage(condensed, method="average")


def plot_complete_heatmap(
    X,
    features,
    output_dir,
    basename,
    title,
):
    if len(features) == 0:
        return

    corr = correlation_matrix_abs(X[features])
    n = len(features)
    size = calc_corr_figsize(n)

    fig, ax = plt.subplots(figsize=(size, size))

    im = ax.imshow(
        corr.to_numpy(dtype=float),
        cmap=CORR_CMAP,
        vmin=0,
        vmax=1,
        interpolation="nearest",
        aspect="equal",
        rasterized=True,
    )

    if n <= 60:
        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels(features, rotation=90, fontsize=5)
        ax.set_yticklabels(features, fontsize=5)
    else:
        ax.set_xticks([])
        ax.set_yticks([])

    ax.set_xlabel(f"{n} features")
    ax.set_ylabel(f"{n} features")
    ax.set_title(title, pad=14)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Absolute Pearson correlation |r|")

    fig.subplots_adjust(top=0.91)

    save_figure(fig, output_dir, basename)


def plot_complete_clustermap(
    X,
    features,
    output_dir,
    basename,
    title,
):
    
    if len(features) == 0:
        return

    corr = correlation_matrix_abs(X[features])
    n = len(features)

    if n == 1:
        plot_complete_heatmap(
            X, features, output_dir, basename, title
        )
        return

    Z = make_linkage_from_abs_corr(corr)
    order = leaves_list(Z).astype(int)

    ordered_features = [features[i] for i in order]
    corr_ordered = corr.iloc[order, order]

    pd.DataFrame({
        "cluster_order": np.arange(1, n + 1),
        "feature": ordered_features,
    }).to_csv(
        output_dir / f"{basename}_feature_order.csv",
        index=False,
        encoding=ENCODING,
    )

    size = calc_corr_figsize(n)

    fig = plt.figure(figsize=(size, size))
    gs = fig.add_gridspec(
        2, 3,
        width_ratios=[1.15, 8.0, 0.35],
        height_ratios=[1.15, 8.0],
        wspace=0.03,
        hspace=0.03,
    )

    ax_top = fig.add_subplot(gs[0, 1])
    ax_left = fig.add_subplot(gs[1, 0])
    ax_heat = fig.add_subplot(gs[1, 1])
    ax_cbar = fig.add_subplot(gs[1, 2])

    dendrogram(
        Z,
        ax=ax_top,
        no_labels=True,
        color_threshold=0,
        above_threshold_color="#000000",
        link_color_func=lambda _: "#000000",
    )
    for collection in ax_top.collections:
        collection.set_linewidth(0.25)
    ax_top.set_axis_off()

    dendrogram(
        Z,
        ax=ax_left,
        orientation="left",
        no_labels=True,
        color_threshold=0,
        above_threshold_color="#000000",
        link_color_func=lambda _: "#000000",
    )
    for collection in ax_left.collections:
        collection.set_linewidth(0.25)
    ax_left.set_axis_off()

    im = ax_heat.imshow(
        corr_ordered.to_numpy(dtype=float),
        cmap=CORR_CMAP,
        vmin=0,
        vmax=1,
        interpolation="nearest",
        aspect="equal",
        rasterized=True,
    )

    if n <= 60:
        ax_heat.set_xticks(np.arange(n))
        ax_heat.set_yticks(np.arange(n))
        ax_heat.set_xticklabels(
            ordered_features, rotation=90, fontsize=5
        )
        ax_heat.set_yticklabels(
            ordered_features, fontsize=5
        )
    else:
        ax_heat.set_xticks([])
        ax_heat.set_yticks([])

    ax_heat.set_xlabel(f"{n} features")
    ax_heat.set_ylabel(f"{n} features")

    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_label("Absolute Pearson correlation |r|")

    fig.subplots_adjust(
        top=0.90,
        left=0.05,
        right=0.95,
        bottom=0.05,
    )
    fig.suptitle(title, y=0.975, fontsize=10.5)

    save_figure(fig, output_dir, basename)


def run_pearson_stage(task):
    task["pearson_dir"].mkdir(parents=True, exist_ok=True)

    feature_df = read_feature_table(task["pvalue_file"])

    feature_cols = [
        c for c in feature_df.columns
        if c not in {ID_COL, "_match_id"}
    ]

    X = feature_df[feature_cols].apply(
        pd.to_numeric, errors="coerce"
    )
    X = X.replace([np.inf, -np.inf], np.nan)

    if X.isna().any().any():
        bad = X.columns[X.isna().any()].tolist()
        raise ValueError(
            f'Pearson input still contains missing or nonnumeric values: {bad[:20]}'
        )

    X_nonconstant, corr_before, selected_features, zero_std_cols, removed_df = (
        pearson_greedy_filter(X)
    )

    if len(selected_features) == 0:
        raise ValueError('No features remain after Pearson correlation filtering.')

    out_df = feature_df[
        [ID_COL] + selected_features
    ].copy()

    out_df.to_csv(
        task["pearson_file"],
        index=False,
        encoding=ENCODING,
        float_format="%.10f",
    )

    pd.DataFrame({
        "removed_constant_feature": zero_std_cols
    }).to_csv(
        task["pearson_dir"] / f"{task['base']}_Pearson_removed_constant_features.csv",
        index=False,
        encoding=ENCODING,
    )

    removed_df.to_csv(
        task["pearson_dir"] / f"{task['base']}_Pearson_removed_high_correlation_features.csv",
        index=False,
        encoding=ENCODING,
        float_format="%.10g",
    )

    before_features = X_nonconstant.columns.tolist()

    plot_complete_clustermap(
        X_nonconstant,
        before_features,
        task["pearson_dir"],
        "Before_Pearson_Clustermap",
        (
            f"Before Pearson redundancy filtering — {task['display']}\n"
            f"All {len(before_features)} features; |r| scale 0–1"
        ),
    )

    plot_complete_heatmap(
        X_nonconstant,
        before_features,
        task["pearson_dir"],
        "Before_Pearson_Heatmap",
        (
            f"Before Pearson redundancy filtering — {task['display']}\n"
            f"All {len(before_features)} features"
        ),
    )

    plot_complete_clustermap(
        X_nonconstant,
        selected_features,
        task["pearson_dir"],
        "Filtered_Pearson_Clustermap",
        (
            f"After Pearson redundancy filtering — {task['display']}\n"
            f"All {len(selected_features)} retained features; |r| ≤ {CORR_THRESHOLD}"
        ),
    )

    plot_complete_heatmap(
        X_nonconstant,
        selected_features,
        task["pearson_dir"],
        "Filtered_Pearson_Heatmap",
        (
            f"After Pearson redundancy filtering — {task['display']}\n"
            f"All {len(selected_features)} retained features"
        ),
    )

    summary = pd.DataFrame({
        "metric": [
            "input_features",
            "constant_features_removed",
            "high_correlation_features_removed",
            "remaining_features",
            "absolute_correlation_threshold",
        ],
        "value": [
            len(feature_cols),
            len(zero_std_cols),
            len(removed_df),
            len(selected_features),
            CORR_THRESHOLD,
        ],
    })

    summary.to_csv(
        task["pearson_dir"] / f"{task['base']}_Pearson_summary.csv",
        index=False,
        encoding=ENCODING,
    )

    return {
        "pearson_input_features": int(len(feature_cols)),
        "pearson_constant_removed": int(len(zero_std_cols)),
        "pearson_high_corr_removed": int(len(removed_df)),
        "pearson_selected_features": int(len(selected_features)),
    }



def make_lambda_grid():
    return np.logspace(
        np.log10(LAMBDA_MAX_VALUE),
        np.log10(LAMBDA_MIN_VALUE),
        N_LAMBDAS,
    ).astype(float)


def fit_lasso(X, y, lambda_value):
    model = LogisticRegression(
        penalty="l1",
        C=1.0 / float(lambda_value),
        solver="liblinear",
        max_iter=MAX_ITER,
        tol=TOL,
        random_state=RANDOM_STATE,
        class_weight=None,
    )
    model.fit(X, y)
    return model


def _cv_lambda_chunk_worker(
    fold_idx,
    lambda_start,
    lambda_end,
    train_idx,
    val_idx,
    X,
    y,
    lambdas,
):
    
    chunk_t0 = time.perf_counter()

    X_train = X[train_idx]
    X_val = X[val_idx]
    y_train = y[train_idx]
    y_val = y[val_idx]

    n_chunk = lambda_end - lambda_start
    losses = np.zeros(n_chunk, dtype=float)
    fit_times = np.zeros(n_chunk, dtype=float)
    n_iters = np.zeros(n_chunk, dtype=int)

    for local_idx, lambda_idx in enumerate(range(lambda_start, lambda_end)):
        lambda_value = float(lambdas[lambda_idx])

        fit_t0 = time.perf_counter()
        model = fit_lasso(X_train, y_train, lambda_value)
        fit_times[local_idx] = time.perf_counter() - fit_t0

        prob = model.predict_proba(X_val)[:, 1]
        losses[local_idx] = log_loss(y_val, prob, labels=[0, 1])

        try:
            n_iters[local_idx] = int(np.asarray(model.n_iter_).ravel()[0])
        except Exception:
            n_iters[local_idx] = -1

    chunk_elapsed = time.perf_counter() - chunk_t0
    slowest_local_idx = int(np.argmax(fit_times))
    slowest_lambda_idx = lambda_start + slowest_local_idx

    return {
        "fold_idx": int(fold_idx),
        "lambda_start": int(lambda_start),
        "lambda_end": int(lambda_end),
        "losses": losses,
        "fit_times": fit_times,
        "n_iters": n_iters,
        "chunk_elapsed": float(chunk_elapsed),
        "slowest_lambda_idx": int(slowest_lambda_idx),
        "slowest_fit_sec": float(fit_times[slowest_local_idx]),
        "slowest_n_iter": int(n_iters[slowest_local_idx]),
    }

def cross_validate_lasso(X, y, lambdas):
    
    if len(y) < CV_FOLDS:
        raise ValueError(f'Sample count: {len(y)} < CV_FOLDS={CV_FOLDS}。')

    class_counts = np.bincount(y, minlength=2)
    if np.min(class_counts) < CV_FOLDS:
        raise ValueError(
            f'Smallest class size: {np.min(class_counts)} < {CV_FOLDS}; cannot run 10-fold stratified cross-validation.'
        )

    skf = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    splits = list(skf.split(X, y))

    n_lambdas = len(lambdas)
    total_fits = CV_FOLDS * n_lambdas
    loss_matrix = np.zeros((n_lambdas, CV_FOLDS), dtype=float)

    worker_count = min(N_JOBS, os.cpu_count() or 1)

    chunks = []
    for lambda_start in range(0, n_lambdas, CV_LAMBDA_CHUNK_SIZE):
        lambda_end = min(lambda_start + CV_LAMBDA_CHUNK_SIZE, n_lambdas)
        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            chunks.append(
                (fold_idx, lambda_start, lambda_end, train_idx, val_idx)
            )

    total_chunks = len(chunks)

    print(
        f"      [CV] {CV_FOLDS}-fold × {n_lambdas} lambdas "
        f"= {total_fits} fits | chunk={CV_LAMBDA_CHUNK_SIZE} "
        f"| tasks={total_chunks} | workers={worker_count}",
        flush=True,
    )

    cv_start_time = time.perf_counter()
    completed_chunks = 0
    completed_fits = 0
    slow_records = []

    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        future_map = {}

        for fold_idx, lambda_start, lambda_end, train_idx, val_idx in chunks:
            future = executor.submit(
                _cv_lambda_chunk_worker,
                fold_idx,
                lambda_start,
                lambda_end,
                train_idx,
                val_idx,
                X,
                y,
                lambdas,
            )
            future_map[future] = (fold_idx, lambda_start, lambda_end)

        for future in as_completed(future_map):
            result = future.result()

            fold_idx = result["fold_idx"]
            lambda_start = result["lambda_start"]
            lambda_end = result["lambda_end"]

            loss_matrix[lambda_start:lambda_end, fold_idx] = result["losses"]

            completed_chunks += 1
            completed_fits += lambda_end - lambda_start
            elapsed_total = time.perf_counter() - cv_start_time

            slowest_idx = result["slowest_lambda_idx"]
            slowest_lambda = float(lambdas[slowest_idx])

            print(
                f"      [CV] {completed_fits:>4}/{total_fits} fits "
                f"| chunk {completed_chunks:>3}/{total_chunks} "
                f"| Fold {fold_idx + 1:>2}/{CV_FOLDS} "
                f"| λ[{lambda_start + 1:>3}:{lambda_end:>3}] "
                f"| chunk={result['chunk_elapsed']:>7.1f}s "
                f"| slowest λ={slowest_lambda:.3g} "
                f"({result['slowest_fit_sec']:.1f}s, "
                f"n_iter={result['slowest_n_iter']}) "
                f"| elapsed={elapsed_total:>7.1f}s",
                flush=True,
            )

            for local_idx, fit_sec in enumerate(result["fit_times"]):
                if float(fit_sec) >= CV_SLOW_FIT_SECONDS:
                    lambda_idx = lambda_start + local_idx
                    slow_records.append({
                        "fold": fold_idx + 1,
                        "lambda_index": lambda_idx + 1,
                        "lambda": float(lambdas[lambda_idx]),
                        "C": float(1.0 / lambdas[lambda_idx]),
                        "fit_time_sec": float(fit_sec),
                        "n_iter": int(result["n_iters"][local_idx]),
                    })

    mean_loss = loss_matrix.mean(axis=1)
    sd_loss = loss_matrix.std(axis=1, ddof=1)
    se_loss = sd_loss / np.sqrt(CV_FOLDS)

    cv_elapsed = time.perf_counter() - cv_start_time

    print(
        f"      [CV] Completed in {format_seconds(cv_elapsed)}",
        flush=True,
    )

    if slow_records:
        slow_df = pd.DataFrame(slow_records).sort_values(
            "fit_time_sec", ascending=False
        )
        print(
            f"      [CV] WARNING: {len(slow_df)} fits took "
            f">= {CV_SLOW_FIT_SECONDS:.1f}s.",
            flush=True,
        )
        print(
            "      [CV] Slowest fits:\n"
            + slow_df.head(10).to_string(index=False),
            flush=True,
        )

    return loss_matrix, mean_loss, se_loss, cv_elapsed


def select_lambda_min_and_1se(lambdas, mean_loss, se_loss):
    idx_min = int(np.argmin(mean_loss))
    lambda_min = float(lambdas[idx_min])

    threshold_1se = float(
        mean_loss[idx_min] + se_loss[idx_min]
    )

    candidates = np.where(
        mean_loss <= threshold_1se
    )[0]

    if len(candidates) == 0:
        idx_1se = idx_min
    else:
        idx_1se = int(candidates[0])

    lambda_1se = float(lambdas[idx_1se])

    return (
        lambda_min,
        lambda_1se,
        idx_min,
        idx_1se,
        threshold_1se,
    )


def _coefficient_path_worker(
    lambda_idx,
    lambda_value,
    X,
    y,
):
    
    t0 = time.perf_counter()

    model = fit_lasso(
        X,
        y,
        lambda_value,
    )

    coef = model.coef_.ravel().astype(float, copy=True)

    elapsed = time.perf_counter() - t0

    return lambda_idx, coef, elapsed


def coefficient_path_all_features(X, y, lambdas):
    
    n_lambdas = len(lambdas)
    n_features = X.shape[1]

    coef_path = np.zeros(
        (n_lambdas, n_features),
        dtype=float,
    )

    worker_count = min(
        N_JOBS,
        n_lambdas,
        os.cpu_count() or 1,
    )

    print(
        f"      [PATH] {n_lambdas} full-Train lambda fits | "
        f"parallel workers = {worker_count}",
        flush=True,
    )

    path_start = time.perf_counter()
    completed = 0

    with ProcessPoolExecutor(
        max_workers=worker_count
    ) as executor:

        future_map = {}

        for lambda_idx, lambda_value in enumerate(lambdas):
            future = executor.submit(
                _coefficient_path_worker,
                lambda_idx,
                float(lambda_value),
                X,
                y,
            )

            future_map[future] = lambda_idx

        for future in as_completed(future_map):
            lambda_idx, coef, fit_elapsed = future.result()

            coef_path[lambda_idx, :] = coef
            completed += 1

            if (
                completed == 1
                or completed % PATH_PROGRESS_EVERY == 0
                or completed == n_lambdas
            ):
                elapsed_total = time.perf_counter() - path_start

                print(
                    f"      [PATH] {completed:>3}/{n_lambdas} lambdas completed "
                    f"| elapsed = {elapsed_total:>7.1f} s",
                    flush=True,
                )

    path_elapsed = time.perf_counter() - path_start

    print(
        f"      [PATH] Completed in {format_seconds(path_elapsed)}",
        flush=True,
    )

    return coef_path, path_elapsed

def selected_coef_series(model, feature_names):
    coef = pd.Series(
        model.coef_.ravel(),
        index=feature_names,
        dtype=float,
    )

    selected = coef[
        np.abs(coef.values) > COEF_EPS
    ].copy()

    selected = selected.reindex(
        selected.abs().sort_values(
            ascending=False
        ).index
    )

    return coef, selected


def plot_lasso_coefficient_path(
    lambdas,
    coef_path,
    feature_names,
    idx_min,
    idx_1se,
    lambda_min,
    lambda_1se,
    output_dir,
    display_name,
):
    log_lambda = np.log10(lambdas)

    fig, ax = plt.subplots(figsize=(7.4, 5.7))

    for i in range(len(feature_names)):
        ax.plot(
            log_lambda,
            coef_path[:, i],
            linewidth=0.8,
            alpha=0.65,
        )

    ax.axvline(
        log_lambda[idx_min],
        color=LASSO_COLOR_MIN,
        linestyle="--",
        linewidth=1.5,
        label=rf"$\lambda_{{min}}$ = {lambda_min:.4g}",
    )

    ax.axvline(
        log_lambda[idx_1se],
        color=LASSO_COLOR_1SE,
        linestyle="--",
        linewidth=1.5,
        label=rf"$\lambda_{{1se}}$ = {lambda_1se:.4g}",
    )

    ax.set_xlabel(r"$\log_{10}(\lambda)$")
    ax.set_ylabel("Logistic LASSO coefficient")
    ax.set_title(
        f"Logistic LASSO coefficient paths — {display_name}",
        pad=10,
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.15)

    fig.tight_layout()
    save_figure(
        fig,
        output_dir,
        "LASSO_coefficient_path"
    )


def plot_lasso_weights(
    selected_coef,
    lambda_label,
    lambda_value,
    output_dir,
    display_name,
):
    fig_height = max(
        4.8,
        0.25 * max(len(selected_coef), 1) + 1.5
    )

    fig, ax = plt.subplots(
        figsize=(8.0, fig_height)
    )

    if selected_coef.empty:
        ax.text(
            0.5, 0.5,
            f"No non-zero feature at lambda_{lambda_label}",
            ha="center", va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
    else:
        plot_coef = selected_coef.sort_values()

        colors = [
            LASSO_COLOR_POS if value >= 0 else LASSO_COLOR_NEG
            for value in plot_coef.values
        ]

        ax.barh(
            plot_coef.index,
            plot_coef.values,
            color=colors,
            edgecolor="white",
            linewidth=0.4,
        )

        ax.axvline(
            0,
            color="black",
            linewidth=0.8,
        )

        ax.set_xlabel("Logistic LASSO coefficient")
        ax.set_ylabel("Feature")
        ax.set_title(
            (
                rf"Feature weights at $\lambda_{{{lambda_label}}}$ "
                rf"= {lambda_value:.4g} — {display_name}"
            ),
            pad=10,
        )

        handles = [
            Patch(color=LASSO_COLOR_POS, label="Positive"),
            Patch(color=LASSO_COLOR_NEG, label="Negative"),
        ]
        ax.legend(
            handles=handles,
            frameon=False,
        )

    fig.tight_layout()
    save_figure(
        fig,
        output_dir,
        f"Logistic_LASSO_feature_weights_lambda_{lambda_label}"
    )


def plot_lasso_cv_logloss(
    lambdas,
    mean_loss,
    se_loss,
    idx_min,
    idx_1se,
    lambda_min,
    lambda_1se,
    n_min,
    n_1se,
    output_dir,
    display_name,
):
    log_lambda = np.log10(lambdas)

    fig, ax = plt.subplots(figsize=(7.4, 5.7))

    ax.errorbar(
        log_lambda,
        mean_loss,
        yerr=se_loss,
        fmt="o-",
        markersize=2.7,
        linewidth=1.0,
        color=LASSO_COLOR_CV,
        ecolor=LASSO_COLOR_ERROR,
        elinewidth=0.7,
        capsize=1.5,
        label="Mean log loss ± SE",
    )

    ax.axvline(
        log_lambda[idx_min],
        color=LASSO_COLOR_MIN,
        linestyle="--",
        linewidth=1.5,
        label=(
            rf"$\lambda_{{min}}$ = {lambda_min:.4g} "
            f"({n_min} features)"
        ),
    )

    ax.axvline(
        log_lambda[idx_1se],
        color=LASSO_COLOR_1SE,
        linestyle="--",
        linewidth=1.5,
        label=(
            rf"$\lambda_{{1se}}$ = {lambda_1se:.4g} "
            f"({n_1se} features)"
        ),
    )

    ax.set_xlabel(r"$\log_{10}(\lambda)$")
    ax.set_ylabel("Mean cross-validated log loss")
    ax.set_title(
        f"10-fold cross-validation — {display_name}",
        pad=10,
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.15)

    fig.tight_layout()
    save_figure(
        fig,
        output_dir,
        "Logistic_LASSO_cv_logloss"
    )


def run_lasso_stage(label_df, task):
    task["lasso_dir"].mkdir(
        parents=True,
        exist_ok=True
    )

    feature_df = read_feature_table(
        task["pearson_file"]
    )

    merged, X_df, y_series, feature_cols = (
        strict_merge_label_and_features(
            label_df,
            feature_df,
        )
    )

    if X_df.isna().any().any():
        bad = X_df.columns[
            X_df.isna().any()
        ].tolist()
        raise ValueError(
            f'LASSO input contains missing values: {bad[:20]}'
        )

    arr = X_df.to_numpy(dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError('LASSO input contains NaN or Inf.')

    stds = X_df.std(axis=0, ddof=0)
    zero_std_cols = stds.index[
        stds == 0
    ].tolist()

    X_df = X_df.drop(
        columns=zero_std_cols
    )

    if X_df.shape[1] == 0:
        raise ValueError(
            'No LASSO input features remain after constant columns were removed.'
        )

    feature_names = X_df.columns.tolist()
    X = X_df.to_numpy(dtype=np.float64)
    y = y_series.to_numpy(dtype=int)

    lambdas = make_lambda_grid()

    loss_matrix, mean_loss, se_loss, cv_elapsed = (
        cross_validate_lasso(
            X,
            y,
            lambdas,
        )
    )

    (
        lambda_min,
        lambda_1se,
        idx_min,
        idx_1se,
        threshold_1se,
    ) = select_lambda_min_and_1se(
        lambdas,
        mean_loss,
        se_loss,
    )

    print(
        f"      [CV] lambda_min  = {lambda_min:.10g} "
        f"| mean log loss = {mean_loss[idx_min]:.6f}",
        flush=True,
    )
    print(
        f"      [CV] lambda_1se  = {lambda_1se:.10g} "
        f"| mean log loss = {mean_loss[idx_1se]:.6f}",
        flush=True,
    )

    model_min = fit_lasso(
        X, y, lambda_min
    )
    model_1se = fit_lasso(
        X, y, lambda_1se
    )

    coef_min, selected_min = (
        selected_coef_series(
            model_min,
            feature_names,
        )
    )
    coef_1se, selected_1se = (
        selected_coef_series(
            model_1se,
            feature_names,
        )
    )

    out_min = pd.concat(
        [
            merged[[ID_COL]].reset_index(drop=True),
            X_df[selected_min.index.tolist()].reset_index(drop=True),
        ],
        axis=1,
    )

    out_1se = pd.concat(
        [
            merged[[ID_COL]].reset_index(drop=True),
            X_df[selected_1se.index.tolist()].reset_index(drop=True),
        ],
        axis=1,
    )

    out_min.to_csv(
        task["lasso_min_file"],
        index=False,
        encoding=ENCODING,
        float_format="%.10f",
    )

    out_1se.to_csv(
        task["lasso_1se_file"],
        index=False,
        encoding=ENCODING,
        float_format="%.10f",
    )

    coef_path, path_elapsed = coefficient_path_all_features(
        X, y, lambdas
    )

    coef_path_df = pd.DataFrame(
        coef_path,
        columns=feature_names,
    )
    coef_path_df.insert(0, "lambda", lambdas)
    coef_path_df.insert(
        1, "log10_lambda", np.log10(lambdas)
    )
    coef_path_df.to_csv(
        task["lasso_dir"] / f"{task['base']}_LASSO_coefficient_path.csv",
        index=False,
        encoding=ENCODING,
        float_format="%.10g",
    )

    coef_table = pd.DataFrame({
        "feature": feature_names,
        "coef_lambda_min": coef_min.reindex(feature_names).values,
        "coef_lambda_1se": coef_1se.reindex(feature_names).values,
        "selected_lambda_min": (
            np.abs(coef_min.reindex(feature_names).values) > COEF_EPS
        ),
        "selected_lambda_1se": (
            np.abs(coef_1se.reindex(feature_names).values) > COEF_EPS
        ),
    })

    coef_table["abs_coef_lambda_min"] = np.abs(
        coef_table["coef_lambda_min"]
    )
    coef_table["abs_coef_lambda_1se"] = np.abs(
        coef_table["coef_lambda_1se"]
    )

    coef_table = coef_table.sort_values(
        [
            "selected_lambda_1se",
            "abs_coef_lambda_1se",
            "abs_coef_lambda_min",
        ],
        ascending=[False, False, False],
    )

    coef_table.to_csv(
        task["lasso_dir"] / f"{task['base']}_LASSO_coefficients.csv",
        index=False,
        encoding=ENCODING,
        float_format="%.10g",
    )

    lambda_summary = pd.DataFrame({
        "lambda_type": ["lambda_min", "lambda_1se"],
        "lambda_value": [lambda_min, lambda_1se],
        "C_value": [1.0 / lambda_min, 1.0 / lambda_1se],
        "mean_log_loss": [
            mean_loss[idx_min],
            mean_loss[idx_1se],
        ],
        "se_at_lambda": [
            se_loss[idx_min],
            se_loss[idx_1se],
        ],
        "selected_feature_count": [
            len(selected_min),
            len(selected_1se),
        ],
        "threshold_1se": [
            threshold_1se,
            threshold_1se,
        ],
    })

    lambda_summary.to_csv(
        task["lasso_dir"] / f"{task['base']}_LASSO_lambda_summary.csv",
        index=False,
        encoding=ENCODING,
        float_format="%.10g",
    )

    pd.DataFrame({
        "removed_constant_feature": zero_std_cols
    }).to_csv(
        task["lasso_dir"] / f"{task['base']}_LASSO_removed_constant_features.csv",
        index=False,
        encoding=ENCODING,
    )

    plot_lasso_coefficient_path(
        lambdas,
        coef_path,
        feature_names,
        idx_min,
        idx_1se,
        lambda_min,
        lambda_1se,
        task["lasso_dir"],
        task["display"],
    )

    plot_lasso_weights(
        selected_min,
        "min",
        lambda_min,
        task["lasso_dir"],
        task["display"],
    )

    plot_lasso_weights(
        selected_1se,
        "1se",
        lambda_1se,
        task["lasso_dir"],
        task["display"],
    )

    plot_lasso_cv_logloss(
        lambdas,
        mean_loss,
        se_loss,
        idx_min,
        idx_1se,
        lambda_min,
        lambda_1se,
        len(selected_min),
        len(selected_1se),
        task["lasso_dir"],
        task["display"],
    )

    return {
        "lasso_input_features": int(len(feature_names)),
        "lambda_min": float(lambda_min),
        "lambda_1se": float(lambda_1se),
        "lasso_features_lambda_min": int(len(selected_min)),
        "lasso_features_lambda_1se": int(len(selected_1se)),
        "mean_logloss_lambda_min": float(mean_loss[idx_min]),
        "mean_logloss_lambda_1se": float(mean_loss[idx_1se]),
        "lasso_cv_time_sec": float(cv_elapsed),
        "lasso_coefficient_path_time_sec": float(path_elapsed),
    }



def run_pipeline(
    label_path=LABEL_PATH,
    input_dir=INPUT_DIR,
    pvalue_root=PVALUE_ROOT,
    pearson_root=PEARSON_ROOT,
    lasso_root=LASSO_ROOT,
):
    label_df = read_label_table(label_path)

    tasks = build_tasks(
        input_dir=input_dir,
        pvalue_root=pvalue_root,
        pearson_root=pearson_root,
        lasso_root=lasso_root,
    )

    print("=" * 118)
    print("p-value -> Pearson redundancy filtering -> Logistic LASSO")
    print("=" * 118)
    print(f"Label file : {label_path}")
    print(f"Target     : {TARGET_COL}")
    print(f"Samples    : {len(label_df)}")
    print(
        f"Positive   : {int((label_df[TARGET_COL] == 1).sum())} | "
        f"Negative: {int((label_df[TARGET_COL] == 0).sum())}"
    )
    print(f"p threshold: {P_THRESHOLD}")
    print(f"|r| threshold: {CORR_THRESHOLD}")
    print(f"LASSO CV folds: {CV_FOLDS}")
    print(f"LASSO lambdas : {N_LAMBDAS}")
    print(f"Parallel workers: {N_JOBS}")
    print(f"CPU logical processors detected: {os.cpu_count()}")
    print("=" * 118)

    reports = []
    pipeline_start = time.perf_counter()

    for task_idx, task in enumerate(tasks, start=1):
        print()
        print("#" * 118)
        print(
            f"TASK {task_idx}/{len(tasks)}: {task['display']} "
            f"({task['base']})"
        )
        print("#" * 118)

        task_start = time.perf_counter()

        report = {
            "task": task["display"],
            "base": task["base"],
            "status": "PASS",
        }

        try:
            stage_start = time.perf_counter()

            print(
                f"[1/3] p-value screening started "
                f"| task {task_idx}/{len(tasks)}",
                flush=True,
            )

            report.update(
                run_pvalue_stage(
                    label_df,
                    task,
                )
            )

            pvalue_elapsed = time.perf_counter() - stage_start
            report["pvalue_time_sec"] = float(pvalue_elapsed)

            print(
                f"      [DONE] "
                f"{report['pvalue_input_features']} -> "
                f"{report['pvalue_selected_features']} features "
                f"| time = {format_seconds(pvalue_elapsed)}",
                flush=True,
            )

            stage_start = time.perf_counter()

            print(
                f"[2/3] Pearson redundancy filtering started "
                f"| |r| threshold = {CORR_THRESHOLD}",
                flush=True,
            )

            report.update(
                run_pearson_stage(task)
            )

            pearson_elapsed = time.perf_counter() - stage_start
            report["pearson_time_sec"] = float(pearson_elapsed)

            print(
                f"      [DONE] "
                f"{report['pearson_input_features']} -> "
                f"{report['pearson_selected_features']} features "
                f"| time = {format_seconds(pearson_elapsed)}",
                flush=True,
            )

            stage_start = time.perf_counter()

            print(
                f"[3/3] Logistic LASSO started "
                f"| folds = {CV_FOLDS} "
                f"| lambdas = {N_LAMBDAS} "
                f"| workers = {N_JOBS}",
                flush=True,
            )

            report.update(
                run_lasso_stage(
                    label_df,
                    task,
                )
            )

            lasso_elapsed = time.perf_counter() - stage_start
            report["lasso_time_sec"] = float(lasso_elapsed)

            print(
                f"      [DONE] lambda_min: "
                f"{report['lasso_features_lambda_min']} features | "
                f"lambda_1se: "
                f"{report['lasso_features_lambda_1se']} features "
                f"| time = {format_seconds(lasso_elapsed)}",
                flush=True,
            )

            task_elapsed = time.perf_counter() - task_start
            report["task_total_time_sec"] = float(task_elapsed)

            print(
                f"[PASS] {task['display']} completed "
                f"| total task time = {format_seconds(task_elapsed)}",
                flush=True,
            )

        except Exception as exc:
            task_elapsed = time.perf_counter() - task_start

            report["status"] = "FAIL"
            report["error"] = str(exc)
            report["task_total_time_sec"] = float(task_elapsed)

            print(
                f"[FAILED] {task['display']}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            print(
                f"         elapsed before failure = "
                f"{format_seconds(task_elapsed)}",
                file=sys.stderr,
                flush=True,
            )

        reports.append(report)

    pipeline_elapsed = time.perf_counter() - pipeline_start

    summary_df = pd.DataFrame(reports)

    for root in [pvalue_root, pearson_root, lasso_root]:
        root.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(
            root / "Feature_selection_pipeline_summary.csv",
            index=False,
            encoding=ENCODING,
            float_format="%.10g",
        )

    print()
    print("=" * 118)
    print("PIPELINE FINISHED")
    print("=" * 118)
    print(summary_df.to_string(index=False))
    print("-" * 118)
    print(
        f"Total pipeline time: {format_seconds(pipeline_elapsed)}",
        flush=True,
    )
    print("=" * 118)

    failed = summary_df.loc[
        summary_df["status"] != "PASS"
    ]

    if not failed.empty:
        raise RuntimeError(
            f'{len(failed)} tasks failed. See Feature_selection_pipeline_summary.csv.'
        )

    return summary_df


def main():
    run_pipeline()


if __name__ == "__main__":
    main()

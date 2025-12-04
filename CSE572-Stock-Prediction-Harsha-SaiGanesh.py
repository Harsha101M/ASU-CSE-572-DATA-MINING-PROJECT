import os, warnings, json, math, pickle, time
from datetime import datetime

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from fredapi import Fred
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
    VotingClassifier,
    StackingClassifier,
)
from sklearn.feature_selection import mutual_info_classif
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

import ta.volatility
import ta.momentum
import ta.trend

TICKER = "SPY"
START = "2015-01-01"
END = "2024-09-16"
TOP_N_FEATURES = 60
SEED = 42
np.random.seed(SEED)


def safe_single_column(df, col="Close"):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    return df[col]


def align_shift(series, index, shift=1, method="ffill"):
    return series.reindex(index).fillna(method=method).shift(shift)


def rolling_corr(a, b, window):
    return a.rolling(window).corr(b)


def compute_vif(df, thresh=10.0, max_iter=10):
    cols = df.columns.tolist()
    for _ in range(max_iter):
        X = sm.add_constant(df[cols])
        vifs = pd.Series(
            [variance_inflation_factor(X.values, i) for i in range(X.shape[1])],
            index=["const"] + cols,
        )
        high = vifs[vifs > thresh]
        high = high.drop(labels="const", errors="ignore")
        if high.empty:
            break
        drop_col = high.idxmax()
        cols.remove(drop_col)
    return df[cols], cols


def plot_confusion_matrix(y_true, y_pred, labels, title, save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax1,
        cbar_kws={"label": "Count"},
    )
    ax1.set_title(f"{title}\n(Counts)")
    ax1.set_ylabel("True Label")
    ax1.set_xlabel("Predicted Label")

    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".1%",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax2,
        cbar_kws={"label": "Percentage"},
    )
    ax2.set_title(f"{title}\n(Normalized by Row)")
    ax2.set_ylabel("True Label")
    ax2.set_xlabel("Predicted Label")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()

    for i, label in enumerate(labels):
        recall = cm_normalized[i, i]
        total = cm[i, :].sum()
        correct = cm[i, i]
        print(f"{label:10s}: {correct:3d}/{total:3d} correct ({recall:5.1%} recall)")

    return cm, cm_normalized


def walk_forward_cv_sample_weights(
    X, y, down_mult, side_mult, up_mult, n_splits=5, min_train_size=1000
):
    class_counts = y.value_counts().sort_index()
    n_samples = len(y)
    base_w = {
        0: n_samples / (3 * class_counts[0]),
        1: n_samples / (3 * class_counts[1]),
        2: n_samples / (3 * class_counts[2]),
    }

    weights = {
        0: base_w[0] * down_mult,
        1: base_w[1] * side_mult,
        2: base_w[2] * up_mult,
    }

    fold_results = []

    n = len(X)
    val_size = (n - min_train_size) // n_splits

    if val_size < 50:
        print(
            f"  ERROR: Not enough data for {n_splits} folds with min_train_size={min_train_size}"
        )
        return None

    for i in range(n_splits):
        train_end = min_train_size + (i * val_size)
        val_start = train_end
        val_end = train_end + val_size

        if val_end > n:
            break

        X_train_fold = X[:train_end]
        y_train_fold = y.iloc[:train_end]
        X_val_fold = X[val_start:val_end]
        y_val_fold = y.iloc[val_start:val_end]

        fold_sample_weights = np.array([weights[yv] for yv in y_train_fold])
        scaler_fold = StandardScaler()
        X_train_s, X_val_s = (
            scaler_fold.fit_transform(X_train_fold),
            scaler_fold.transform(X_val_fold),
        )

        model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            random_state=SEED,
            tree_method="hist",
            verbosity=0,
        )

        try:
            model.fit(X_train_s, y_train_fold, sample_weight=fold_sample_weights)
            y_pred = model.predict(X_val_s)
            bal_acc = balanced_accuracy_score(y_val_fold, y_pred)
            report = classification_report(
                y_val_fold,
                y_pred,
                target_names=["Down", "Sideways", "Up"],
                output_dict=True,
                zero_division=0,
            )
            fold_results.append(
                {
                    "bal_acc": bal_acc,
                    "down_recall": report["Down"]["recall"],
                    "sideways_recall": report["Sideways"]["recall"],
                    "up_recall": report["Up"]["recall"],
                    "train_size": len(y_train_fold),
                    "val_size": len(y_val_fold),
                }
            )
        except:
            pass

    if not fold_results:
        return None
    return fold_results


data = yf.download(TICKER, start=START, end=END, progress=False)
if isinstance(data.columns, pd.MultiIndex):
    data.columns = [c[0] for c in data.columns]

data["returns"] = data["Close"].pct_change()

vix = yf.download("^VIX", start=START, end=END, progress=False)
vvix = yf.download("^VVIX", start=START, end=END, progress=False)
gld = yf.download("GLD", start=START, end=END, progress=False)
uso = yf.download("USO", start=START, end=END, progress=False)
qqq = yf.download("QQQ", start=START, end=END, progress=False)
tnx = yf.download("^TNX", start=START, end=END, progress=False)

for df in [vix, vvix, gld, uso, qqq, tnx]:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

data["VIX"] = align_shift(safe_single_column(vix), data.index, shift=1)
data["VVIX"] = align_shift(safe_single_column(vvix), data.index, shift=1)
data["GLD"] = align_shift(safe_single_column(gld), data.index, shift=1)
data["USO"] = align_shift(safe_single_column(uso), data.index, shift=1)
data["QQQ"] = align_shift(safe_single_column(qqq), data.index, shift=1)
data["TNX"] = align_shift(safe_single_column(tnx), data.index, shift=1)

fred = None
if os.getenv("FRED_API_KEY"):
    fred = Fred(api_key=os.getenv("FRED_API_KEY"))


def fred_series(code, start=START, end=END):
    if fred is None:
        return None
    try:
        s = fred.get_series(code).to_frame("value")
        s.index = pd.to_datetime(s.index)
        s = s[(s.index >= pd.to_datetime(start)) & (s.index <= pd.to_datetime(end))]
        return s
    except Exception:
        return None


fedfunds = fred_series("FEDFUNDS")
cpi = fred_series("CPIAUCSL")
unrate = fred_series("UNRATE")
gdp = fred_series("GDP")
ism = fred_series("NAPM")
dgs2 = fred_series("DGS2")
dgs10 = fred_series("DGS10")
putcall = fred_series("PUTCALL")


def add_macro_col(name, df, max_ffill_days=30):
    if df is None or df.empty:
        data[name] = np.nan
        return
    s = df["value"].resample("D").mean()
    s = s.fillna(method="ffill", limit=max_ffill_days)
    data[name] = align_shift(s, data.index, shift=1)


add_macro_col("FEDFUNDS", fedfunds)
add_macro_col("CPI", cpi)
add_macro_col("UNRATE", unrate)
add_macro_col("GDP", gdp, max_ffill_days=30)
add_macro_col("ISM_PMI", ism)
add_macro_col("DGS2", dgs2)
add_macro_col("DGS10", dgs10)
add_macro_col("PUTCALL", putcall)

if pd.notna(data["DGS10"]).sum() > 0 and pd.notna(data["DGS2"]).sum() > 0:
    data["YIELD_SPREAD_2_10"] = data["DGS10"] - data["DGS2"]
else:
    data["YIELD_SPREAD_2_10"] = np.nan

data["VIX_change"] = data["VIX"].pct_change().shift(1)
data["VVIX_change"] = data["VVIX"].pct_change().shift(1)
data["GLD_returns"] = data["GLD"].pct_change().shift(1)
data["USO_returns"] = data["USO"].pct_change().shift(1)
data["QQQ_returns"] = data["QQQ"].pct_change().shift(1)
data["VIX_SPY_ratio"] = (data["VIX"] / data["Close"]).shift(1)
data["GLD_SPY_ratio"] = (data["GLD"] / data["Close"]).shift(1)


data["vol_5"] = data["returns"].rolling(5).std().shift(1)
data["vol_20"] = data["returns"].rolling(20).std().shift(1)
data["vol_60"] = data["returns"].rolling(60).std().shift(1)

for w in [10, 20, 50, 200]:
    data[f"SMA_{w}"] = data["Close"].rolling(w).mean().shift(1)
data["EMA_12"] = data["Close"].ewm(span=12).mean().shift(1)
data["EMA_26"] = data["Close"].ewm(span=26).mean().shift(1)

data["RSI"] = ta.momentum.RSIIndicator(data["Close"], window=14).rsi().shift(1)
macd = ta.trend.MACD(data["Close"], window_fast=12, window_slow=26, window_sign=9)
data["MACD"] = macd.macd().shift(1)
data["MACD_signal"] = macd.macd_signal().shift(1)
data["MACD_hist"] = macd.macd_diff().shift(1)

data["BB_up"] = (
    ta.volatility.BollingerBands(data["Close"], window=20).bollinger_hband().shift(1)
)
data["BB_mid"] = (
    ta.volatility.BollingerBands(data["Close"], window=20).bollinger_mavg().shift(1)
)
data["BB_low"] = (
    ta.volatility.BollingerBands(data["Close"], window=20).bollinger_lband().shift(1)
)
data["BB_width"] = (data["BB_up"] - data["BB_low"]) / data["BB_mid"]
data["BB_pct"] = (data["Close"].shift(1) - data["BB_low"]) / (
    data["BB_up"] - data["BB_low"]
)
data["ATR"] = (
    ta.volatility.AverageTrueRange(data["High"], data["Low"], data["Close"], window=14)
    .average_true_range()
    .shift(1)
)
data["ATR_pct"] = data["ATR"] / data["Close"].shift(1)

data["BULL_BEAR_FLAG"] = (data["Close"].shift(1) > data["SMA_200"]).astype(int)
data["SPREAD_SPY_QQQ"] = (data["Close"].shift(1) / data["QQQ"]) - 1
data["RET_SPREAD_SPY_QQQ"] = data["returns"].shift(1) - data["QQQ_returns"]

tnx_change = (
    data["DGS10"].pct_change().shift(1)
    if "DGS10" in data.columns
    else data["TNX"].pct_change().shift(1)
)
data["STOCK_BOND_CORR_60"] = rolling_corr(
    data["returns"].shift(1), tnx_change, 60
).shift(1)

data["RSI_x_ATR"] = data["RSI"] * data["ATR_pct"]
data["MACD_x_VIXch"] = data["MACD"] * data["VIX_change"]

for lag in [1, 2, 3, 5, 10]:
    data[f"returns_lag{lag}"] = data["returns"].shift(lag)


def label(ret):
    if ret > 0.005:
        return 2
    if ret < -0.005:
        return 0
    return 1


data["target"] = data["returns"].apply(label)
data["direction"] = data["returns"].apply(
    lambda x: "Up" if x > 0.005 else "Down" if x < -0.005 else "Sideways"
)

data = data.replace([np.inf, -np.inf], np.nan)
data = data.fillna(method="ffill")
data = data.fillna(method="bfill")

original_cols = data.shape[1]
data = data.dropna(axis=1, how="all")
if data.shape[1] < original_cols:
    print(f"Dropped {original_cols - data.shape[1]} columns that were entirely NaN.")

old_data_len = len(data)
data = data.dropna()
print(f"Dropped {old_data_len - len(data)} rows with missing data")

exclude = {"Open", "High", "Low", "Close", "Volume", "returns", "direction", "target"}
X_full = data.drop(columns=[c for c in exclude if c in data.columns])
y = data["target"]
dates = data.index


split1 = int(len(X_full) * 0.80)

X_train_raw = X_full.iloc[:split1]
X_test_raw = X_full.iloc[split1:]

y_train = y.iloc[:split1]
y_test = y.iloc[split1:]

train_dates = dates[:split1]
test_dates = dates[split1:]

print(f"Train: {len(X_train_raw)} samples ({len(y_train[y_train == 0])} Down, {len(y_train[y_train == 1])} Sideways, {len(y_train[y_train == 2])} Up)")
print(f"Test:  {len(X_test_raw)} samples ({len(y_test[y_test == 0])} Down, {len(y_test[y_test == 1])} Sideways, {len(y_test[y_test == 2])} Up)")

X_train_vif, vif_cols = compute_vif(X_train_raw, thresh=10.0, max_iter=20)

removed_features = set(X_train_raw.columns) - set(vif_cols)
if removed_features:
    for feat in list(removed_features)[:10]:
        print(f"  - {feat}")
    if len(removed_features) > 10:
        print(f"  ... and {len(removed_features) - 10} more")

X_test_vif = X_test_raw[vif_cols]

mi_scores = mutual_info_classif(X_train_vif, y_train, random_state=SEED, discrete_features=False)
mi_df = pd.DataFrame({"feature": X_train_vif.columns, "mi": mi_scores}).sort_values("mi", ascending=False)
mi_keep = mi_df["feature"].head(min(len(mi_df), TOP_N_FEATURES * 2)).tolist()
X_train_mi = X_train_vif[mi_keep]
X_test_mi = X_test_vif[mi_keep]

rf_fs = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=SEED,
    class_weight="balanced",
    n_jobs=-1,
)
rf_fs.fit(X_train_mi, y_train)

feat_imp = pd.DataFrame(
    {"feature": X_train_mi.columns, "importance": rf_fs.feature_importances_}
).sort_values("importance", ascending=False)

selected_cols = feat_imp.head(TOP_N_FEATURES)["feature"].tolist()

scaler = StandardScaler()
X_train_final = scaler.fit_transform(X_train_mi[selected_cols])
X_test_final = scaler.transform(X_test_mi[selected_cols])

with open("cp3_selected_features.txt", "w") as f:
    f.write("\n".join(selected_cols))

X_train = X_train_mi[selected_cols]
X_test = X_test_mi[selected_cols]


X_train_selected = X_train[selected_cols]
corr_matrix = X_train_selected.corr()

high_corr_pairs = []
for i in range(len(corr_matrix.columns)):
    for j in range(i + 1, len(corr_matrix.columns)):
        if abs(corr_matrix.iloc[i, j]) > 0.7:
            high_corr_pairs.append(
                {
                    "feature1": corr_matrix.columns[i],
                    "feature2": corr_matrix.columns[j],
                    "correlation": corr_matrix.iloc[i, j],
                }
            )

if high_corr_pairs:
    high_corr_df = pd.DataFrame(high_corr_pairs).sort_values(
        "correlation", key=abs, ascending=False
    )
    print(high_corr_df.head(10).to_string(index=False))

top_20_features = feat_imp.head(20)["feature"].tolist()
corr_top20 = X_train[top_20_features].corr()

plt.figure(figsize=(14, 12))
sns.heatmap(
    corr_top20,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.5,
    cbar_kws={"label": "Correlation Coefficient"},
)
plt.title(
    "Feature Correlation Heatmap\n(Top 20 Features by Importance)",
    fontsize=14,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig("feature_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()

target_corr = []
for feature in selected_cols[:20]:
    corr_up = (
        X_train_selected[feature][y_train == 2].mean()
        - X_train_selected[feature][y_train == 0].mean()
    )
    target_corr.append({"feature": feature, "up_vs_down_diff": corr_up})

target_corr_df = pd.DataFrame(target_corr).sort_values(
    "up_vs_down_diff", key=abs, ascending=False
)

print(target_corr_df.head(10).to_string(index=False))

plt.figure(figsize=(10, 6))
top_10_target = target_corr_df.head(10)
colors = ["green" if x > 0 else "red" for x in top_10_target["up_vs_down_diff"]]
plt.barh(range(len(top_10_target)), top_10_target["up_vs_down_diff"], color=colors)
plt.yticks(range(len(top_10_target)), top_10_target["feature"])
plt.xlabel("Mean Difference (Up - Down)")
plt.title("Top 10 Features Discriminating Up vs Down Days")
plt.axvline(x=0, color="black", linestyle="--", linewidth=0.8)
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("feature_target_correlation.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nTesting if feature rankings are stable across different training folds...")

tscv_fi = TimeSeriesSplit(n_splits=5)
feature_importances_folds = []
fold_num = 0

for train_idx, val_idx in tscv_fi.split(X_train_final):
    fold_num += 1

    X_train_fold = X_train_final[train_idx]
    y_train_fold = y_train.iloc[train_idx]

    model_fold = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=SEED,
        class_weight="balanced",
        n_jobs=-1,
    )

    model_fold.fit(X_train_fold, y_train_fold)

    importances = pd.DataFrame(
        {
            "feature": selected_cols,
            "importance": model_fold.feature_importances_,
            "fold": fold_num,
        }
    )

    feature_importances_folds.append(importances)

all_importances = pd.concat(feature_importances_folds, ignore_index=True)

importance_stats = (
    all_importances.groupby("feature")["importance"]
    .agg(
        [
            ("mean", "mean"),
            ("std", "std"),
            ("cv", lambda x: x.std() / x.mean() if x.mean() > 0 else 0),
        ]
    )
    .reset_index()
)

importance_stats = importance_stats.sort_values("mean", ascending=False)

print(f"{'Feature':30s} {'Mean Imp':>10s} {'Std Dev':>10s} {'CV':>8s} {'Stable?':>10s}")

for _, row in importance_stats.head(20).iterrows():
    stability = "[OK] Yes" if row["cv"] < 0.5 else "[!] No"
    print(
        f"{row['feature']:30s} {row['mean']:10.4f} {row['std']:10.4f} {row['cv']:8.2f} {stability:>10s}"
    )

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

top_15 = importance_stats.head(15)
ax = axes[0]
ax.barh(
    range(len(top_15)),
    top_15["mean"],
    xerr=top_15["std"],
    color="steelblue",
    alpha=0.7,
    capsize=5,
)
ax.set_yticks(range(len(top_15)))
ax.set_yticklabels(top_15["feature"])
ax.set_xlabel("Mean Importance (with std dev error bars)")
ax.set_title("Top 15 Features - Importance Stability\nAcross 5 CV Folds")
ax.grid(axis="x", alpha=0.3)
ax.invert_yaxis()
ax = axes[1]
scatter_colors = [
    "green" if cv < 0.5 else "red" for cv in importance_stats.head(20)["cv"]
]
ax.scatter(
    importance_stats.head(20)["mean"],
    importance_stats.head(20)["cv"],
    c=scatter_colors,
    s=100,
    alpha=0.6,
    edgecolors="black",
)
ax.axhline(
    y=0.5,
    color="red",
    linestyle="--",
    linewidth=2,
    label="Instability Threshold (CV=0.5)",
)
ax.set_xlabel("Mean Importance")
ax.set_ylabel("Coefficient of Variation (CV)")
ax.set_title("Feature Importance Stability\n(Lower CV = More Stable)")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("feature_importance_stability.png", dpi=150, bbox_inches="tight")
plt.close()

stable_features = (importance_stats["cv"] < 0.5).sum()
unstable_features = (importance_stats["cv"] >= 0.5).sum()


print(f"  Stable (CV < 0.5):   {stable_features} ({stable_features / len(importance_stats) * 100:.1f}%)")
print(f"  Unstable (CV >= 0.5): {unstable_features} ({unstable_features / len(importance_stats) * 100:.1f}%)")

importance_stats.to_csv("feature_importance_stability.csv", index=False)

for i, name in enumerate(["Down", "Sideways", "Up"]):
    count = (y_train == i).sum()
    pct = count / len(y_train) * 100
    print(f"  {name:8s}: {count:4d} ({pct:5.1f}%)")

class_counts = y_train.value_counts().sort_index()
n_samples = len(y_train)
base_weights = {
    0: n_samples / (3 * class_counts[0]),
    1: n_samples / (3 * class_counts[1]),
    2: n_samples / (3 * class_counts[2]),
}

baseline_cv_results = walk_forward_cv_sample_weights(
    X_train_final,
    y_train,
    down_mult=1.0,
    side_mult=1.0,
    up_mult=1.0,
    n_splits=5,
    min_train_size=1000,
)

if baseline_cv_results is None:
    pass
else:
    baseline_cv_scores = [fold["bal_acc"] for fold in baseline_cv_results]
    baseline_cv_mean = np.mean(baseline_cv_scores)
    baseline_cv_std = np.std(baseline_cv_scores)

    for metric in ["down_recall", "sideways_recall", "up_recall"]:
        scores = [fold[metric] for fold in baseline_cv_results]

    baseline_results = {
        "cv_bal_acc_mean": baseline_cv_mean,
        "cv_bal_acc_std": baseline_cv_std,
        "cv_folds": baseline_cv_results,
    }


down_multipliers = [0.8, 1.0, 1.2]
sideways_multipliers = [0.6, 0.8, 1.0]
up_multipliers = [1.0, 1.5, 2.0, 2.5]

print(f"  Down: {down_multipliers}")
print(f"  Sideways: {sideways_multipliers}")
print(f"  Up: {up_multipliers}")
total_configs = len(down_multipliers) * len(sideways_multipliers) * len(up_multipliers)
print(f"  Total combinations: {total_configs}")

results_grid_cv = []
config_num = 0

start_time = time.time()

for down_mult in down_multipliers:
    for side_mult in sideways_multipliers:
        for up_mult in up_multipliers:
            config_num += 1

            cv_results = walk_forward_cv_sample_weights(
                X_train_final,
                y_train,
                down_mult,
                side_mult,
                up_mult,
                n_splits=5,
                min_train_size=1000,
            )

            if cv_results is None:
                continue

            cv_scores = [fold["bal_acc"] for fold in cv_results]
            cv_mean = np.mean(cv_scores)
            cv_std = np.std(cv_scores)

            results_grid_cv.append(
                {
                    "config_num": config_num,
                    "down_mult": down_mult,
                    "side_mult": side_mult,
                    "up_mult": up_mult,
                    "cv_bal_acc_mean": cv_mean,
                    "cv_bal_acc_std": cv_std,
                    "down_recall": np.mean(
                        [fold["down_recall"] for fold in cv_results]
                    ),
                    "sideways_recall": np.mean(
                        [fold["sideways_recall"] for fold in cv_results]
                    ),
                    "up_recall": np.mean([fold["up_recall"] for fold in cv_results]),
                }
            )

            if config_num % 6 == 0:
                elapsed = (time.time() - start_time) / 60
                print(
                    f"  Tested {config_num}/{total_configs} configs | {elapsed:.1f} min elapsed"
                )

results_df_grid_cv = pd.DataFrame(results_grid_cv)
best_idx = results_df_grid_cv["cv_bal_acc_mean"].idxmax()
best_config = results_df_grid_cv.loc[best_idx]

print("BEST CONFIGURATION FOUND (VIA CV):")
print(f"  Down multiplier:     {best_config['down_mult']:.1f}")
print(f"  Sideways multiplier: {best_config['side_mult']:.1f}")
print(f"  Up multiplier:       {best_config['up_mult']:.1f}")
print(f"\n  CV Balanced Accuracy: {best_config['cv_bal_acc_mean']:.3f} +/- {best_config['cv_bal_acc_std']:.3f}")
print(f"  Balanced Accuracy: {baseline_results['cv_bal_acc_mean']:.3f} -> {best_config['cv_bal_acc_mean']:.3f} ({best_config['cv_bal_acc_mean'] - baseline_results['cv_bal_acc_mean']:+.3f})")
print(results_df_grid_cv.nlargest(10, "cv_bal_acc_mean")[
        [
            "down_mult",
            "side_mult",
            "up_mult",
            "cv_bal_acc_mean",
            "cv_bal_acc_std",
            "down_recall",
            "sideways_recall",
            "up_recall",
        ]
    ].to_string(index=False)
)

results_df_grid_cv.to_csv("sample_weight_cv_grid_search.csv", index=False)

final_weights = {
    0: base_weights[0] * best_config["down_mult"],
    1: base_weights[1] * best_config["side_mult"],
    2: base_weights[2] * best_config["up_mult"],
}
final_sample_weights = np.array([final_weights[y] for y in y_train])

final_model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    random_state=SEED,
    tree_method="hist",
    verbosity=0,
)
final_model.fit(X_train_final, y_train, sample_weight=final_sample_weights)

y_test_pred = final_model.predict(X_test_final)
test_bal_acc = balanced_accuracy_score(y_test, y_test_pred)
test_report = classification_report(
    y_test,
    y_test_pred,
    target_names=["Down", "Sideways", "Up"],
    output_dict=True,
    zero_division=0,
)

all_results = {}

def evaluate_model(name, model, X_train, y_train, X_test, y_test, sample_weights=None):
    """Train and evaluate a model with full metrics"""

    if (
        sample_weights is not None
        and hasattr(model, "fit")
        and "sample_weight" in model.fit.__code__.co_varnames
    ):
        model.fit(X_train, y_train, sample_weight=sample_weights)
    else:
        model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Down", "Sideways", "Up"],
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(y_test, y_pred)

    return {
        "model": model,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "down_recall": report["Down"]["recall"],
        "down_precision": report["Down"]["precision"],
        "down_f1": report["Down"]["f1-score"],
        "sideways_recall": report["Sideways"]["recall"],
        "sideways_precision": report["Sideways"]["precision"],
        "sideways_f1": report["Sideways"]["f1-score"],
        "up_recall": report["Up"]["recall"],
        "up_precision": report["Up"]["precision"],
        "up_f1": report["Up"]["f1-score"],
        "macro_avg_f1": report["macro avg"]["f1-score"],
        "weighted_avg_f1": report["weighted avg"]["f1-score"],
        "confusion_matrix": cm,
    }

print("1. BASELINE MODELS")

baseline_pred = np.full(len(y_test), y_train.mode()[0])
baseline_acc = accuracy_score(y_test, baseline_pred)
baseline_bal = balanced_accuracy_score(y_test, baseline_pred)

all_results["Baseline_Majority"] = {
    "y_pred": baseline_pred,
    "accuracy": baseline_acc,
    "balanced_accuracy": baseline_bal,
    "down_recall": 0.0,
    "sideways_recall": 1.0 if y_train.mode()[0] == 1 else 0.0,
    "up_recall": 0.0,
    "down_f1": 0.0,
    "sideways_f1": 0.0,
    "up_f1": 0.0,
    "macro_avg_f1": 0.0,
    "weighted_avg_f1": 0.0,
}

print("2. LOGISTIC REGRESSION")

lr = LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced")
all_results["Logistic_Regression"] = evaluate_model(
    "Logistic Regression", lr, X_train_final, y_train, X_test_final, y_test
)

print("3. RANDOM FOREST")

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    random_state=SEED,
    class_weight="balanced",
    n_jobs=-1,
)
all_results["Random_Forest"] = evaluate_model(
    "Random Forest", rf, X_train_final, y_train, X_test_final, y_test
)

print("4. XGBOOST (Balanced Weights)")

balanced_sample_weights = np.array([base_weights[y] for y in y_train])

xgb_balanced = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    random_state=SEED,
    tree_method="hist",
    verbosity=0,
)
all_results["XGBoost_Balanced"] = evaluate_model(
    "XGBoost (Balanced)",
    xgb_balanced,
    X_train_final,
    y_train,
    X_test_final,
    y_test,
    sample_weights=balanced_sample_weights,
)

print("5. XGBOOST (OPTIMIZED - Best from CV Grid Search)")

all_results["XGBoost_Optimized"] = {
    "model": final_model,
    "y_pred": y_test_pred,
    "y_proba": final_model.predict_proba(X_test_final),
    "accuracy": accuracy_score(y_test, y_test_pred),
    "balanced_accuracy": test_bal_acc,
    "down_recall": test_report["Down"]["recall"],
    "down_precision": test_report["Down"]["precision"],
    "down_f1": test_report["Down"]["f1-score"],
    "sideways_recall": test_report["Sideways"]["recall"],
    "sideways_precision": test_report["Sideways"]["precision"],
    "sideways_f1": test_report["Sideways"]["f1-score"],
    "up_recall": test_report["Up"]["recall"],
    "up_precision": test_report["Up"]["precision"],
    "up_f1": test_report["Up"]["f1-score"],
    "macro_avg_f1": test_report["macro avg"]["f1-score"],
    "weighted_avg_f1": test_report["weighted avg"]["f1-score"],
    "confusion_matrix": confusion_matrix(y_test, y_test_pred),
}

print("6. LIGHTGBM")

lgbm = LGBMClassifier(
    n_estimators=300,
    max_depth=-1,
    learning_rate=0.05,
    random_state=SEED,
    class_weight="balanced",
    verbosity=-1,
)
all_results["LightGBM"] = evaluate_model(
    "LightGBM", lgbm, X_train_final, y_train, X_test_final, y_test
)

print("7. EXTRA TREES")

et = ExtraTreesClassifier(
    n_estimators=300,
    max_depth=None,
    random_state=SEED,
    class_weight="balanced",
    n_jobs=-1,
)
all_results["Extra_Trees"] = evaluate_model(
    "Extra Trees", et, X_train_final, y_train, X_test_final, y_test
)

print("8. GRADIENT BOOSTING")

gb = GradientBoostingClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.05, random_state=SEED
)
all_results["Gradient_Boosting"] = evaluate_model(
    "Gradient Boosting", gb, X_train_final, y_train, X_test_final, y_test
)

print("9. STACKING ENSEMBLE")

stack = StackingClassifier(
    estimators=[
        (
            "rf",
            RandomForestClassifier(
                n_estimators=200, max_depth=10, random_state=SEED, n_jobs=-1
            ),
        ),
        (
            "xgb",
            XGBClassifier(
                n_estimators=200, max_depth=6, random_state=SEED, verbosity=0
            ),
        ),
        (
            "lgbm",
            LGBMClassifier(
                n_estimators=200, max_depth=-1, random_state=SEED, verbosity=-1
            ),
        ),
    ],
    final_estimator=LogisticRegression(max_iter=1000, random_state=SEED),
    cv=5,
    n_jobs=-1,
)
all_results["Stacking_Ensemble"] = evaluate_model(
    "Stacking Ensemble", stack, X_train_final, y_train, X_test_final, y_test
)

results_df = pd.DataFrame(
    [
        {
            "Model": name,
            "Accuracy": res.get("accuracy", 0),
            "Balanced_Acc": res.get("balanced_accuracy", 0),
            "Down_Recall": res.get("down_recall", 0),
            "Sideways_Recall": res.get("sideways_recall", 0),
            "Up_Recall": res.get("up_recall", 0),
            "Macro_F1": res.get("macro_avg_f1", 0),
            "Weighted_F1": res.get("weighted_avg_f1", 0),
        }
        for name, res in all_results.items()
    ]
).sort_values("Balanced_Acc", ascending=False)

print("\n" + results_df.to_string(index=False))

results_df.to_csv("model_comparison_results.csv", index=False)
print("\nSaved: model_comparison_results.csv")


feature_counts = [60, 40, 30, 20, 15]
ablation_feature_results = []

for n_feat in feature_counts:
    top_features = feat_imp.head(n_feat)["feature"].tolist()

    X_train_ab = scaler.fit_transform(X_train_mi[top_features])
    X_test_ab = scaler.transform(X_test_mi[top_features])

    model_ab = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        random_state=SEED,
        tree_method="hist",
        verbosity=0,
    )
    model_ab.fit(X_train_ab, y_train, sample_weight=final_sample_weights)

    y_pred_ab = model_ab.predict(X_test_ab)
    bal_acc_ab = balanced_accuracy_score(y_test, y_pred_ab)

    report_ab = classification_report(
        y_test,
        y_pred_ab,
        target_names=["Down", "Sideways", "Up"],
        output_dict=True,
        zero_division=0,
    )

    ablation_feature_results.append(
        {
            "n_features": n_feat,
            "balanced_acc": bal_acc_ab,
            "down_recall": report_ab["Down"]["recall"],
            "sideways_recall": report_ab["Sideways"]["recall"],
            "up_recall": report_ab["Up"]["recall"],
        }
    )

    print(
        f"  {n_feat} features: Bal Acc={bal_acc_ab:.3f}, "
        f"Down={report_ab['Down']['recall']:.3f}, "
        f"Up={report_ab['Up']['recall']:.3f}"
    )

ablation_feature_df = pd.DataFrame(ablation_feature_results)
ablation_feature_df.to_csv("ablation_feature_count.csv", index=False)

external_cols = [
    "VIX",
    "VVIX",
    "GLD",
    "USO",
    "QQQ",
    "TNX",
    "VIX_change",
    "GLD_returns",
    "USO_returns",
    "QQQ_returns",
    "FEDFUNDS",
    "CPI",
    "UNRATE",
    "GDP",
    "ISM_PMI",
    "DGS2",
    "DGS10",
    "YIELD_SPREAD_2_10",
    "PUTCALL",
    "VIX_SPY_ratio",
    "GLD_SPY_ratio",
]

features_no_external = [f for f in selected_cols if f not in external_cols]

if len(features_no_external) > 10:
    X_train_no_ext = scaler.fit_transform(X_train_mi[features_no_external])
    X_test_no_ext = scaler.transform(X_test_mi[features_no_external])

    model_no_ext = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        random_state=SEED,
        tree_method="hist",
        verbosity=0,
    )
    model_no_ext.fit(X_train_no_ext, y_train, sample_weight=final_sample_weights)

    y_pred_no_ext = model_no_ext.predict(X_test_no_ext)
    bal_acc_no_ext = balanced_accuracy_score(y_test, y_pred_no_ext)


fig, axes = plt.subplots(2, 2, figsize=(16, 12))

ax = axes[0, 0]
models_plot = results_df.nlargest(8, "Balanced_Acc")
colors = [
    "green" if x == models_plot["Balanced_Acc"].max() else "steelblue"
    for x in models_plot["Balanced_Acc"]
]
ax.barh(range(len(models_plot)), models_plot["Balanced_Acc"], color=colors)
ax.set_yticks(range(len(models_plot)))
ax.set_yticklabels(models_plot["Model"])
ax.set_xlabel("Balanced Accuracy")
ax.set_title("Model Comparison - Balanced Accuracy", fontweight="bold")
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.3)

ax = axes[0, 1]
top5 = results_df.head(5)
x = np.arange(len(top5))
width = 0.25

ax.bar(x - width, top5["Down_Recall"], width, label="Down", color="red", alpha=0.7)
ax.bar(x, top5["Sideways_Recall"], width, label="Sideways", color="gray", alpha=0.7)
ax.bar(x + width, top5["Up_Recall"], width, label="Up", color="green", alpha=0.7)

ax.set_xlabel("Model")
ax.set_ylabel("Recall")
ax.set_title("Per-Class Recall - Top 5 Models", fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(top5["Model"], rotation=45, ha="right")
ax.legend()
ax.grid(axis="y", alpha=0.3)

ax = axes[1, 0]
best_model_name = results_df.iloc[0]["Model"]
best_cm = all_results[best_model_name]["confusion_matrix"]

sns.heatmap(
    best_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    ax=ax,
    xticklabels=["Down", "Sideways", "Up"],
    yticklabels=["Down", "Sideways", "Up"],
    cbar_kws={"label": "Count"},
)
ax.set_title(f"Confusion Matrix - {best_model_name}", fontweight="bold")
ax.set_ylabel("Actual")
ax.set_xlabel("Predicted")

ax = axes[1, 1]
train_counts = y_train.value_counts().sort_index()
test_counts = y_test.value_counts().sort_index()

x = np.arange(3)
width = 0.35

ax.bar(x - width / 2, train_counts.values, width, label="Train", alpha=0.7)
ax.bar(x + width / 2, test_counts.values, width, label="Test", alpha=0.7)

ax.set_xlabel("Class")
ax.set_ylabel("Count")
ax.set_title("Class Distribution", fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(["Down", "Sideways", "Up"])
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("figure1_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

ax = axes[0, 0]
top20_feat = feat_imp.head(20)
ax.barh(range(len(top20_feat)), top20_feat["importance"], color="steelblue")
ax.set_yticks(range(len(top20_feat)))
ax.set_yticklabels(top20_feat["feature"])
ax.set_xlabel("Importance")
ax.set_title("Top 20 Features - Importance", fontweight="bold")
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.3)

ax = axes[0, 1]
ax.plot(
    ablation_feature_df["n_features"],
    ablation_feature_df["balanced_acc"],
    "o-",
    linewidth=2,
    markersize=8,
    label="Balanced Accuracy",
)
ax.set_xlabel("Number of Features")
ax.set_ylabel("Balanced Accuracy")
ax.set_title("Feature Count Impact", fontweight="bold")
ax.grid(alpha=0.3)
ax.legend()

ax = axes[1, 0]
ax.plot(
    ablation_feature_df["n_features"],
    ablation_feature_df["down_recall"],
    "o-",
    label="Down",
    color="red",
)
ax.plot(
    ablation_feature_df["n_features"],
    ablation_feature_df["sideways_recall"],
    "o-",
    label="Sideways",
    color="gray",
)
ax.plot(
    ablation_feature_df["n_features"],
    ablation_feature_df["up_recall"],
    "o-",
    label="Up",
    color="green",
)
ax.set_xlabel("Number of Features")
ax.set_ylabel("Recall")
ax.set_title("Per-Class Recall vs Feature Count", fontweight="bold")
ax.grid(alpha=0.3)
ax.legend()

ax = axes[1, 1]
pivot_data = results_df_grid_cv.pivot_table(
    values="cv_bal_acc_mean", index="down_mult", columns="up_mult", aggfunc="mean"
)
sns.heatmap(
    pivot_data,
    annot=True,
    fmt=".3f",
    cmap="YlGnBu",
    ax=ax,
    cbar_kws={"label": "CV Balanced Accuracy"},
)
ax.set_title(
    "Sample Weight Grid Search Results\n(Down vs Up Multipliers)", fontweight="bold"
)
ax.set_xlabel("Up Multiplier")
ax.set_ylabel("Down Multiplier")

plt.tight_layout()
plt.savefig("figure2_feature_analysis.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(2, 1, figsize=(16, 10))

best_model_name = results_df.iloc[0]["Model"]
best_predictions = all_results[best_model_name]["y_pred"]

ax = axes[0]
ax.plot(test_dates, y_test.values, label="Actual", alpha=0.7, linewidth=2)
ax.plot(test_dates, best_predictions, label="Predicted", alpha=0.7, linewidth=2)
ax.set_ylabel("Class")
ax.set_yticks([0, 1, 2])
ax.set_yticklabels(["Down", "Sideways", "Up"])
ax.set_title(f"Predictions vs Actual Over Time - {best_model_name}", fontweight="bold")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
window = 20
rolling_acc = []
rolling_dates = []

for i in range(window, len(y_test)):
    acc = accuracy_score(
        y_test.values[i - window : i], best_predictions[i - window : i]
    )
    rolling_acc.append(acc)
    rolling_dates.append(test_dates[i])

ax.plot(rolling_dates, rolling_acc, linewidth=2, color="steelblue")
ax.axhline(
    y=results_df.iloc[0]["Accuracy"],
    color="red",
    linestyle="--",
    label=f"Overall Accuracy: {results_df.iloc[0]['Accuracy']:.3f}",
)
ax.set_xlabel("Date")
ax.set_ylabel("Accuracy")
ax.set_title(f"Rolling Accuracy (20-day window)", fontweight="bold")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("figure3_predictions_over_time.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

ax = axes[0, 0]
cm_norm = best_cm.astype("float") / best_cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(
    cm_norm,
    annot=True,
    fmt=".2%",
    cmap="Blues",
    ax=ax,
    xticklabels=["Down", "Sideways", "Up"],
    yticklabels=["Down", "Sideways", "Up"],
    cbar_kws={"label": "Percentage"},
)
ax.set_title(f"Normalized Confusion Matrix - {best_model_name}", fontweight="bold")
ax.set_ylabel("Actual")
ax.set_xlabel("Predicted")

ax = axes[0, 1]
models_for_f1 = results_df.head(6)
down_f1 = [all_results[m]["down_f1"] for m in models_for_f1["Model"]]
side_f1 = [all_results[m]["sideways_f1"] for m in models_for_f1["Model"]]
up_f1 = [all_results[m]["up_f1"] for m in models_for_f1["Model"]]

x = np.arange(len(models_for_f1))
width = 0.25

ax.bar(x - width, down_f1, width, label="Down", color="red", alpha=0.7)
ax.bar(x, side_f1, width, label="Sideways", color="gray", alpha=0.7)
ax.bar(x + width, up_f1, width, label="Up", color="green", alpha=0.7)

ax.set_xlabel("Model")
ax.set_ylabel("F1 Score")
ax.set_title("Per-Class F1 Scores", fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(models_for_f1["Model"], rotation=45, ha="right")
ax.legend()
ax.grid(axis="y", alpha=0.3)

ax = axes[1, 0]
ax.scatter(
    results_df["Accuracy"], results_df["Balanced_Acc"], s=100, alpha=0.6, c="steelblue"
)

for idx, row in results_df.head(5).iterrows():
    ax.annotate(
        row["Model"], (row["Accuracy"], row["Balanced_Acc"]), fontsize=8, alpha=0.7
    )

ax.plot([0, 1], [0, 1], "r--", alpha=0.5, label="Perfect Balance")
ax.set_xlabel("Accuracy")
ax.set_ylabel("Balanced Accuracy")
ax.set_title("Accuracy vs Balanced Accuracy", fontweight="bold")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1, 1]
up_recalls = results_df["Up_Recall"].sort_values()
colors_up = ["red" if x < 0.1 else "orange" if x < 0.2 else "green" for x in up_recalls]

ax.barh(range(len(up_recalls)), up_recalls, color=colors_up)
ax.set_yticks(range(len(up_recalls)))
ax.set_yticklabels(results_df.loc[up_recalls.index, "Model"])
ax.set_xlabel("Up Class Recall")
ax.set_title("Up Class Recall - All Models (The Problem!)", fontweight="bold")
ax.axvline(x=0.33, color="black", linestyle="--", alpha=0.5, label="Random (33%)")
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.3)
ax.legend()

plt.tight_layout()
plt.savefig("figure4_detailed_performance.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

ax = axes[0]
class_names = ["Down\n(19%)", "Sideways\n(55%)", "Up\n(26%)"]
sizes = train_counts.values
colors_pie = ["#ff9999", "#66b3ff", "#99ff99"]
explode = (0.05, 0, 0.05)

ax.pie(
    sizes,
    explode=explode,
    labels=class_names,
    colors=colors_pie,
    autopct="%1.1f%%",
    shadow=True,
    startangle=90,
)
ax.set_title("Training Set Class Distribution", fontweight="bold", fontsize=14)

ax = axes[1]
x_pos = [1, 2, 3]
class_sizes = [train_counts[0], train_counts[1], train_counts[2]]
avg_recalls = [
    results_df["Down_Recall"].mean(),
    results_df["Sideways_Recall"].mean(),
    results_df["Up_Recall"].mean(),
]

ax2 = ax.twinx()
ax.bar(
    x_pos, class_sizes, color=["red", "gray", "green"], alpha=0.3, label="Sample Count"
)
ax2.plot(
    x_pos,
    avg_recalls,
    "o-",
    color="blue",
    linewidth=3,
    markersize=10,
    label="Avg Recall (All Models)",
)

ax.set_xlabel("Class")
ax.set_ylabel("Sample Count", color="black")
ax2.set_ylabel("Average Recall", color="blue")
ax.set_xticks(x_pos)
ax.set_xticklabels(["Down", "Sideways", "Up"])
ax.set_title("Class Imbalance Impact on Performance", fontweight="bold")
ax.grid(alpha=0.3)

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

plt.tight_layout()
plt.savefig("figure5_class_imbalance.png", dpi=150, bbox_inches="tight")
plt.close()

best_model_name = results_df.iloc[0]["Model"]
best_model = all_results[best_model_name]["model"]

with open("best_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

detailed_metrics = []
for name, res in all_results.items():
    if "confusion_matrix" in res:
        detailed_metrics.append(
            {
                "Model": name,
                "Accuracy": res["accuracy"],
                "Balanced_Accuracy": res["balanced_accuracy"],
                "Down_Precision": res.get("down_precision", 0),
                "Down_Recall": res.get("down_recall", 0),
                "Down_F1": res.get("down_f1", 0),
                "Sideways_Precision": res.get("sideways_precision", 0),
                "Sideways_Recall": res.get("sideways_recall", 0),
                "Sideways_F1": res.get("sideways_f1", 0),
                "Up_Precision": res.get("up_precision", 0),
                "Up_Recall": res.get("up_recall", 0),
                "Up_F1": res.get("up_f1", 0),
                "Macro_F1": res.get("macro_avg_f1", 0),
                "Weighted_F1": res.get("weighted_avg_f1", 0),
            }
        )

detailed_df = pd.DataFrame(detailed_metrics)
detailed_df.to_csv("detailed_metrics_all_models.csv", index=False)


print(f"   Baseline CV:  {baseline_results['cv_bal_acc_mean']:.3f} +/- {baseline_results['cv_bal_acc_std']:.3f}")
print(f"   Optimized CV: {best_config['cv_bal_acc_mean']:.3f} +/- {best_config['cv_bal_acc_std']:.3f}")
print(f"   Improvement:  {best_config['cv_bal_acc_mean'] - baseline_results['cv_bal_acc_mean']:+.3f}")
print(f"   Best weights: Down={best_config['down_mult']:.1f}, Side={best_config['side_mult']:.1f}, Up={best_config['up_mult']:.1f}")
print(f"   Most important: {feat_imp.iloc[0]['feature']} ({feat_imp.iloc[0]['importance']:.4f})")
print(f"   Stable features (CV < 0.5): {stable_features}/{len(importance_stats)} ({stable_features / len(importance_stats) * 100:.1f}%)")
best_feat_idx = ablation_feature_df["balanced_acc"].idxmax()
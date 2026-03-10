"""
========================================================
 RUL Prediction Pipeline — NASA Turbofan Dataset (FD001)
 Models: Linear Regression | Random Forest | Gradient Boosting
 Covers: EDA → Preprocessing → Training → Evaluation → Visualization
========================================================
"""

# ── 0. Imports ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model    import LinearRegression
from sklearn.ensemble        import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing   import MinMaxScaler
from sklearn.metrics         import mean_squared_error, mean_absolute_error, r2_score

import warnings
warnings.filterwarnings("ignore")

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})

# ── 1. Load Data ─────────────────────────────────────────────────────────────
# Download from NASA PCOE repository:
# https://www.nasa.gov/intelligent-systems-division/pcoe/pcoe-data-set-repository/
# Files needed: train_FD001.txt | test_FD001.txt | RUL_FD001.txt

COLUMN_NAMES = (
    ["unit", "cycle"] +
    ["op_setting_1", "op_setting_2", "op_setting_3"] +
    [f"sensor_{i}" for i in range(1, 22)]
)

def load_data(train_path="train_FD001.txt",
              test_path="test_FD001.txt",
              rul_path="RUL_FD001.txt"):
    train = pd.read_csv(train_path, sep=r"\s+", header=None, names=COLUMN_NAMES)
    test  = pd.read_csv(test_path,  sep=r"\s+", header=None, names=COLUMN_NAMES)
    rul   = pd.read_csv(rul_path,   sep=r"\s+", header=None, names=["RUL"])
    print(f"Train: {train.shape} | Test engines: {rul.shape[0]}")
    return train, test, rul


# ── 2. EDA ───────────────────────────────────────────────────────────────────
def run_eda(train: pd.DataFrame):
    print("\n" + "=" * 55)
    print("  EXPLORATORY DATA ANALYSIS")
    print("=" * 55)
    print(f"  Unique engines : {train['unit'].nunique()}")
    print(f"  Total rows     : {len(train)}")
    print(f"  Max cycles     : {train['cycle'].max()}")
    print(f"  Missing values : {train.isnull().sum().sum()}")

    engine_life = train.groupby("unit")["cycle"].max()

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    # Engine lifetime bar chart
    axes[0].bar(engine_life.index, engine_life.values,
                color="steelblue", edgecolor="white", width=0.8)
    axes[0].set_title("Engine Lifetime (cycles) — FD001", fontsize=12)
    axes[0].set_xlabel("Engine Unit")
    axes[0].set_ylabel("Max Cycle")

    # Histogram of lifetimes
    axes[1].hist(engine_life.values, bins=20, color="steelblue",
                 edgecolor="white", alpha=0.85)
    axes[1].axvline(engine_life.mean(), color="red", ls="--", lw=1.5,
                    label=f"Mean = {engine_life.mean():.0f}")
    axes[1].set_title("Distribution of Engine Lifetimes", fontsize=12)
    axes[1].set_xlabel("Lifetime (cycles)")
    axes[1].set_ylabel("Count")
    axes[1].legend()

    plt.suptitle("EDA — Engine Overview", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig("plot1_eda_overview.png", bbox_inches="tight")
    plt.close()
    print("\n  [Saved] plot1_eda_overview.png")

    # Sensor trends for 6 key sensors — engine 1 vs engine 50
    key_sensors = ["sensor_2", "sensor_3", "sensor_4",
                   "sensor_7", "sensor_11", "sensor_12"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, s in zip(axes.flatten(), key_sensors):
        for uid, color in [(1, "steelblue"), (50, "darkorange")]:
            eng = train[train["unit"] == uid]
            ax.plot(eng["cycle"], eng[s], lw=1, color=color,
                    label=f"Engine {uid}", alpha=0.8)
        ax.set_title(s, fontsize=10)
        ax.set_xlabel("Cycle")
    axes[0][0].legend(fontsize=8)
    plt.suptitle("Key Sensor Degradation Trends", fontsize=13)
    plt.tight_layout()
    plt.savefig("plot2_sensor_trends.png", bbox_inches="tight")
    plt.close()
    print("  [Saved] plot2_sensor_trends.png\n")


# ── 3. Feature Engineering & Preprocessing ───────────────────────────────────
# Sensors with near-zero variance in FD001 (no predictive signal)
SENSORS_TO_DROP = ["sensor_1", "sensor_5", "sensor_6",
                   "sensor_10", "sensor_16", "sensor_18", "sensor_19"]
WINDOW  = 10   # rolling window size
RUL_CAP = 125  # cap early-life RUL — focus model on degradation phase


def add_rul(df):
    max_cyc = df.groupby("unit")["cycle"].max().rename("max_cycle")
    df = df.join(max_cyc, on="unit")
    df["RUL"] = (df["max_cycle"] - df["cycle"]).clip(upper=RUL_CAP)
    return df.drop(columns="max_cycle")


def add_rolling(df, sensors, w=WINDOW):
    df = df.copy()
    for s in sensors:
        g = df.groupby("unit")[s]
        df[f"{s}_rmean"] = g.transform(lambda x: x.rolling(w, min_periods=1).mean())
        df[f"{s}_rstd"]  = g.transform(
            lambda x: x.rolling(w, min_periods=1).std().fillna(0)
        )
    return df


def preprocess(train_raw, test_raw, rul_test):
    active = [s for s in [f"sensor_{i}" for i in range(1, 22)]
              if s not in SENSORS_TO_DROP]

    train     = add_rul(train_raw.copy())
    train     = add_rolling(train, active)
    test_proc = add_rolling(test_raw.copy(), active)
    test_last = test_proc.groupby("unit").last().reset_index()

    feat_cols = (
        ["op_setting_1", "op_setting_2", "op_setting_3"] +
        active +
        [f"{s}_rmean" for s in active] +
        [f"{s}_rstd"  for s in active]
    )

    X_train = train[feat_cols].values
    y_train = train["RUL"].values
    X_test  = test_last[feat_cols].values
    y_test  = rul_test["RUL"].values

    scaler  = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print(f"  Train samples : {X_train.shape[0]}")
    print(f"  Test engines  : {X_test.shape[0]}")
    print(f"  Features      : {len(feat_cols)}\n")

    return X_train, y_train, X_test, y_test, feat_cols


# ── 4. Train Models ──────────────────────────────────────────────────────────
def train_models(X_train, y_train):
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=15,
            min_samples_leaf=4, n_jobs=-1, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, random_state=42
        ),
    }
    trained = {}
    for name, m in models.items():
        print(f"  Training {name} ...", end=" ", flush=True)
        m.fit(X_train, y_train)
        print("done.")
        trained[name] = m
    return trained


# ── 5. Evaluate ──────────────────────────────────────────────────────────────
def nasa_score(y_true, y_pred):
    """Official NASA scoring function — penalises late predictions more."""
    d = y_pred - y_true
    return float(np.sum(np.where(d < 0, np.exp(-d/13)-1, np.exp(d/10)-1)))


def evaluate(models, X_test, y_test):
    print("\n" + "=" * 55)
    print("  EVALUATION RESULTS")
    print("=" * 55)
    results = {}
    for name, m in models.items():
        p    = m.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, p))
        mae  = mean_absolute_error(y_test, p)
        r2   = r2_score(y_test, p)
        ns   = nasa_score(y_test, p)
        results[name] = dict(preds=p, RMSE=rmse, MAE=mae, R2=r2, NASA=ns)
        print(f"\n  {name}")
        print(f"    MAE        : {mae:.1f} cycles")
        print(f"    RMSE       : {rmse:.2f}")
        print(f"    R²         : {r2:.4f}")
        print(f"    NASA Score : {ns:.2f}  (lower = better)")
    return results


# ── 6. Visualisation ─────────────────────────────────────────────────────────
COLORS = ["#4C72B0", "#55A868", "#C44E52"]   # blue | green | red


# ── Plot 1: Feature Importance (best tree model = Gradient Boosting) ─────────
def plot_feature_importance(models, feat_cols, top_n=15):
    """
    Horizontal bar chart of top sensor importances.
    Uses Gradient Boosting (best model); falls back to Random Forest.
    Highlights the top sensors by name for easy reading.
    """
    model = models.get("Gradient Boosting") or models.get("Random Forest")
    if model is None or not hasattr(model, "feature_importances_"):
        print("  [Skip] No tree model available for feature importance.")
        return

    imp = model.feature_importances_
    idx = np.argsort(imp)[::-1][:top_n]
    top_features  = [feat_cols[i] for i in idx]
    top_importances = imp[idx]

    # Colour-code bars: sensor rolling means in orange, raw sensors in blue
    bar_colors = ["#C44E52" if "_rmean" in f or "_rstd" in f
                  else "#55A868" for f in top_features]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(top_features[::-1], top_importances[::-1],
                   color=bar_colors[::-1], edgecolor="white", height=0.7)

    # Annotate each bar with its importance value
    for bar, val in zip(bars, top_importances[::-1]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=8.5)

    ax.set_xlabel("Feature Importance Score", fontsize=11)
    ax.set_title(
        f"Feature Importance — Gradient Boosting\nTop {top_n} Sensors",
        fontsize=13
    )
    # Legend
    from matplotlib.patches import Patch
    legend_els = [Patch(color="#55A868", label="Raw sensor"),
                  Patch(color="#C44E52", label="Rolling mean / std")]
    ax.legend(handles=legend_els, fontsize=9, loc="lower right")

    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig("viz1_feature_importance.png", bbox_inches="tight")
    plt.close()
    print("  [Saved] viz1_feature_importance.png")


# ── Plot 2: Predicted vs Actual RUL ──────────────────────────────────────────
def plot_pred_vs_actual(results, y_test):
    """
    Scatter plots — actual RUL (x) vs predicted RUL (y) for all 3 models.
    Points above the diagonal = overestimating RUL (dangerous late prediction).
    Points below the diagonal = underestimating RUL (conservative / safe).
    """
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    for ax, (name, res), color in zip(axes, results.items(), COLORS):
        p   = res["preds"]
        lim = max(float(y_test.max()), float(p.max())) + 10

        ax.scatter(y_test, p, alpha=0.45, s=20, color=color, label="Engines")
        ax.plot([0, lim], [0, lim], "k--", lw=1.4, label="Perfect prediction")

        # Shade over/under-prediction regions
        ax.fill_between([0, lim], [0, lim], [lim, lim],
                        alpha=0.05, color="red",   label="Over-predict (unsafe)")
        ax.fill_between([0, lim], [0, 0],   [0, lim],
                        alpha=0.05, color="green", label="Under-predict (safe)")

        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel("Actual RUL (cycles)", fontsize=10)
        ax.set_ylabel("Predicted RUL (cycles)", fontsize=10)
        ax.set_title(
            f"{name}\nMAE = {res['MAE']:.1f}   RMSE = {res['RMSE']:.1f}   R² = {res['R2']:.3f}",
            fontsize=10
        )
        ax.legend(fontsize=7, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)

    plt.suptitle("Predicted vs Actual RUL — All Models", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig("viz2_pred_vs_actual.png", bbox_inches="tight")
    plt.close()
    print("  [Saved] viz2_pred_vs_actual.png")


# ── Plot 3: Error Distribution ────────────────────────────────────────────────
def plot_error_distribution(results, y_test):
    """
    Histogram of prediction errors (predicted − actual) for all 3 models.
    A centred distribution → unbiased model.
    Right skew → tends to over-predict (late warning, unsafe).
    Left skew → tends to under-predict (early warning, conservative).
    """
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    for ax, (name, res), color in zip(axes, results.items(), COLORS):
        errors = res["preds"] - y_test
        mean_e = errors.mean()
        std_e  = errors.std()

        ax.hist(errors, bins=30, color=color, edgecolor="white",
                alpha=0.85, density=True)

        # Overlay a normal curve for reference
        x = np.linspace(errors.min(), errors.max(), 200)
        from scipy.stats import norm
        ax.plot(x, norm.pdf(x, mean_e, std_e), "k-", lw=1.5, label="Normal fit")

        ax.axvline(0,      color="red",  lw=1.5, ls="--", label="Zero error")
        ax.axvline(mean_e, color="navy", lw=1.5, ls=":",  label=f"Mean = {mean_e:.1f}")

        ax.set_xlabel("Prediction Error (cycles)", fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        ax.set_title(
            f"{name}\nMean error = {mean_e:.1f}   Std = {std_e:.1f}",
            fontsize=10
        )
        ax.legend(fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)

    plt.suptitle("Error Distribution — Prediction Bias Analysis", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig("viz3_error_distribution.png", bbox_inches="tight")
    plt.close()
    print("  [Saved] viz3_error_distribution.png")


# ── 7. Main ──────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  RUL PREDICTION — NASA FD001")
    print("=" * 55)

    print("\n[1/5] Loading data ...")
    train_raw, test_raw, rul_test = load_data()

    print("\n[2/5] Running EDA ...")
    run_eda(train_raw)

    print("[3/5] Preprocessing ...")
    X_train, y_train, X_test, y_test, feat_cols = preprocess(
        train_raw, test_raw, rul_test
    )

    print("[4/5] Training models ...")
    models = train_models(X_train, y_train)

    print("\n[5/5] Evaluating & plotting ...")
    results = evaluate(models, X_test, y_test)

    # ── Required visualizations ──────────────────────────────────────────────
    plot_feature_importance(models, feat_cols, top_n=15)   # viz 1
    plot_pred_vs_actual(results, y_test)                   # viz 2
    plot_error_distribution(results, y_test)               # viz 3

    print("\n✓ All done! Outputs:")
    for i, name in enumerate([
        "plot1_eda_overview.png         — Engine lifetime overview",
        "plot2_sensor_trends.png        — Key sensor degradation",
        "viz1_feature_importance.png    — Top sensors by importance",
        "viz2_pred_vs_actual.png        — Predicted vs Actual RUL",
        "viz3_error_distribution.png    — Prediction error/bias analysis",
    ], 1):
        print(f"   {i}. {name}")


if __name__ == "__main__":
    main()

# ---- Cell 1: imports and configuration ----
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import torch
import torch.nn as nn
import shap

DATA_PATH = Path("data/Volve production data.xlsx")
FIG_DIR = Path("figures")
RES_DIR = Path("results")
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

TEST_FRAC = 0.20   # last 20% of each well's history is the test set
VAL_FRAC = 0.15    # last 15% of the training part is used for early stopping
WINDOW = 14        # days of history the LSTM sees
# ---- Cell 2: load the daily production sheet ----
raw = pd.read_excel(DATA_PATH, sheet_name="Daily Production Data")
print(raw.shape)
print(raw.columns.tolist())
print(raw["NPD_WELL_BORE_NAME"].value_counts())
print(raw[["WELL_TYPE", "FLOW_KIND"]].value_counts())
# ---- Cell 3: clean the data ----
SENSORS = [
    "ON_STREAM_HRS", "AVG_DOWNHOLE_PRESSURE", "AVG_DOWNHOLE_TEMPERATURE",
    "AVG_DP_TUBING", "AVG_ANNULUS_PRESS", "AVG_CHOKE_SIZE_P",
    "AVG_WHP_P", "AVG_WHT_P", "DP_CHOKE_SIZE",
]
VOLS = ["BORE_OIL_VOL", "BORE_GAS_VOL", "BORE_WAT_VOL"]

df = raw.copy()
df["WELL"] = df["NPD_WELL_BORE_NAME"].astype(str).str.strip()
df["DATEPRD"] = pd.to_datetime(df["DATEPRD"])

# 1. Producers only (F-4 and F-5 are water injectors)
df = df[(df["WELL_TYPE"].str.strip() == "OP") &
        (df["FLOW_KIND"].str.strip().str.lower() == "production")]

# 2. Keep the columns we need and sort by well and date
df = df[["WELL", "DATEPRD"] + SENSORS + VOLS].sort_values(["WELL", "DATEPRD"])

# 3. Physical clean-up
df["ON_STREAM_HRS"] = df["ON_STREAM_HRS"].clip(0, 24)       # 25 h days exist (clock change)
for c in ["AVG_DOWNHOLE_PRESSURE", "AVG_DOWNHOLE_TEMPERATURE"]:
    df.loc[df[c] <= 0, c] = np.nan                           # 0 = failed gauge, not 0 bar
df[VOLS] = df[VOLS].clip(lower=0)

# 4. Drop shut-in days (no flow) and rows with no oil measurement
df = df[(df["ON_STREAM_HRS"] > 0) & df["BORE_OIL_VOL"].notna()]
df = df[df["BORE_OIL_VOL"] > 0].reset_index(drop=True)

print(df.shape)
print(df.groupby("WELL")["DATEPRD"].agg(["min", "max", "count"]))
print((df.isna().mean() * 100).round(1).sort_values(ascending=False))
# ---- Cell 4: exploratory plots ----
fig, ax = plt.subplots(figsize=(11, 4.5))
for w, g in df.groupby("WELL"):
    ax.plot(g["DATEPRD"], g["BORE_OIL_VOL"], lw=0.7, label=w)
ax.set_ylabel("Oil volume (Sm$^3$/day)")
ax.set_title("Daily oil production by well, Volve field")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "oil_by_well.png", dpi=200)

corr = df[SENSORS + ["BORE_OIL_VOL"]].corr()
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Pearson correlation")
fig.tight_layout()
fig.savefig(FIG_DIR / "correlation.png", dpi=200)
plt.close("all")
# ---- Cell 5: feature engineering ----
def add_features(g):
    g = g.copy()
    g["DAYS_ON"] = (g["DATEPRD"] - g["DATEPRD"].min()).dt.days
    # Full-day equivalent oil rate, used by decline curve analysis
    g["OIL_RATE"] = g["BORE_OIL_VOL"] * 24 / g["ON_STREAM_HRS"]
    # Ratios from YESTERDAY's volumes (today's would leak the target)
    liquid = g["BORE_OIL_VOL"] + g["BORE_WAT_VOL"]
    g["WCUT_LAG1"] = (g["BORE_WAT_VOL"] / liquid).shift(1)
    g["GOR_LAG1"] = (g["BORE_GAS_VOL"] / g["BORE_OIL_VOL"]).shift(1)
    # Oil history
    g["OIL_LAG1"] = g["BORE_OIL_VOL"].shift(1)
    g["OIL_LAG7"] = g["BORE_OIL_VOL"].shift(7)
    g["OIL_ROLL7"] = g["BORE_OIL_VOL"].shift(1).rolling(7).mean()
    g["CUM_OIL_LAG1"] = g["BORE_OIL_VOL"].cumsum().shift(1)
    # Pressure-based helper
    g["WHP_X_CHOKE"] = g["AVG_WHP_P"] * g["AVG_CHOKE_SIZE_P"]
    return g

df = pd.concat([add_features(g) for _, g in df.groupby("WELL")], ignore_index=True)

SENSOR_FEATS = SENSORS + ["DAYS_ON", "WHP_X_CHOKE"]
HISTORY_FEATS = ["OIL_LAG1", "OIL_LAG7", "OIL_ROLL7", "CUM_OIL_LAG1",
                 "WCUT_LAG1", "GOR_LAG1"]
ALL_FEATS = SENSOR_FEATS + HISTORY_FEATS
TARGET = "BORE_OIL_VOL"
# ---- Cell 6: chronological train / validation / test split per well ----
def label_split(g):
    g = g.copy()
    n = len(g)
    n_test = int(n * TEST_FRAC)
    n_train_total = n - n_test
    n_val = int(n_train_total * VAL_FRAC)
    g["SPLIT"] = "train"
    g.iloc[n_train_total - n_val:n_train_total, g.columns.get_loc("SPLIT")] = "val"
    g.iloc[n_train_total:, g.columns.get_loc("SPLIT")] = "test"
    return g

df = pd.concat([label_split(g) for _, g in df.groupby("WELL")], ignore_index=True)
print(pd.crosstab(df["WELL"], df["SPLIT"]))

train = df[df["SPLIT"] == "train"]
val = df[df["SPLIT"] == "val"]
test = df[df["SPLIT"] == "test"]
fit_part = df[df["SPLIT"] != "test"]      # train + val, used by DCA
# ---- Cell 7: evaluation metrics ----
def wape(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    return 100 * np.abs(y - yhat).sum() / np.abs(y).sum()

def score(y, yhat, name):
    return {
        "model": name,
        "MAE": mean_absolute_error(y, yhat),
        "RMSE": np.sqrt(mean_squared_error(y, yhat)),
        "R2": r2_score(y, yhat),
        "WAPE_%": wape(y, yhat),
    }

results = []
preds = test[["WELL", "DATEPRD", TARGET]].copy()
# ---- Cell 8: Arps decline curve baseline ----
def arps_hyperbolic(t, qi, Di, b):
    return qi / np.power(1.0 + b * Di * t, 1.0 / b)

def arps_exponential(t, qi, Di):
    return qi * np.exp(-Di * t)

dca_params = {}
preds["DCA"] = np.nan

for w, g in fit_part.groupby("WELL"):
    t = g["DAYS_ON"].values.astype(float)
    q = g["OIL_RATE"].values
    # Fit only after the rate peak; the build-up period is not decline
    peak = np.argmax(pd.Series(q).rolling(30, min_periods=1).mean().values)
    t_fit, q_fit = t[peak:] - t[peak], q[peak:]
    qi0 = np.median(q_fit[:30])
    try:
        p, _ = curve_fit(arps_hyperbolic, t_fit, q_fit, p0=[qi0, 1e-3, 0.5],
                         bounds=([0, 1e-6, 1e-3], [qi0 * 5, 1.0, 2.0]),
                         maxfev=20000)
        model = lambda tt, p=p: arps_hyperbolic(tt, *p)
        dca_params[w] = dict(qi=p[0], Di=p[1], b=p[2], t_peak=t[peak])
    except RuntimeError:
        p, _ = curve_fit(arps_exponential, t_fit, q_fit, p0=[qi0, 1e-3],
                         bounds=([0, 1e-6], [qi0 * 5, 1.0]), maxfev=20000)
        model = lambda tt, p=p: arps_exponential(tt, *p)
        dca_params[w] = dict(qi=p[0], Di=p[1], b=0.0, t_peak=t[peak])

    m = preds["WELL"] == w
    tt = test.loc[test["WELL"] == w, "DAYS_ON"].values - t[peak]
    hrs = test.loc[test["WELL"] == w, "ON_STREAM_HRS"].values
    # Convert the full-day rate back to a daily volume using on-stream hours
    preds.loc[m, "DCA"] = model(tt) * hrs / 24

print(pd.DataFrame(dca_params).T.round(5))
results.append(score(preds[TARGET], preds["DCA"], "Arps DCA"))
# ---- Cell 9: XGBoost models ----
def fit_xgb(features):
    model = xgb.XGBRegressor(
        n_estimators=2000, learning_rate=0.03, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        reg_lambda=1.0, objective="reg:squarederror",
        early_stopping_rounds=100, random_state=SEED,
    )
    model.fit(train[features], train[TARGET],
              eval_set=[(val[features], val[TARGET])], verbose=False)
    print(f"best iteration: {model.best_iteration}")
    return model

# (a) operating data only: what the sensors alone can tell us
xgb_sensor = fit_xgb(SENSOR_FEATS)
preds["XGB_sensors"] = xgb_sensor.predict(test[SENSOR_FEATS])
results.append(score(preds[TARGET], preds["XGB_sensors"], "XGBoost (sensors)"))

# (b) operating data + production history: one-day-ahead forecast
xgb_all = fit_xgb(ALL_FEATS)
preds["XGB_all"] = xgb_all.predict(test[ALL_FEATS])
results.append(score(preds[TARGET], preds["XGB_all"], "XGBoost (sensors + history)"))
# ---- Cell 10: LSTM sequence model ----
LSTM_FEATS = SENSOR_FEATS + ["OIL_LAG1", "WCUT_LAG1", "GOR_LAG1"]

# Impute: forward-fill inside each well, then use training medians
seq_df = df.copy()
seq_df[LSTM_FEATS] = seq_df.groupby("WELL")[LSTM_FEATS].ffill()
medians = seq_df.loc[seq_df["SPLIT"] == "train", LSTM_FEATS].median()
seq_df[LSTM_FEATS] = seq_df[LSTM_FEATS].fillna(medians)

# Min-max scale with statistics from the training rows only
tr_rows = seq_df["SPLIT"] == "train"
x_min = seq_df.loc[tr_rows, LSTM_FEATS].min()
x_max = seq_df.loc[tr_rows, LSTM_FEATS].max()
seq_df[LSTM_FEATS] = (seq_df[LSTM_FEATS] - x_min) / (x_max - x_min + 1e-9)
y_scale = seq_df.loc[tr_rows, TARGET].max()

def make_windows(frame):
    X, y, split, idx = [], [], [], []
    for _, g in frame.groupby("WELL"):
        feats = g[LSTM_FEATS].values.astype(np.float32)
        target = (g[TARGET].values / y_scale).astype(np.float32)
        for i in range(WINDOW - 1, len(g)):
            X.append(feats[i - WINDOW + 1:i + 1])
            y.append(target[i])
            split.append(g["SPLIT"].iloc[i])
            idx.append(g.index[i])
    return np.stack(X), np.array(y), np.array(split), np.array(idx)

X, y, split, idx = make_windows(seq_df)
to_t = lambda a: torch.tensor(a)
Xtr, ytr = to_t(X[split == "train"]), to_t(y[split == "train"])
Xva, yva = to_t(X[split == "val"]), to_t(y[split == "val"])
Xte, idx_te = to_t(X[split == "test"]), idx[split == "test"]

class OilLSTM(nn.Module):
    def __init__(self, n_in, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=layers,
                            batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        out, _ = self.lstm(x)              # (batch, window, hidden)
        return self.head(out[:, -1]).squeeze(-1)   # use the last time step

net = OilLSTM(len(LSTM_FEATS))
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()
loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(Xtr, ytr), batch_size=64, shuffle=True)

best_val, best_state, patience, bad = np.inf, None, 15, 0
for epoch in range(200):
    net.train()
    for xb, yb in loader:
        opt.zero_grad()
        loss = loss_fn(net(xb), yb)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        v = loss_fn(net(Xva), yva).item()
    if v < best_val:
        best_val, best_state, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
    else:
        bad += 1
        if bad >= patience:
            print(f"early stop at epoch {epoch}")
            break

net.load_state_dict(best_state)
net.eval()
with torch.no_grad():
    lstm_pred = net(Xte).numpy() * y_scale

preds["LSTM"] = pd.Series(lstm_pred, index=idx_te).reindex(test.index).values
ok = preds["LSTM"].notna()
results.append(score(preds.loc[ok, TARGET], preds.loc[ok, "LSTM"], "LSTM (sensors + history)"))
# ---- Cell 11: compare models ----
res_df = pd.DataFrame(results).set_index("model").round(3)
print(res_df)
res_df.to_csv(RES_DIR / "temporal_test_results.csv")

# Per-well WAPE, to see where each model struggles
MODELS = ["DCA", "XGB_sensors", "XGB_all", "LSTM"]
per_well = pd.DataFrame({
    w: {m: wape(g.dropna(subset=[m])[TARGET], g[m].dropna()) for m in MODELS}
    for w, g in preds.groupby("WELL")
}).T.round(1)
print(per_well)
per_well.to_csv(RES_DIR / "per_well_wape.csv")

# Plot the test period of one well
w = "15/9-F-14"
g = preds[preds["WELL"] == w]
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(g["DATEPRD"], g[TARGET], "k", lw=1.2, label="Actual")
for m, style in [("DCA", "--"), ("XGB_sensors", "-"), ("XGB_all", "-"), ("LSTM", ":")]:
    ax.plot(g["DATEPRD"], g[m], style, lw=0.9, label=m)
ax.set_ylabel("Oil volume (Sm$^3$/day)")
ax.set_title(f"Test period, well {w}")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "test_period_F14.png", dpi=200)
plt.close("all")
# ---- Cell 12: blind-well test (leave one well out) ----
# Imagine a well with no flow meter: only its sensors are available.
BLIND_FEATS = SENSOR_FEATS                 # no oil history for the blind well
blind_rows = []
blind_preds = {}

for held_out in sorted(df["WELL"].unique()):
    others = df[df["WELL"] != held_out]
    target_well = df[df["WELL"] == held_out]
    # Early stopping on the last 15% (by date) of the other wells
    cut = others.groupby("WELL")["DATEPRD"].transform(lambda d: d.quantile(0.85))
    tr, va = others[others["DATEPRD"] <= cut], others[others["DATEPRD"] > cut]

    m = xgb.XGBRegressor(
        n_estimators=2000, learning_rate=0.03, max_depth=4,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
        early_stopping_rounds=100, random_state=SEED,
    )
    m.fit(tr[BLIND_FEATS], tr[TARGET], eval_set=[(va[BLIND_FEATS], va[TARGET])],
          verbose=False)
    yhat = m.predict(target_well[BLIND_FEATS])
    blind_preds[held_out] = (target_well["DATEPRD"].values, target_well[TARGET].values, yhat)
    row = score(target_well[TARGET], yhat, held_out)
    row["n_days"] = len(target_well)
    blind_rows.append(row)

blind_df = pd.DataFrame(blind_rows).rename(columns={"model": "held_out_well"})
blind_df = blind_df.set_index("held_out_well").round(3)
print(blind_df)
blind_df.to_csv(RES_DIR / "blind_well_results.csv")

dates, actual, yhat = blind_preds["15/9-F-15 D"]
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(dates, actual, "k", lw=1, label="Actual")
ax.plot(dates, yhat, lw=0.9, label="XGBoost, never trained on this well")
ax.set_ylabel("Oil volume (Sm$^3$/day)")
ax.set_title("Blind-well prediction, 15/9-F-15 D")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "blind_F15D.png", dpi=200)
plt.close("all")
# ---- Cell 13: explain the sensor model with SHAP ----
explainer = shap.TreeExplainer(xgb_sensor)
X_explain = test[SENSOR_FEATS].sample(min(2000, len(test)), random_state=SEED)
shap_values = explainer.shap_values(X_explain)

plt.figure()
shap.summary_plot(shap_values, X_explain, show=False)
plt.tight_layout()
plt.savefig(FIG_DIR / "shap_summary.png", dpi=200, bbox_inches="tight")
plt.close("all")

plt.figure()
shap.dependence_plot("AVG_CHOKE_SIZE_P", shap_values, X_explain, show=False)
plt.tight_layout()
plt.savefig(FIG_DIR / "shap_choke.png", dpi=200, bbox_inches="tight")
plt.close("all")

importance = pd.Series(np.abs(shap_values).mean(axis=0), index=SENSOR_FEATS)
print(importance.sort_values(ascending=False).round(2))
importance.to_csv(RES_DIR / "shap_importance.csv")
# ---- Cell 14: LSTM repeatability (three seeds, mean and range) ----
def train_lstm(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = OilLSTM(len(LSTM_FEATS))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xtr, ytr), batch_size=64, shuffle=True, generator=gen)
    best_val, best_state, bad = np.inf, None, 0
    for epoch in range(200):
        net.train()
        for xb, yb in loader:
            opt.zero_grad(); loss_fn(net(xb), yb).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = loss_fn(net(Xva), yva).item()
        if v < best_val:
            best_val, best_state, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 15:
                break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        p = net(Xte).numpy() * y_scale
    p = pd.Series(p, index=idx_te).reindex(test.index).values
    ok = ~np.isnan(p)
    return score(test[TARGET].values[ok], p[ok], f"LSTM seed {seed}")

lstm_runs = pd.DataFrame([train_lstm(s) for s in (1, 2, 3)]).set_index("model")
summary = lstm_runs.agg(["mean", "min", "max"])
print(lstm_runs.round(3)); print(summary.round(3))
lstm_runs.to_csv(RES_DIR / "lstm_three_runs.csv")
# ---- Cell 15: diagnostic, sensors-only XGBoost without DAYS_ON ----
# DAYS_ON for a late test day can exceed anything a given well saw in training,
# and the pooled trees then borrow the behaviour of another well at that age.
NO_AGE = [f for f in SENSOR_FEATS if f != "DAYS_ON"]
xgb_noage = fit_xgb(NO_AGE)
preds["XGB_sensors_noage"] = xgb_noage.predict(test[NO_AGE])
diag = pd.DataFrame([
    score(preds[TARGET], preds["XGB_sensors"], "XGBoost (sensors)"),
    score(preds[TARGET], preds["XGB_sensors_noage"], "XGBoost (sensors, no DAYS_ON)"),
]).set_index("model").round(3)
print(diag)
diag.to_csv(RES_DIR / "sensor_ablation.csv")
# ---- Cell 16: extension 16.1, hybrid DCA x XGBoost ratio model ----
def dca_rate(w, days_on):
    p = dca_params[w]
    t = np.maximum(np.asarray(days_on, float) - p["t_peak"], 0)
    if p["b"] == 0:
        return arps_exponential(t, p["qi"], p["Di"])
    return arps_hyperbolic(t, p["qi"], p["Di"], p["b"])

df["DCA_VOL"] = np.nan
for w, g in df.groupby("WELL"):
    df.loc[g.index, "DCA_VOL"] = dca_rate(w, g["DAYS_ON"]) * g["ON_STREAM_HRS"] / 24
df["RATIO"] = (df[TARGET] / df["DCA_VOL"]).clip(0, 5)   # clip: tiny DCA values blow up the ratio

HYB_FEATS = NO_AGE                      # DCA already carries the time trend
tr_h, va_h, te_h = (df[df["SPLIT"] == s] for s in ("train", "val", "test"))
hyb = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.03, max_depth=5, subsample=0.8,
                       colsample_bytree=0.8, min_child_weight=5, early_stopping_rounds=100,
                       random_state=SEED)
hyb.fit(tr_h[HYB_FEATS], tr_h["RATIO"], eval_set=[(va_h[HYB_FEATS], va_h["RATIO"])], verbose=False)
preds["HYBRID"] = (te_h["DCA_VOL"] * hyb.predict(te_h[HYB_FEATS])).values
results.append(score(preds[TARGET], preds["HYBRID"], "Hybrid DCA x XGBoost (sensors)"))

final = pd.DataFrame(results).set_index("model").round(3)
print(final)
final.to_csv(RES_DIR / "temporal_test_results.csv")
per_well = pd.DataFrame({
    w: {m: wape(g.dropna(subset=[m])[TARGET], g[m].dropna())
        for m in ["DCA", "XGB_sensors", "XGB_sensors_noage", "HYBRID", "XGB_all", "LSTM"]}
    for w, g in preds.groupby("WELL")
}).T.round(1)
print(per_well)
per_well.to_csv(RES_DIR / "per_well_wape.csv")

w = "15/9-F-14"
g = preds[preds["WELL"] == w]
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(g["DATEPRD"], g[TARGET], "k", lw=1.2, label="Actual")
ax.plot(g["DATEPRD"], g["DCA"], "--", lw=0.9, label="DCA")
ax.plot(g["DATEPRD"], g["HYBRID"], lw=0.9, label="Hybrid DCA x XGBoost")
ax.set_ylabel("Oil volume (Sm$^3$/day)"); ax.set_title(f"Hybrid model, test period, well {w}")
ax.legend(); fig.tight_layout(); fig.savefig(FIG_DIR / "hybrid_F14.png", dpi=200); plt.close("all")


import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    GridSearchCV,
    cross_val_score,
)
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


SEED = 42
np.random.seed(SEED)

t0 = time.time()

os.makedirs("out", exist_ok=True)
os.makedirs("figs", exist_ok=True)


if not os.path.exists("Dataset.xlsx"):
    sys.exit("Dataset.xlsx not found - copy it into this folder first")



#  DATA QUALITY AND CLEANING


print("[1/6] data quality")

df = pd.read_excel("Dataset.xlsx")

print("raw shape:", df.shape)
print("\nmissing values:")
print(df.isna().sum()[df.isna().sum() > 0])

log = []
n = len(df)

df = df.drop_duplicates()
log.append(("exact duplicate rows dropped", n - len(df)))

n = len(df)

df = df.drop_duplicates("admission_id", keep="first")
log.append(("repeated admission_id dropped", n - len(df)))

log.append((
    "hospital_site lower-case labels fixed",
    (df.hospital_site != df.hospital_site.str.title()).sum()
))

df["hospital_site"] = df["hospital_site"].str.strip().str.title()

log.append((
    "'Resp. disease' -> Respiratory",
    (df.primary_condition == "Resp. disease").sum()
))

df["primary_condition"] = df["primary_condition"].replace({
    "Resp. disease": "Respiratory"
})

m = df.age_years > 110
log.append(("age 151 set to missing", m.sum()))
df.loc[m, "age_years"] = np.nan

m = df.heart_rate <= 0
log.append(("negative heart rate set to missing", m.sum()))
df.loc[m, "heart_rate"] = np.nan

m = df.bmi > 100
log.append(("bmi x10 (e.g. 260) divided by 10", m.sum()))
df.loc[m, "bmi"] = df.loc[m, "bmi"] / 10

m = df.temperature_c > 50
log.append(("temperature in F converted to C", m.sum()))
df.loc[m, "temperature_c"] = (
    (df.loc[m, "temperature_c"] - 32) * 5 / 9
).round(1)

m = df.oxygen_saturation_pct <= 1
log.append(("spo2 given as fraction -> x100", m.sum()))
df.loc[m, "oxygen_saturation_pct"] = (
    df.loc[m, "oxygen_saturation_pct"] * 100
)

dd = (df.discharge_date - df.admission_date).dt.days

m = df.los_days.isna() & (dd >= 0)
log.append(("missing los filled from dates", m.sum()))
df.loc[m, "los_days"] = dd[m]

bad = dd != df.los_days

log.append((
    "  of which date gap = los + 3 days exactly",
    (bad & (dd - df.los_days == 3)).sum()
))

log.append((
    "  of which discharge before admission",
    (bad & (dd < 0)).sum()
))

log.append((
    "rows dropped: los/dates disagree or discharge before admission",
    bad.sum()
))

df = df[~bad].copy()

yob = df.admission_date.dt.year - df.age_years

log.append((
    "check: patients with >1 recorded sex",
    (df.groupby("patient_id").sex.nunique() > 1).sum()
))

log.append((
    "check: patients with birth year varying >1y",
    (
        (yob.groupby(df.patient_id).agg(lambda s: s.max() - s.min())) > 1
    ).sum()
))

log.append((
    "check: same patient + same admission date (rows)",
    df.duplicated(["patient_id", "admission_date"], keep=False).sum()
))

s = df.sort_values(["patient_id", "admission_date"])

log.append((
    "check: next admission starts before previous discharge",
    (
        s.groupby("patient_id").admission_date.shift(-1)
        < s.discharge_date
    ).sum()
))

log.append((
    "check: chronic_disease_count > comorbidity_count",
    (df.chronic_disease_count > df.comorbidity_count).sum()
))

print("\ncleaning log:")

for a, b in log:
    print(f"  {a}: {b}")

print("clean shape:", df.shape)

pd.DataFrame(
    log,
    columns=["step", "count"]
).to_csv("out/cleaning_log.csv", index=False)


num = [
    "age_years",
    "bmi",
    "prior_admissions_12m",
    "comorbidity_count",
    "chronic_disease_count",
    "heart_rate",
    "systolic_bp",
    "temperature_c",
    "oxygen_saturation_pct",
    "hemoglobin_g_dl",
    "wbc_10e9_l",
    "crp_mg_l",
    "creatinine_mg_dl",
]

cat = [
    "hospital_site",
    "sex",
    "admission_type",
    "primary_condition",
    "triage_acuity",
    "referral_source",
    "admission_shift",
    "initial_ward",
    "insurance_type",
]

y_col = "los_days"



# EXPLORATORY DATA ANALYSIS


print("\n[2/6] EDA")

print("los summary:")
print(df[y_col].describe())

grp = []

for c in [
    "admission_type",
    "triage_acuity",
    "hospital_site",
    "primary_condition",
    "initial_ward",
    "sex",
]:
    g = df.groupby(c)[y_col].agg([
        "count",
        "mean",
        "median"
    ]).round(2)

    g.insert(0, "var", c)

    grp.append(
        g.reset_index().rename(columns={c: "level"})
    )

grp = pd.concat(grp)

grp.to_csv("out/eda_groups.csv", index=False)

print(grp.to_string(index=False))

cor = (
    df[num + [y_col]]
    .corr(method="spearman")[y_col]
    .drop(y_col)
    .sort_values()
)

cor.to_csv("out/eda_spearman.csv")

print("\nspearman corr with los:")
print(cor.round(3))


# Figure 1: LOS distribution

plt.figure(figsize=(6, 4))

df[y_col].plot.hist(
    bins=np.arange(-0.5, df[y_col].max() + 1.5, 1),
    edgecolor="k"
)

plt.xlabel("los (days)")
plt.title("Length of stay")
plt.tight_layout()

plt.savefig("figs/fig1_los_hist.png", dpi=120)
plt.close()


# Figure 2: LOS by triage and admission type

fig, ax = plt.subplots(1, 2, figsize=(10, 4))

df.boxplot(y_col, by="triage_acuity", ax=ax[0])
df.boxplot(y_col, by="admission_type", ax=ax[1])

for a in ax:
    a.set_ylabel("los (days)")

plt.suptitle("")
plt.tight_layout()

plt.savefig("figs/fig2_los_triage_type.png", dpi=120)
plt.close()


# Figure 3: LOS by hospital site and primary condition

fig, ax = plt.subplots(1, 2, figsize=(11, 4))

df.groupby("hospital_site")[y_col].mean().sort_values().plot.barh(
    ax=ax[0]
)

df.groupby("primary_condition")[y_col].mean().sort_values().plot.barh(
    ax=ax[1]
)

ax[0].set_xlabel("mean los (days)")
ax[1].set_xlabel("mean los (days)")

plt.tight_layout()

plt.savefig("figs/fig3_los_site_condition.png", dpi=120)
plt.close()


# Figure 4: Spearman correlation

plt.figure(figsize=(6, 4.5))

cor.plot.barh()

plt.xlabel("spearman correlation with los")
plt.tight_layout()

plt.savefig("figs/fig4_corr.png", dpi=120)
plt.close()



# TRAIN-TEST SPLIT AND MODEL DEVELOPMENT


print("\n[3/6] split + models")

X = df[num + cat]
y = df[y_col]

grp_id = df["patient_id"]

gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=SEED
)

tr, te = next(gss.split(X, y, grp_id))

Xtr, Xte = X.iloc[tr], X.iloc[te]
ytr, yte = y.iloc[tr], y.iloc[te]

print(
    f"train {len(tr)} rows / test {len(te)} rows, patient overlap:",
    len(set(grp_id.iloc[tr]) & set(grp_id.iloc[te]))
)

cv = GroupKFold(n_splits=5)

g_tr = grp_id.iloc[tr]


# Preprocessing pipeline

pre = ColumnTransformer([
    (
        "num",
        Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
        ]),
        num,
    ),
    (
        "cat",
        OneHotEncoder(handle_unknown="ignore"),
        cat,
    ),
])


# Models

models = {
    "baseline": (
        DummyRegressor(strategy="mean"),
        {}
    ),

    "ridge": (
        Ridge(),
        {"m__alpha": [0.1, 1, 10, 100]}
    ),

    "hgb": (
        HistGradientBoostingRegressor(
            random_state=SEED,
            max_iter=300,
            min_samples_leaf=50
        ),
        {
            "m__learning_rate": [0.03, 0.1],
            "m__max_leaf_nodes": [7, 15]
        }
    ),
}


res = []
fit = {}

for k, (m, p) in models.items():

    pipe = Pipeline([
        ("pre", pre),
        ("m", m)
    ])

    if p:

        gs = GridSearchCV(
            pipe,
            p,
            cv=cv,
            scoring="neg_mean_absolute_error"
        )

        gs.fit(Xtr, ytr, groups=g_tr)

        best = gs.best_estimator_
        i = gs.best_index_

        cv_m = -gs.best_score_
        cv_s = gs.cv_results_["std_test_score"][i]

        print(k, "best params:", gs.best_params_)

    else:

        s = -cross_val_score(
            pipe,
            Xtr,
            ytr,
            groups=g_tr,
            cv=cv,
            scoring="neg_mean_absolute_error"
        )

        cv_m = s.mean()
        cv_s = s.std()

        best = pipe.fit(Xtr, ytr)

    pr = np.clip(best.predict(Xte), 0, None)

    res.append({
        "model": k,
        "cv_mae": cv_m,
        "cv_mae_sd": cv_s,
        "test_mae": mean_absolute_error(yte, pr),
        "test_rmse": root_mean_squared_error(yte, pr),
    })

    fit[k] = (best, pr)


res = pd.DataFrame(res).round(3)

res.to_csv("out/model_results.csv", index=False)

print(res.to_string(index=False))

win = res.sort_values("cv_mae").iloc[0]["model"]

mdl, pr = fit[win]

print("selected:", win)


# ============================================================
# 4. TEMPORAL VALIDATION
# ============================================================

print("\n[4/6] temporal check")

cut = pd.Timestamp("2025-07-01")

early = (df.admission_date < cut).values
late = ~early

seen = grp_id[late].isin(set(grp_id[early])).values

tmp = []

for k in fit:

    m = clone(fit[k][0]).fit(X[early], y[early])

    p = np.clip(m.predict(X[late]), 0, None)

    for nm, mk in [
        ("all later admissions", np.ones(late.sum(), bool)),
        ("later, new patients only", ~seen),
    ]:

        tmp.append({
            "model": k,
            "test_set": nm,
            "n": mk.sum(),
            "mae": mean_absolute_error(y[late][mk], p[mk]),
            "rmse": root_mean_squared_error(y[late][mk], p[mk]),
        })


tmp = pd.DataFrame(tmp).round(3)

tmp.to_csv("out/temporal_results.csv", index=False)

print(
    f"train < {cut.date()}: {early.sum()} rows, "
    f"test >= {cut.date()}: {late.sum()} rows "
    f"({seen.sum()} from patients also seen earlier)"
)

print(tmp.to_string(index=False))



#  MODEL EVALUATION AND ERROR ANALYSIS


print("\n[5/6] evaluation")

out = pd.DataFrame({
    "admission_id": df["admission_id"].iloc[te].values,
    "actual_los_days": yte.values,
    "predicted_los_days": pr.round(2),
})

out.to_csv("predictions.csv", index=False)

t = df.iloc[te].copy()

t["pred"] = pr.round(2)
t["err"] = (t["pred"] - t[y_col]).round(2)
t["abs_err"] = t["err"].abs()

print(
    f"overall bias {t.err.mean():.2f} days, "
    f"over-predicted {(t.err > 0).mean():.0%}, "
    f"under-predicted {(t.err < 0).mean():.0%}"
)


# Error by LOS group

t["los_grp"] = pd.cut(
    t[y_col],
    [-1, 1, 3, 5, 7, 100],
    labels=["0-1", "2-3", "4-5", "6-7", "8+"]
)

by_los = t.groupby(
    "los_grp",
    observed=True
).agg(
    n=("err", "size"),
    mae=("abs_err", "mean"),
    bias=("err", "mean"),
    mean_pred=("pred", "mean")
).round(2)

by_los.to_csv("out/error_by_los.csv")

print("error by actual los:")
print(by_los.to_string())


# Ten largest prediction errors

cols = [
    "admission_id",
    y_col,
    "pred",
    "err",
    "age_years",
    "admission_type",
    "triage_acuity",
    "primary_condition",
    "hospital_site",
    "comorbidity_count",
    "crp_mg_l",
    "discharge_disposition",
    "procedure_count",
]

big = t.sort_values("abs_err", ascending=False)

top = big.head(10)[cols]

top.to_csv("out/top_errors.csv", index=False)

print("10 largest errors:")
print(top.to_string(index=False))


# Comparison of top 50 errors with remaining errors

b50 = big.head(50)
rest = big.iloc[50:]

summ = pd.DataFrame({

    "top50": [
        b50[y_col].mean(),
        (b50.err < 0).mean(),
        b50.procedure_count.mean(),
        b50.comorbidity_count.mean(),
        (b50.triage_acuity == "High").mean(),
    ],

    "rest": [
        rest[y_col].mean(),
        (rest.err < 0).mean(),
        rest.procedure_count.mean(),
        rest.comorbidity_count.mean(),
        (rest.triage_acuity == "High").mean(),
    ],

}, index=[
    "mean_actual_los",
    "share_under_predicted",
    "mean_procedures (post-admission)",
    "mean_comorbidities",
    "share_high_triage",
]).round(2)

summ.to_csv("out/large_error_summary.csv")

print(summ.to_string())


# Subgroup performance

t["age_grp"] = pd.cut(
    t.age_years,
    [0, 40, 65, 80, 200],
    labels=["<40", "40-64", "65-79", "80+"],
    right=False
)

t["age_grp"] = (
    t["age_grp"]
    .cat.add_categories("missing")
    .fillna("missing")
)

sub = []

for c in [
    "hospital_site",
    "age_grp",
    "triage_acuity",
    "sex",
    "admission_type",
    "insurance_type",
    "discharge_disposition",
]:

    nm = (
        c + " (retrospective)"
        if c == "discharge_disposition"
        else c
    )

    for v, g in t.groupby(c, observed=True):

        sub.append({
            "var": nm,
            "level": v,
            "n": len(g),
            "mean_los": g[y_col].mean(),
            "mae": g["abs_err"].mean(),
            "rmse": np.sqrt((g["err"] ** 2).mean()),
            "bias": g["err"].mean(),
        })


sub = pd.DataFrame(sub).round(2)

sub.to_csv("out/subgroups.csv", index=False)

print("subgroup performance:")
print(sub.to_string(index=False))



#  FEATURE IMPORTANCE AND FINAL FIGURE


print("\n[6/6] importance + figure")

pi = permutation_importance(
    mdl,
    Xte,
    yte,
    scoring="neg_mean_absolute_error",
    n_repeats=5,
    random_state=SEED
)

imp = (
    pd.Series(pi.importances_mean, index=Xte.columns)
    .sort_values(ascending=False)
    .round(4)
)

imp.to_csv("out/importance.csv", header=["mae_increase"])

print("permutation importance (mae increase):")
print(imp.head(8).to_string())


# Figure 5: Actual vs predicted LOS

rng = np.random.default_rng(SEED)

plt.figure(figsize=(5, 5))

plt.scatter(
    yte + rng.uniform(-0.2, 0.2, len(yte)),
    pr,
    s=6,
    alpha=0.4
)

lim = [0, max(yte.max(), pr.max()) + 1]

plt.plot(lim, lim, "r--")

plt.xlabel("actual los (jittered)")
plt.ylabel("predicted los")
plt.title(f"{win}: held-out patients")

plt.tight_layout()

plt.savefig("figs/fig5_actual_vs_pred.png", dpi=120)
plt.close()


print(f"\ndone in {time.time() - t0:.0f}s")

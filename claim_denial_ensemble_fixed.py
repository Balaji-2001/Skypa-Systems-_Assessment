import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

SEED = 7
REVIEW_CAPACITY_PER_DAY = 150

# days_to_payment removed (only known after the payer responds = target leakage)
FEATURES = ["prior_auth", "needs_auth", "late_filing", "days_to_submit",
            "service_code", "billed_amount_k", "patient_denial_rate"]


def load_claims(n_closed=10000, n_pending=500, n_patients=2000):
    rng = np.random.default_rng(SEED)
    n = n_closed + n_pending
    closed_dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 547, n_closed), unit="D")
    pending_dates = pd.Timestamp("2025-07-01") + pd.to_timedelta(rng.integers(0, 5, n_pending), unit="D")
    df = pd.DataFrame({
        "claim_id": [f"C{i:05d}" for i in range(n)],
        "patient_id": rng.integers(0, n_patients, n),
        "service_date": list(closed_dates) + list(pending_dates),
        "service_type": rng.choice(["Visit", "Lab", "Imaging", "Surgery"], n, p=[0.5, 0.2, 0.2, 0.1]),
        "days_to_submit": rng.gamma(2.0, 14.0, n).round().astype(int),
        "billed_amount": rng.lognormal(5.5, 1.0, n).round(2),
        "status": ["closed"] * n_closed + ["pending"] * n_pending,
    })
    df["needs_auth"] = df.service_type.isin(["Imaging", "Surgery"]).astype(int)
    df["prior_auth"] = (rng.random(n) < np.where(df.needs_auth == 1, 0.8, 0.1)).astype(int)
    patient_risk = rng.normal(0, 0.8, n_patients)[df.patient_id]
    score = -2.5 + patient_risk
    score += 2.0 * ((df.needs_auth == 1) & (df.prior_auth == 0))
    score += 1.5 * (df.days_to_submit > 90)
    df["denied"] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(float)
    df["days_to_payment"] = np.where(df.denied == 1, rng.gamma(6, 9, n), rng.gamma(5, 7, n)).round()
    df.loc[df.status == "pending", ["denied", "days_to_payment"]] = np.nan
    return df


def add_basic_features(df):
    df["late_filing"] = (df.days_to_submit > 90).astype(int)
    df["billed_amount_k"] = df.billed_amount / 1000
    df["service_code"] = df.service_type.map({"Visit": 0, "Lab": 1, "Imaging": 2, "Surgery": 3})
    return df


def precision_recall(y_true, y_pred):
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1)   # recall uses fn (bug fixed)


class Ensemble:
    def __init__(self, scaler):
        self.scaler = scaler
        self.models = {
            "random_forest": RandomForestClassifier(300, min_samples_leaf=20, random_state=SEED, n_jobs=-1),
            "extra_trees": ExtraTreesClassifier(300, min_samples_leaf=20, random_state=SEED, n_jobs=-1),
            "boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, random_state=SEED),
            "neural_net": MLPClassifier((32, 16), alpha=1e-2, early_stopping=True, max_iter=300, random_state=SEED),
        }

    def _x(self, d):
        return self.scaler.transform(d[FEATURES])

    def fit(self, d, y):
        for m in self.models.values():
            m.fit(self._x(d), y)
        return self

    def proba(self, d):
        return np.mean([m.predict_proba(self._x(d))[:, 1] for m in self.models.values()], axis=0)


def main():
    df = load_claims()
    closed = df[df.status == "closed"].sort_values("service_date", kind="stable").reset_index(drop=True)
    pending = df[df.status == "pending"].copy()
    print(f"Closed claims: {len(closed):,} | Pending claims: {len(pending)} | Denial rate: {closed.denied.mean():.1%}")

    # patient history using ONLY earlier claims (no own label, no future labels), smoothed to base rate
    base = closed.denied.mean()
    g = closed.groupby("patient_id")["denied"]
    prior_n = g.cumcount()
    prior_sum = g.cumsum() - closed.denied
    closed["patient_denial_rate"] = (prior_sum + 2 * base) / (prior_n + 2)
    hist = closed.groupby("patient_id").denied.agg(["sum", "count"])
    pending = pending.join(hist, on="patient_id")
    pending[["sum", "count"]] = pending[["sum", "count"]].fillna(0)
    pending["patient_denial_rate"] = (pending["sum"] + 2 * base) / (pending["count"] + 2)
    closed, pending = add_basic_features(closed), add_basic_features(pending)

    # real time split, natural class balance: 60% train / 20% validation / 20% test (newest)
    n = len(closed)
    a, b = int(n * 0.6), int(n * 0.8)
    train, val, test = closed.iloc[:a], closed.iloc[a:b], closed.iloc[b:]

    scaler = StandardScaler().fit(train[FEATURES])           # fit on train only
    model = Ensemble(scaler).fit(train, train.denied)

    # calibration + threshold chosen on validation, never on test
    cal = IsotonicRegression(out_of_bounds="clip").fit(model.proba(val), val.denied)
    pv = cal.predict(model.proba(val))
    best_t, best_f1 = 0.1, 0
    for t in np.arange(0.05, 0.90, 0.01):
        p, r = precision_recall(val.denied.values, (pv >= t).astype(int))
        f1 = 2 * p * r / max(p + r, 1e-9)
        if f1 > best_f1:
            best_t, best_f1 = t, f1

    pt = cal.predict(model.proba(test))
    y = test.denied.values
    p, r = precision_recall(y, (pt >= best_t).astype(int))
    print("\n=== Test results (newest 20% of closed claims, natural class balance) ===")
    print(f"Test denial rate : {y.mean():.1%}")
    print(f"ROC AUC          : {roc_auc_score(y, pt):.3f}")
    print(f"PR AUC           : {average_precision_score(y, pt):.3f}  (random = {y.mean():.3f})")
    print(f"Brier score      : {brier_score_loss(y, pt):.4f}  (predict base rate = {brier_score_loss(y, np.full(len(y), train.denied.mean())):.4f})")
    print(f"Threshold (val)  : {best_t:.2f}")
    print(f"Precision        : {p:.3f}")
    print(f"Recall           : {r:.3f}")

    print("\n=== Individual models (test ROC AUC) ===")
    for name, m in model.models.items():
        print(f"  {name:<15} AUC {roc_auc_score(y, m.predict_proba(model._x(test))[:, 1]):.3f}")

    # production: calibrated risk, flag above threshold, cap at 150 per day by highest risk
    pending["risk"] = cal.predict(model.proba(pending))
    pending["day"] = pending.service_date.dt.date
    pending["rank"] = pending.groupby("day").risk.rank(ascending=False, method="first")
    pending["hold"] = (pending.risk >= best_t) & (pending["rank"] <= REVIEW_CAPACITY_PER_DAY)
    print("\n=== This week's pending claims ===")
    print(f"Claims held for review: {int(pending.hold.sum())} of {len(pending)}")
    print(f"Held per day          : {pending.groupby('day').hold.sum().astype(int).to_dict()}")
    print(f"Mean predicted risk   : {pending.risk.mean():.1%}")


if __name__ == "__main__":
    main()

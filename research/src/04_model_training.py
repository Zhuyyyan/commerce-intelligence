"""Run with python 04_model_training.py. Select by mean validation AP."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics as m
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
RESULTS, FIGURES, MODELS = (ROOT / d for d in ("results", "figures", "models"))
SEED = 2026
CAT = "Month OperatingSystems Browser Region TrafficType VisitorType Weekend".split()
EXTRA = "ProductRelatedPageShare ProductRelatedDurationShare AverageProductPageDuration".split()
BASE = ("Administrative Administrative_Duration Informational Informational_Duration "
        "ProductRelated ProductRelated_Duration BounceRates ExitRates PageValues SpecialDay").split() + CAT
ALGORITHMS = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    "Random Forest": RandomForestClassifier(random_state=SEED),
    "Support Vector Machine": SVC(random_state=SEED),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
}
METRICS = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"]


def load_split(split):
    frames = []
    for kind, features in [("base", BASE), ("engineered", BASE + EXTRA)]:
        path = DATA / f"{split}_{kind}.csv"
        df = pd.read_csv(path)
        if set(df) != set(features + ["Revenue", "group_id"]):
            raise ValueError(f"{path}: unexpected columns {list(df)}")
        missing = df.isna().sum()
        if missing.any():
            raise ValueError(f"{path}: missing values {missing[missing > 0]}")
        if set(df.Revenue) != {0, 1}:
            raise ValueError(f"{path}: invalid Revenue {df.Revenue.unique()}")
        if not np.isfinite(df.drop(columns=CAT).to_numpy(dtype=float)).all():
            raise ValueError(f"{path}: nonfinite values")
        print(path.name, df.shape, "groups", df.group_id.nunique(), flush=True)
        frames.append(df)
    base, full = frames
    pd.testing.assert_frame_equal(base, full[base.columns], check_exact=True)
    return full


def build(columns, name):
    from sklearn.base import clone
    numeric = [c for c in columns if c not in CAT]
    transform = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ])
    return make_pipeline(transform, clone(ALGORITHMS[name]))


def evaluate(pipe, x, y):
    pred = pipe.predict(x)
    # SVM margins preserve ranking without internal ungrouped calibration.
    score = (pipe.decision_function(x) if hasattr(pipe, "decision_function")
             else pipe.predict_proba(x)[:, 1])
    values = [m.accuracy_score(y, pred), m.precision_score(y, pred, zero_division=0),
              m.recall_score(y, pred), m.f1_score(y, pred),
              m.roc_auc_score(y, score), m.average_precision_score(y, score)]
    return dict(zip(METRICS, values)), score, m.confusion_matrix(y, pred, labels=[0, 1])


def validate(name, x, y, folds):
    rows = []
    for i, (a, b) in enumerate(folds, 1):
        pipe = build(x.columns, name).fit(x.iloc[a], y.iloc[a])
        scores, _, _ = evaluate(pipe, x.iloc[b], y.iloc[b])
        rows.append(dict(Model=name, Fold=i, **scores))
    print("CV complete:", name, flush=True)
    return rows


def plot(scheme, y, predictions):
    roc, ax = plt.subplots(figsize=(8, 6))
    pr, bx = plt.subplots(figsize=(8, 6))
    cm, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    cm.suptitle(scheme + " | Test confusion matrices")
    for panel, (name, scores, score, matrix) in zip(axes.flat, predictions):
        fpr, tpr, _ = m.roc_curve(y, score)
        precision, recall, _ = m.precision_recall_curve(y, score)
        ax.plot(fpr, tpr, label=f"{name} ({scores['ROC-AUC']:.3f})")
        bx.step(recall, precision, where="post", label=f"{name} ({scores['PR-AUC']:.3f})")
        m.ConfusionMatrixDisplay(matrix).plot(ax=panel, cmap="Blues", colorbar=False, values_format="d")
        panel.set_title(name)
    ax.plot([0, 1], [0, 1], "k--")
    bx.axhline(y.mean(), color="black", ls="--")
    ax.set(title=scheme + " | Test ROC (AUC)", xlabel="False positive rate", ylabel="True positive rate")
    bx.set(title=scheme + " | Test precision-recall (AP)", xlabel="Recall", ylabel="Precision")
    ax.legend(loc="lower right")
    bx.legend(loc="lower left", fontsize=8)
    for fig, label in [(roc, "roc"), (pr, "pr"), (cm, "confusion")]:
        fig.savefig(FIGURES / f"04_{scheme.replace(' ', '_')}_{label}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def save(frame, name):
    frame.to_csv(RESULTS / f"04_{name}.csv", index=False, encoding="utf-8-sig")


def main():
    for folder in (RESULTS, FIGURES, MODELS):
        folder.mkdir(parents=True, exist_ok=True)
    train, test = load_split("train"), load_split("test")
    y, groups = train.Revenue, train.group_id
    if set(groups) & set(test.group_id):
        raise ValueError("Train/test group overlap")
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    folds = list(splitter.split(train[BASE], y, groups))
    for a, b in folds:
        if set(groups.iloc[a]) & set(groups.iloc[b]) or min(y.iloc[a].nunique(), y.iloc[b].nunique()) < 2:
            raise ValueError("Invalid grouped fold")
    print("Group checks passed. Validation sizes:", [len(b) for _, b in folds])
    schemes = {"Base": BASE, "Engineered": BASE + EXTRA}
    for key, cols in list(schemes.items()):
        schemes[key + " without PageValues"] = [c for c in cols if c != "PageValues"]

    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for scheme, cols in schemes.items():
            print("CV:", scheme, len(cols), flush=True)
            x = train[cols]
            jobs = [pool.submit(validate, name, x, y, folds) for name in ALGORITHMS]
            for job in jobs:
                rows.extend(dict(Scheme=scheme, **r) for r in job.result())
    raw = pd.DataFrame(rows)
    save(raw, "cv_folds")
    keys = ["Scheme", "Model"]
    cv = raw.groupby(keys, sort=False)[METRICS].agg(["mean", "std"])
    cv.columns = ["_".join(pair) for pair in cv.columns]
    cv = cv.reset_index()
    cv["Selected"] = cv.index.isin(cv.groupby("Scheme")["PR-AUC_mean"].idxmax())
    save(cv, "cv_results")
    print(cv.loc[cv.Selected, keys + ["PR-AUC_mean", "PR-AUC_std"]].to_string(index=False))

    tests = []
    for scheme, cols in schemes.items():
        predictions = []
        winner = cv.loc[(cv.Scheme == scheme) & cv.Selected, "Model"].item()
        for name in ALGORITHMS:
            print("Final fit:", scheme, name, flush=True)
            pipe = build(cols, name).fit(train[cols], y)
            if name == winner:
                joblib.dump(pipe, MODELS / f"04_{scheme.replace(' ', '_')}.joblib")
            scores, score, matrix = evaluate(pipe, test[cols], test.Revenue)
            predictions.append((name, scores, score, matrix))
            tests.append(dict(Scheme=scheme, Model=name, **scores,
                              **dict(zip(["TN", "FP", "FN", "TP"], matrix.ravel()))))
        plot(scheme, test.Revenue, predictions)
    final = pd.DataFrame(tests)
    save(final, "test_results")
    save(cv.merge(final.rename(columns={k: "Test_" + k for k in METRICS}),
                  on=keys, validate="one_to_one"), "model_comparison")
    print("Finished:", RESULTS, FIGURES, MODELS)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

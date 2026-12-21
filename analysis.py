"""Reproduce the two analyses from the bundled Palmer Penguins observations."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
SPECIES = ["Adelie", "Chinstrap", "Gentoo"]
SEED = 1097


def save(table, name):
    table.to_csv(OUT / (name + ".csv"), float_format="%.10g")


def prepare():
    data = pd.read_csv(ROOT / "data" / "penguins.csv", na_values=["NA"])
    data.index = pd.RangeIndex(1, len(data) + 1, name="record")
    required = FEATURES + ["species", "year"]
    data["species"] = data.species.str.strip()
    for col in FEATURES + ["year"]:
        data[col] = pd.to_numeric(data[col], errors="raise")
    save(data.isna().sum().to_frame("missing"), "missing_values")
    # Matching measurements alone are not evidence that two birds are identical.
    if data.duplicated().any():
        raise ValueError("Review full duplicate records before continuing.")
    save(data[data[required].isna().any(axis=1)], "excluded_rows")
    clean = data.dropna(subset=required).copy()
    x = clean[FEATURES]
    if not np.isfinite(x).all().all() or (x <= 0).any().any() or (x.std() == 0).any():
        raise ValueError("Review impossible or constant measurements.")
    if set(clean.species) != set(SPECIES) or set(clean.year) != {2007, 2008, 2009}:
        raise ValueError("Unexpected classes or years.")
    q1, q3 = x.quantile(.25), x.quantile(.75)
    flags = (x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))
    save(flags.sum().to_frame("outside_1.5_IQR"), "outlier_counts")
    save(clean, "clean")
    save(x.describe().T, "summary")
    save(clean.groupby("species")[FEATURES].agg(["mean", "std"]), "by_species")
    save(pd.crosstab(clean.species, clean.year), "counts")
    print(f"{len(data)} records, {len(clean)} usable, {flags.any(axis=1).sum()} flagged.")
    return clean


def associations(data):
    save(data[FEATURES].corr(), "correlations")
    results = []
    for group, df in [("All", data), *data.groupby("species")]:
        a, b = df.flipper_length_mm, df.body_mass_g
        test = stats.pearsonr(a, b)
        lo, hi = test.confidence_interval(.95)
        results.append([group, len(df), test.statistic, lo, hi, test.pvalue,
                        stats.spearmanr(a, b).statistic])
    save(pd.DataFrame(results, columns=["sample", "n", "r", "low95", "high95", "p", "rho"])
         .set_index("sample"), "association")


def principal_components(data):
    # Sample SD makes the sample covariance of Z exactly the correlation matrix.
    x = data[FEATURES]
    z = (x - x.mean()) / x.std(ddof=1)
    save(z, "standardized")
    n, p = z.shape
    r = z.corr().to_numpy()
    bartlett = -(n - 1 - (2*p + 5)/6) * np.linalg.slogdet(r)[1]
    df = p * (p - 1) // 2
    inv = np.linalg.inv(r)
    partial = -inv / np.sqrt(np.outer(inv.diagonal(), inv.diagonal()))
    np.fill_diagonal(partial, 0)
    common = ((r - np.eye(p))**2).sum(axis=0)
    total = common + (partial**2).sum(axis=0)
    save(pd.Series(common / total, index=FEATURES, name="MSA"), "sampling_adequacy")
    diagnostics = {"KMO": common.sum()/total.sum(), "Bartlett_chi2": bartlett,
                   "df": df, "p": stats.chi2.sf(bartlett, df)}
    save(pd.Series(diagnostics, name="value"), "pca_diagnostics")
    model = PCA(svd_solver="full").fit(z)
    names = [f"PC{i+1}" for i in range(p)]
    scores = pd.DataFrame(model.transform(z), index=z.index, columns=names)
    weights = pd.DataFrame(model.components_.T, index=FEATURES, columns=names)
    loadings = weights * np.sqrt(model.explained_variance_)
    save(scores, "pca_scores")
    save(weights, "pca_weights")
    save(loadings, "pca_loadings")
    # Independently permute each column, preserving marginal distributions.
    rng = np.random.default_rng(SEED)
    null = np.empty((2000, p))
    for i in range(len(null)):
        shuffled = rng.permuted(z.to_numpy(), axis=0)
        null[i] = np.linalg.eigvalsh(shuffled.T @ shuffled / (n - 1))[::-1]
    spectrum = pd.DataFrame({"eigenvalue": model.explained_variance_,
                             "share": model.explained_variance_ratio_,
                             "cumulative": model.explained_variance_ratio_.cumsum(),
                             "null95": np.quantile(null, .95, axis=0)}, index=names)
    save(spectrum, "pca_variance")
    return scores, spectrum


def lda_diagnostics(train):
    # Marginal Shapiro-Wilk diagnostics with Holm adjustment over all 12 tests.
    samples = [train.loc[train.species == s, FEATURES] for s in SPECIES]
    rows = []
    for species, frame in zip(SPECIES, samples):
        for col in FEATURES:
            rows.append([species, col, *stats.shapiro(frame[col])])
    tests = pd.DataFrame(rows, columns=["species", "feature", "W", "p"]).sort_values("p")
    tests["holm_p"] = np.minimum(1, np.maximum.accumulate(
        tests.p.to_numpy() * np.arange(len(tests), 0, -1)))
    save(tests.set_index("species"), "normality")
    # Box's M, corrected chi-square approximation for equal covariance matrices.
    g, p = len(samples), len(FEATURES)
    v = np.array([len(s) - 1 for s in samples])
    cov = np.stack([s.cov().to_numpy() for s in samples])
    pooled = np.average(cov, axis=0, weights=v)
    m = v.sum()*np.linalg.slogdet(pooled)[1] - v @ np.linalg.slogdet(cov)[1]
    c = ((2*p*p + 3*p - 1)/(6*(p+1)*(g-1))) * ((1/v).sum() - 1/v.sum())
    df = (g-1)*p*(p+1)//2
    save(pd.Series({"M": m, "chi2": m*(1-c), "df": df,
                    "p": stats.chi2.sf(m*(1-c), df)}, name="value"), "box_m")


def classify(data):
    train, test = data[data.year < 2009], data[data.year == 2009]
    lda_diagnostics(train)
    x, y = train[FEATURES], train.species
    xt, yt = test[FEATURES], test.species
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    # The primary classifier uses all four variables. PCA variants are comparisons.
    folds = []
    for k in (1, 2, 4):
        steps = [StandardScaler()]
        if k < 4:
            steps.append(PCA(n_components=k, svd_solver="full"))
        model = make_pipeline(*steps, LDA())
        res = cross_validate(model, x, y, cv=cv, scoring=["accuracy", "f1_macro"],
                             error_score="raise")
        for fold, (acc, f1) in enumerate(zip(res["test_accuracy"], res["test_f1_macro"]), 1):
            folds.append([k, fold, acc, f1])
        if k == 4:
            primary = model.fit(x, y)
    save(pd.DataFrame(folds, columns=["dimensions", "fold", "accuracy", "macro_f1"])
         .set_index("dimensions"), "validation")
    pred = primary.predict(xt)
    matrix = pd.DataFrame(confusion_matrix(yt, pred, labels=SPECIES),
                          index=SPECIES, columns=SPECIES)
    save(matrix.rename_axis("actual"), "confusion")
    report = classification_report(yt, pred, labels=SPECIES, output_dict=True)
    save(pd.DataFrame({s: report[s] for s in SPECIES + ["macro avg", "weighted avg"]}).T,
         "classification")
    acc = accuracy_score(yt, pred)
    correct = np.count_nonzero(pred == yt)
    ci = stats.binomtest(correct, len(yt)).proportion_ci(method="wilson")
    # Keep predictions fixed. Under independence, test labels are exchangeable.
    rng = np.random.default_rng(SEED + 1)
    hits = sum(np.count_nonzero(pred == rng.permutation(yt)) >= correct for _ in range(9999))
    metrics = {"correct": correct, "n_test": len(yt), "accuracy": acc,
               "wilson_low": ci.low, "wilson_high": ci.high,
               "macro_f1": report["macro avg"]["f1-score"],
               "balanced_accuracy": report["macro avg"]["recall"],
               "majority_accuracy": (yt == y.mode().iat[0]).mean(),
               "permutation_p": (hits+1)/10000}
    save(pd.Series(metrics, name="value"), "holdout")
    lda = primary[-1]
    save(pd.DataFrame(lda.scalings_, index=FEATURES, columns=["LD1", "LD2"]), "lda_weights")
    scores = pd.DataFrame(primary.transform(data[FEATURES]), index=data.index,
                          columns=["LD1", "LD2"])
    save(scores.join(data[["species", "year"]]), "lda_scores")
    save(test[["species"]].assign(predicted=pred, correct=pred == yt), "predictions")
    return scores, matrix, test.index[pred != yt]


def main():
    from figures import draw
    OUT.mkdir(exist_ok=True)
    data = prepare()
    associations(data)
    pcs, spectrum = principal_components(data)
    lds, matrix, errors = classify(data)
    draw(data, pcs, spectrum, lds, matrix, errors, OUT)
    print("Predicted species across columns, actual species down rows:")
    print(matrix)


if __name__ == "__main__":
    main()

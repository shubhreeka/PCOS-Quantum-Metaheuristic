"""Step 11: 95% confidence intervals by a scan-level (cluster) bootstrap.

The images of one scan are augmented copies, so they are not independent samples, and an
image-level bootstrap would give intervals that are far too narrow. Here the unit of resampling is
the scan: each replicate draws 4 normal and 4 PCOS scans with replacement (stratified, so both
classes are always present), takes all out-of-fold predictions of the drawn scans, and recomputes
accuracy, balanced accuracy and ROC-AUC. Paired differences between models use the same draws.
With only 4 scans per class the intervals are wide; that is the honest message.

For the number of correctly classified scans, an exact Clopper-Pearson interval is given.

Inputs: results/oof_probs_nested.npz (step 10), data/processed/baseline_features.npz (step 9),
        results/selected_features_per_fold.json (step 3)
Output: results/confidence_intervals.json
"""
import json

import numpy as np
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ARTIFACTS, RESULTS, SEED

B = 5000
K = 20
N_RANDOM_Q = 20
NAMES = {"mobilenet_v2": "MobileNetV2", "resnet18": "ResNet18", "resnet50": "ResNet50", "vgg16": "VGG16",
         "densenet121": "DenseNet121", "efficientnet_b0": "EfficientNet-B0"}


def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))


def loso(X, y, groups):
    p = np.zeros(len(y))
    for s in np.unique(groups):
        tr, te = groups != s, groups == s
        p[te] = logreg().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def clopper_pearson(k, n, alpha=0.05):
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return round(float(lo), 3), round(float(hi), 3)


def metrics(y, p):
    return np.array([accuracy_score(y, p >= .5), balanced_accuracy_score(y, p >= .5), roc_auc_score(y, p)])


def main():
    y, groups = np.load(ARTIFACTS / "labels.npy"), np.load(ARTIFACTS / "groups.npy")
    scans = np.unique(groups)
    scan_label = {s: y[groups == s][0] for s in scans}
    idx = {s: np.where(groups == s)[0] for s in scans}
    normal = [s for s in scans if scan_label[s] == 0]
    pcos = [s for s in scans if scan_label[s] == 1]

    probs = {k: v for k, v in np.load(RESULTS / "oof_probs_nested.npz").items()}
    feats = np.load(ARTIFACTS / "baseline_features.npz")
    for key, name in NAMES.items():
        probs[f"{name} (frozen, LR)"] = loso(feats[key], y, groups)

    # GWO vs random 20-feature subsets of the 64x64 quantum features, exactly as in step 3
    Xq = np.load(ARTIFACTS / "features.npz")["quantum"]
    sel = json.loads((RESULTS / "selected_features_per_fold.json").read_text())["quantum_pool"]
    rng_q = np.random.default_rng(SEED + 1)
    p_gwo, p_rand = np.zeros(len(y)), np.zeros(len(y))
    for i, s in enumerate(scans):
        tr, te = groups != s, groups == s
        draws = []
        for _ in range(N_RANDOM_Q):
            m = rng_q.permutation(Xq.shape[1])[:K]
            draws.append(logreg().fit(Xq[tr][:, m], y[tr]).predict_proba(Xq[te][:, m])[:, 1])
        p_rand[te] = np.mean(draws, axis=0)
        m = np.zeros(Xq.shape[1], bool)
        m[sel["GWO"][i]] = True
        p_gwo[te] = logreg().fit(Xq[tr][:, m], y[tr]).predict_proba(Xq[te][:, m])[:, 1]
    probs["Quantum + GWO selection (20)"] = p_gwo
    probs["Quantum, 20 random features (ensemble)"] = p_rand

    # stratified scan-level bootstrap
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([idx[s] for s in np.r_[rng.choice(normal, 4), rng.choice(pcos, 4)]])
             for _ in range(B)]
    boot = {n: np.array([metrics(y[d], p[d]) for d in draws]) for n, p in probs.items()}

    out = {}
    for n, p in probs.items():
        point = metrics(y, p)
        lo, hi = np.percentile(boot[n], [2.5, 97.5], axis=0)
        k = sum(int(p[idx[s]].mean() >= .5) == scan_label[s] for s in scans)
        out[n] = {m: {"value": round(float(point[j]), 4), "ci95": [round(float(lo[j]), 4), round(float(hi[j]), 4)]}
                  for j, m in enumerate(["accuracy", "balanced_accuracy", "roc_auc"])}
        out[n]["scans_correct"] = f"{k}/{len(scans)}"
        out[n]["scans_correct_ci95"] = clopper_pearson(k, len(scans))

    pairs = [("Hybrid MLP, nested choice", "MobileNetV2 (frozen, LR)"),
             ("Hybrid MLP, nested choice", "ResNet50 (frozen, LR)"),
             ("Hybrid MLP, nested choice", "Quantum LR, nested choice"),
             ("Quantum LR, nested choice", "ResNet50 (frozen, LR)"),
             ("Quantum + GWO selection (20)", "Quantum, 20 random features (ensemble)")]
    out["_paired_differences_accuracy"] = {}
    for a, b in pairs:
        d = boot[a][:, 0] - boot[b][:, 0]
        lo, hi = np.percentile(d, [2.5, 97.5])
        out["_paired_differences_accuracy"][f"{a} minus {b}"] = {
            "difference": round(float(metrics(y, probs[a])[0] - metrics(y, probs[b])[0]), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "share_of_replicates_with_difference_le_0": round(float(np.mean(d <= 0)), 4)}
    out["_method"] = (f"stratified scan-level bootstrap, B={B}, 4 normal + 4 PCOS scans drawn with replacement; "
                      "percentile intervals; scans_correct with exact Clopper-Pearson interval")
    (RESULTS / "confidence_intervals.json").write_text(json.dumps(out, indent=2))

    print(f"{'model':42s} {'accuracy [95% CI]':26s} {'AUC [95% CI]':24s} scans [95% CI]")
    for n, r in out.items():
        if n.startswith("_"):
            continue
        a, u = r["accuracy"], r["roc_auc"]
        print(f"{n:42s} {a['value']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}]     "
              f"{u['value']:.3f} [{u['ci95'][0]:.3f}, {u['ci95'][1]:.3f}]   {r['scans_correct']} {r['scans_correct_ci95']}")
    print("\npaired accuracy differences:")
    for n, r in out["_paired_differences_accuracy"].items():
        print(f"  {n:80s} {r['difference']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]  "
              f"P(d<=0)={r['share_of_replicates_with_difference_le_0']}")


if __name__ == "__main__":
    main()

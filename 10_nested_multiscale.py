"""Step 10: multi-scale quantum features, chosen by NESTED leave-one-scan-out.

Step 7 showed that a 128x128 quantum input scores higher than the default 64x64, but that table was
computed on the outer test folds, so picking 128x128 from it would be selection on the test data.
Here the choice is made honestly. In every outer fold (one held-out scan) an inner leave-one-scan-out
over the 7 training scans scores each candidate quantum feature set and regularisation strength
with logistic regression; only the inner winner is fitted on the 7 scans and applied to the
held-out scan. The held-out scan is never used for any choice.

The chosen quantum set is then fed to the same fusion MLP as in step 3, together with the same 20
MobileNetV2 features that the best metaheuristic picked in that fold (results/selected_features_per_fold.json).
The step-3 hybrid (64x64 quantum features) is retrained here with the same seeds for a fair comparison.

Output: results/nested_multiscale.json
"""
import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ARTIFACTS, RESULTS
from src.dataset import clahe_rgb
from src.hybrid_model import fit_hybrid, predict_hybrid
from src.quantum_branch import quanv_image

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 60
C_GRID = [0.03, 0.1, 0.3]
DEFAULT = ("q64", 0.1)          # step-3 setting; wins ties


def quantum_sets():
    images = np.load(ARTIFACTS / "images.npy")
    gray = torch.tensor(np.stack([clahe_rgb(im) for im in images])).permute(0, 3, 1, 2).float().mean(1, True) / 255

    def q(size):
        a = F.interpolate(gray, size=(size, size), mode="bilinear", antialias=True, align_corners=False) * np.pi
        maps = torch.tensor(quanv_image(a[:, 0].numpy().astype(np.float64)), dtype=torch.float32)
        return F.adaptive_avg_pool2d(maps, 8).flatten(1).numpy()

    q64, q128 = q(64), q(128)
    return {"q64": q64, "q128": q128, "q64+q128": np.hstack([q64, q128])}


def logreg(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=4000))


def inner_score(X, y, g, C):
    """Leave-one-scan-out over the training scans only; pooled balanced accuracy."""
    p = np.zeros(len(y))
    for s in np.unique(g):
        tr, te = g != s, g == s
        p[te] = logreg(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return balanced_accuracy_score(y, p >= .5)


def summary(y, prob, groups):
    pred = (prob >= .5).astype(int)
    votes = [int(prob[groups == s].mean() >= .5) == y[groups == s][0] for s in np.unique(groups)]
    return {"image_accuracy": round(float(accuracy_score(y, pred)), 4),
            "image_balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
            "f1": round(float(f1_score(y, pred)), 4),
            "image_roc_auc": round(float(roc_auc_score(y, prob)), 4),
            "scans_correct": f"{int(np.sum(votes))}/{len(votes)}",
            "per_scan_accuracy": {int(s): round(float(np.mean(pred[groups == s] == y[groups == s])), 3)
                                  for s in np.unique(groups)}}


def main():
    y, groups = np.load(ARTIFACTS / "labels.npy"), np.load(ARTIFACTS / "groups.npy")
    Xc = np.load(ARTIFACTS / "features.npz")["classical"]
    sets = quantum_sets()
    loso = json.loads((RESULTS / "loso_results.json").read_text())
    picked = json.loads((RESULTS / "selected_features_per_fold.json").read_text())["classical_pool"]
    best_algo = loso["_best_selector_per_fold"]
    scans = np.unique(groups)

    names = ["Quantum LR, fixed 64x64 (step 3)", "Quantum LR, nested choice",
             "Hybrid MLP, fixed 64x64 (step 3)", "Hybrid MLP, nested choice"]
    probs = {n: np.zeros(len(y)) for n in names}
    seed_probs = {n: np.zeros((len(SEEDS), len(y))) for n in names[2:]}
    chosen = []
    for i, s in enumerate(scans):
        tr, te = groups != s, groups == s
        grid = {(k, C): inner_score(X[tr], y[tr], groups[tr], C) for k, X in sets.items() for C in C_GRID}
        top = max(grid.values())
        choice = DEFAULT if grid[DEFAULT] == top else max(grid, key=grid.get)
        chosen.append({"held_out_scan": int(s), "features": choice[0], "C": choice[1],
                       "inner_balanced_accuracy": round(top, 4)})
        print(f"scan {s}: inner LOSO picks {choice} (inner bal.acc {top:.3f})", flush=True)

        Xd, Xn = sets[DEFAULT[0]], sets[choice[0]]
        probs[names[0]][te] = logreg(DEFAULT[1]).fit(Xd[tr], y[tr]).predict_proba(Xd[te])[:, 1]
        probs[names[1]][te] = logreg(choice[1]).fit(Xn[tr], y[tr]).predict_proba(Xn[te])[:, 1]

        mask = np.zeros(Xc.shape[1], bool)
        mask[picked[best_algo[i]][i]] = True
        for name, Xq in [(names[2], Xd), (names[3], Xn)]:
            for j, sd in enumerate(SEEDS):
                model, stats = fit_hybrid(Xq, Xc[:, mask], y, tr, sd, epochs=EPOCHS)
                seed_probs[name][j, te] = predict_hybrid(model, stats, Xq[te], Xc[te][:, mask])
            probs[name][te] = seed_probs[name][:, te].mean(0)
        for n in names:
            print(f"   {n:34s} acc on held-out scan = {np.mean((probs[n][te] >= .5) == y[te]):.3f}", flush=True)

    results = {n: summary(y, probs[n], groups) for n in names}
    for n in names[2:]:
        results[n]["image_accuracy_per_seed"] = [round(float(np.mean((p >= .5) == y)), 4) for p in seed_probs[n]]
    results["_nested_choice_per_fold"] = chosen
    (RESULTS / "nested_multiscale.json").write_text(json.dumps(results, indent=2))
    # out-of-fold probabilities, used by step 11 for scan-level bootstrap confidence intervals
    np.savez(RESULTS / "oof_probs_nested.npz", **{n: probs[n] for n in names})
    print("\n=== nested LOSO summary ===")
    for n in names:
        r = results[n]
        extra = f" seeds={r['image_accuracy_per_seed']}" if "image_accuracy_per_seed" in r else ""
        print(f"{n:34s} acc={r['image_accuracy']:.3f} bal={r['image_balanced_accuracy']:.3f} "
              f"AUC={r['image_roc_auc']:.3f} scans={r['scans_correct']}{extra}")


if __name__ == "__main__":
    main()

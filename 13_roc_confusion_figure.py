"""Step 13: ROC curves and confusion matrix of the final (nested) model, for the paper.

(a) pooled leave-one-scan-out ROC curves: nested hybrid, nested quantum features, ResNet50, MobileNetV2
(b) confusion matrix of the nested hybrid model over all 1,921 images

Inputs: results/oof_probs_nested.npz (step 10), data/processed/baseline_features.npz (step 9)
Output: results/fig3_roc_confusion.png, results/fig3_roc_confusion.pdf
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ARTIFACTS, RESULTS

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "mathtext.fontset": "stix"})


def loso(X, y, groups):
    p = np.zeros(len(y))
    for s in np.unique(groups):
        tr, te = groups != s, groups == s
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return p


def main():
    y, groups = np.load(ARTIFACTS / "labels.npy"), np.load(ARTIFACTS / "groups.npy")
    oof = np.load(RESULTS / "oof_probs_nested.npz")
    feats = np.load(ARTIFACTS / "baseline_features.npz")
    curves = [("Hybrid (proposed, nested)", oof["Hybrid MLP, nested choice"], "#b03a3a", "-"),
              ("Quantum features (nested)", oof["Quantum LR, nested choice"], "#5b3c99", "-"),
              ("ResNet50", loso(feats["resnet50"], y, groups), "#444444", "--"),
              ("MobileNetV2", loso(feats["mobilenet_v2"], y, groups), "#1f6a85", ":")]

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
    for name, p, c, ls in curves:
        fpr, tpr, _ = roc_curve(y, p)
        a.plot(fpr, tpr, color=c, ls=ls, lw=1.6, label=f"{name}, AUC {roc_auc_score(y, p):.3f}")
    a.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8)
    a.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(-0.01, 1), ylim=(0, 1.01))
    a.legend(loc="lower right", fontsize=7.5, frameon=False)
    a.set_title("(a) ROC, leave-one-scan-out", fontsize=9.5)

    cm = confusion_matrix(y, oof["Hybrid MLP, nested choice"] >= 0.5, labels=[0, 1])
    b.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            b.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=11,
                   color="white" if cm[i, j] > cm.max() / 2 else "black")
    b.set_xticks([0, 1], ["Normal", "PCOS"])
    b.set_yticks([0, 1], ["Normal", "PCOS"])
    b.set(xlabel="Predicted", ylabel="True")
    b.set_title("(b) Hybrid model, 1,921 images", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(RESULTS / "fig3_roc_confusion.png", dpi=600)
    fig.savefig(RESULTS / "fig3_roc_confusion.pdf")
    print(cm)


if __name__ == "__main__":
    main()

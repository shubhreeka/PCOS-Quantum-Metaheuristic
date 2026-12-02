"""Step 9: comparison with established CNN backbones under the same leave-one-scan-out protocol.

Every backbone is used exactly like MobileNetV2 in step 3: frozen ImageNet weights, global average
pooling of the last feature map, the same CLAHE-enhanced 224x224 input, and the same standardised
L2 logistic regression (C = 0.1) fitted inside each LOSO fold. The leaky image-level 5-fold CV is
reported next to it to show the size of the leakage effect for each backbone.

    python 09_baseline_cnns.py                       # all backbones
    python 09_baseline_cnns.py resnet18 mobilenet_v2 # a subset

Features are cached in data/processed/baseline_features.npz, so a backbone is extracted only once.
Output: results/baseline_cnns.json
"""
import json
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ARTIFACTS, RESULTS, SEED
from src.dataset import clahe_rgb

C = 0.1
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CACHE = ARTIFACTS / "baseline_features.npz"


def _backbones():
    from torchvision import models as m
    return {
        "mobilenet_v2": lambda: m.mobilenet_v2(weights=m.MobileNet_V2_Weights.DEFAULT).features,
        "resnet18": lambda: torch.nn.Sequential(*list(m.resnet18(weights=m.ResNet18_Weights.DEFAULT).children())[:-2]),
        "resnet50": lambda: torch.nn.Sequential(*list(m.resnet50(weights=m.ResNet50_Weights.DEFAULT).children())[:-2]),
        "vgg16": lambda: m.vgg16(weights=m.VGG16_Weights.DEFAULT).features,
        "densenet121": lambda: torch.nn.Sequential(m.densenet121(weights=m.DenseNet121_Weights.DEFAULT).features,
                                                   torch.nn.ReLU(inplace=True)),
        "efficientnet_b0": lambda: m.efficientnet_b0(weights=m.EfficientNet_B0_Weights.DEFAULT).features,
    }


NAMES = {"mobilenet_v2": "MobileNetV2", "resnet18": "ResNet18", "resnet50": "ResNet50", "vgg16": "VGG16",
         "densenet121": "DenseNet121", "efficientnet_b0": "EfficientNet-B0"}


def extract(name, images):
    net = _backbones()[name]().eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), 32):
            x = torch.tensor(images[i:i + 32]).permute(0, 3, 1, 2).float() / 255
            out.append(net((x - MEAN) / STD).mean((2, 3)).numpy())
    return np.concatenate(out).astype(np.float32)


def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def scores(y, prob, groups):
    pred = (prob >= 0.5).astype(int)
    scans = np.unique(groups)
    votes = [int(np.mean(prob[groups == g]) >= 0.5) == y[groups == g][0] for g in scans]
    return {"image_accuracy": round(float(accuracy_score(y, pred)), 4),
            "image_balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
            "f1": round(float(f1_score(y, pred)), 4),
            "image_roc_auc": round(float(roc_auc_score(y, prob)), 4),
            "scans_correct": f"{int(np.sum(votes))}/{len(votes)}",
            "per_scan_accuracy": {int(g): round(float(np.mean(pred[groups == g] == y[groups == g])), 3)
                                  for g in scans}}


def main(selected):
    y, groups = np.load(ARTIFACTS / "labels.npy"), np.load(ARTIFACTS / "groups.npy")
    cache = dict(np.load(CACHE)) if CACHE.exists() else {}
    enhanced = None
    for name in selected:
        if name not in cache:
            if enhanced is None:
                enhanced = np.stack([clahe_rgb(im) for im in np.load(ARTIFACTS / "images.npy")])
            t = time.time()
            cache[name] = extract(name, enhanced)
            np.savez(CACHE, **cache)
            print(f"{name}: extracted {cache[name].shape} in {time.time() - t:.0f}s", flush=True)

    out_file = RESULTS / "baseline_cnns.json"
    results = json.loads(out_file.read_text()) if out_file.exists() else {}
    for name in selected:
        X = cache[name]
        prob = np.zeros(len(y))
        for s in np.unique(groups):
            tr, te = groups != s, groups == s
            prob[te] = logreg().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        leaky = cross_val_predict(logreg(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                  method="predict_proba")[:, 1]
        results[NAMES[name]] = {"features": int(X.shape[1]), "loso": scores(y, prob, groups),
                                "leaky_image_level_5fold_accuracy": round(float(accuracy_score(y, leaky >= .5)), 4)}
        r = results[NAMES[name]]
        print(f"{NAMES[name]:16s} d={X.shape[1]:5d}  LOSO acc={r['loso']['image_accuracy']:.3f} "
              f"bal={r['loso']['image_balanced_accuracy']:.3f} AUC={r['loso']['image_roc_auc']:.3f} "
              f"scans={r['loso']['scans_correct']}  | leaky 5-fold acc={r['leaky_image_level_5fold_accuracy']:.3f}",
              flush=True)
    out_file.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:] or list(NAMES))

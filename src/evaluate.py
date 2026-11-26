"""Metrics and graphs. Graphs go flat into results/figures/."""
import time, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import *
from .config import CAT, FIGURES, RESULTS, SHOW_PLOTS

def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    if path.exists():
        print(f"Graph already exists; keeping it: {path.name}")
    else:
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"Saved graph: {path.name}")
    if SHOW_PLOTS: plt.show()
    plt.close(fig)

def cls_row(m, gs, Xtr, ytr, Xte, yte, secs):
    t0 = time.time(); p = gs.predict(Xte); pt = time.time() - t0; pr = gs.predict_proba(Xte)[:, 1]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    ConfusionMatrixDisplay(confusion_matrix(yte, p), display_labels=["Loss", "Win"]).plot(ax=ax[0], colorbar=False, cmap="Blues")
    f, t, _ = roc_curve(yte, pr); ax[1].plot(f, t); ax[1].plot([0, 1], [0, 1], "k--", lw=1)
    ax[1].set(xlabel="False positive rate", ylabel="True positive rate"); fig.suptitle(m.NAME)
    _save(fig, f"cls_{m.SLUG}.png")
    return dict(Model=m.NAME, Accuracy=accuracy_score(yte, p), Precision=precision_score(yte, p),
        Recall=recall_score(yte, p), F1=f1_score(yte, p), ROC_AUC=roc_auc_score(yte, pr),
        Train_Acc=accuracy_score(ytr, gs.predict(Xtr)), CV_F1=gs.best_score_, Train_Time_s=secs,
        Pred_Time_s=pt, Best_Params=str(gs.best_params_).replace("clf__", ""))

def reg_row(m, gs, Xtr, ytr, Xte, yte, secs):
    t0 = time.time(); p = gs.predict(Xte); pt = time.time() - t0; mse = mean_squared_error(yte, p)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    ax[0].scatter(yte, p, s=8, alpha=.4); lim = [yte.min(), yte.max()]; ax[0].plot(lim, lim, "r--")
    ax[0].set(xlabel="Actual total", ylabel="Predicted total")
    ax[1].scatter(p, yte - p, s=8, alpha=.4); ax[1].axhline(0, color="r", ls="--"); ax[1].set(xlabel="Predicted", ylabel="Residual")
    fig.suptitle(m.NAME); _save(fig, f"reg_{m.SLUG}.png")
    return dict(Model=m.NAME, MAE=mean_absolute_error(yte, p), MSE=mse, RMSE=np.sqrt(mse), R2=r2_score(yte, p),
        Train_R2=r2_score(ytr, gs.predict(Xtr)), Train_Time_s=secs, Pred_Time_s=pt,
        Best_Params=str(gs.best_params_).replace("reg__", ""))

def cls_summary(R, fitted, Xte, yte):
    """Comparison graphs for the report: ROC overlay, confusion of best two, importance."""
    fig = plt.figure(figsize=(6, 5))
    for n, gs in fitted.items():
        pr = gs.predict_proba(Xte)[:, 1]; f, t, _ = roc_curve(yte, pr)
        plt.plot(f, t, label=f"{n} (AUC={roc_auc_score(yte, pr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC curves (2026 test set)"); plt.legend(fontsize=8, loc="lower right"); _save(fig, "roc.png")
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
    for a, n in zip(ax, R.sort_values("F1", ascending=False).Model.head(2)):
        ConfusionMatrixDisplay(confusion_matrix(yte, fitted[n].predict(Xte)), display_labels=["Loss", "Win"]).plot(ax=a, colorbar=False, cmap="Blues"); a.set_title(n)
    _save(fig, "confusion.png")
    rf = fitted["Random Forest"].best_estimator_; grp = {}
    for nm, v in zip(rf["prep"].get_feature_names_out(), rf["clf"].feature_importances_):
        k = nm.split("__")[1]; k = next((c for c in CAT if k.startswith(c)), k); grp[k] = grp.get(k, 0) + v
    G = pd.Series(grp).sort_values(); G.sort_values(ascending=False).to_csv(RESULTS / "importance.csv")
    fig = plt.figure(figsize=(6, 4)); G.plot.barh(); plt.xlabel("Importance (Random Forest)"); _save(fig, "importance.png")

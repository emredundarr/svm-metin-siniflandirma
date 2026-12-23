"""Süre/bellek ölçümü, metrikler ve grafikler."""
import pickle
import tracemalloc
from time import perf_counter

import matplotlib

matplotlib.use("Agg")  # ekran olmadan PNG üretir
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score


def measure(pipe, X_train, y_train, X_test):
    """Pipeline'ı eğitir, test setini tahmin eder; süre ve bellek bilgisini döndürür.

    Süre ve bellek ayrı eğitimlerde ölçülür, çünkü tracemalloc programı yavaşlatır.
    tracemalloc yalnızca Python/NumPy ayırmalarını görür; liblinear/libsvm'in C tarafında
    ayırdığı bellek bu sayıya dahil değildir. Bu yüzden model boyutu da ayrıca raporlanır.
    """
    t0 = perf_counter()
    pipe.fit(X_train, y_train)
    fit_s = perf_counter() - t0
    t0 = perf_counter()
    y_pred = pipe.predict(X_test)
    predict_s = perf_counter() - t0

    tracemalloc.start()
    clone(pipe).fit(X_train, y_train)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    svm = pipe.named_steps["svm"]
    info = {
        "egitim_s": fit_s,
        "test_s": predict_s,
        "test_ms_dokuman_basi": predict_s / len(X_test) * 1000,
        "tepe_bellek_mb": peak / 2**20,
        "model_boyutu_mb": len(pickle.dumps(pipe)) / 2**20,
        "svm_boyutu_mb": len(pickle.dumps(svm)) / 2**20,
        "ozellik_sayisi": int(svm.n_features_in_),
        "destek_vektoru": int(svm.n_support_.sum()) if hasattr(svm, "n_support_") else None,
    }
    return y_pred, info


def scores(y_true, y_pred) -> dict:
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "micro_f1": f1_score(y_true, y_pred, average="micro"),
    }


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """McNemar kesin testi: iki model aynı test dokümanlarında anlamlı ölçüde farklı mı?

    Yalnızca birinin doğru bildiği dokümanlar sayılır (b, c). H0: b ve c eşit olasılıklı.
    """
    y_true = np.asarray(y_true)
    a_ok, b_ok = np.asarray(pred_a) == y_true, np.asarray(pred_b) == y_true
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"yalniz_a_dogru": b, "yalniz_b_dogru": c, "p_degeri": p}


def per_class_report(y_true, y_pred, labels) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T


def plot_bar(data, title, ylabel, path, fmt="%g"):
    """Series için tek, DataFrame için gruplu bar grafiği."""
    fig, ax = plt.subplots(figsize=(8, 4))
    data.plot.bar(ax=ax, rot=0)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    for bars in ax.containers:
        ax.bar_label(bars, fmt=fmt, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_heatmap(df: pd.DataFrame, title, path):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(df.values, cmap="viridis")
    ax.set_xticks(range(df.shape[1]), df.columns)
    ax.set_yticks(range(df.shape[0]), df.index)
    ax.set_xlabel(df.columns.name)
    ax.set_ylabel(df.index.name)
    mid = (df.values.min() + df.values.max()) / 2
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                    color="w" if v < mid else "k")  # açık renkli hücrede siyah yazı okunur
    fig.colorbar(im, ax=ax, label="CV Macro-F1")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_k_curves(df: pd.DataFrame, path):
    """F1 - K grafiği: her (kernel, seçici) için bir çizgi."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    order = [str(k) for k in df["k"].unique()]
    for ax, metric in zip(axes, ["macro_f1", "micro_f1"]):
        for (kernel, sel), g in df.groupby(["kernel", "secici"]):
            g = g.set_index(g["k"].astype(str)).loc[order]
            ax.plot(order, g[metric], marker="o", label=f"{kernel} + {sel}")
        ax.set_xlabel("Seçilen özellik sayısı K")
        ax.set_title(f"5-Fold CV {metric}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("F1")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion(y_true, y_pred, labels, title, path):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=labels, ax=ax,
                                            xticks_rotation=45, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def top_features(linear_pipe, n=15) -> pd.DataFrame:
    """Linear SVM'in her sınıf için en pozitif w katsayılı n terimi (kökler)."""
    names = linear_pipe.named_steps["tfidf"].get_feature_names_out()
    select = linear_pipe.named_steps["select"]
    if select != "passthrough":
        names = names[select.get_support()]
    svm = linear_pipe.named_steps["svm"]
    rows = []
    for cls, w in zip(svm.classes_, svm.coef_):
        for rank, idx in enumerate(np.argsort(w)[::-1][:n], start=1):
            rows.append({"sinif": cls, "sira": rank, "terim": names[idx], "agirlik": w[idx]})
    return pd.DataFrame(rows)


def plot_top_features(df: pd.DataFrame, path):
    classes = df["sinif"].unique()
    cols = 4
    rows = int(np.ceil(len(classes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    for ax, cls in zip(axes.flat, classes):
        g = df[df["sinif"] == cls].iloc[::-1]
        ax.barh(g["terim"], g["agirlik"], color="#55A868")
        ax.set_title(cls)
        ax.tick_params(axis="y", labelsize=8)
    for ax in axes.flat[len(classes):]:
        ax.axis("off")
    fig.suptitle("Linear SVM: sınıf başına en pozitif w katsayılı 15 terim (kök)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

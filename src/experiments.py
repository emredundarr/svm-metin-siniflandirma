"""Proje 5.3 deneyleri. Her adım sonuçlarını results/ klasörüne CSV ve PNG olarak yazar.

Akış:
  D0 veri keşfi -> %70/%30 ayrım -> D1 Grid Search (yalnızca eğitim seti, 5-Fold)
  -> D2 MI/χ² ile K deneyi -> D3/D4 test seti, süre ve bellek -> D5 Top-15 kelime
  -> D6 class_weight (yapay dengesizlik yalnızca eğitim setinde) -> demo modeli
"""
import json
from time import perf_counter

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split

from src import config as cfg
from src.data import load_data
from src.evaluate import (mcnemar, measure, per_class_report, plot_bar, plot_confusion, plot_heatmap,
                          plot_k_curves, plot_top_features, scores, top_features)
from src.pipeline import build_pipeline
from src.preprocess import TurkishPreprocessor, clean

R = cfg.RESULTS_DIR


def _cv():
    return StratifiedKFold(n_splits=cfg.CV_FOLDS, shuffle=True, random_state=cfg.SEED)


def _parse_k(k):
    return "all" if k == "all" else int(k)


def explore(df) -> dict:
    """D0: kategori dağılımı, doküman uzunluğu ve ön işleme süresi."""
    dist = df["category"].value_counts().reindex(cfg.LABELS)
    dist.rename("dokuman_sayisi").to_csv(R / "d0_kategori_dagilimi.csv")
    plot_bar(dist, "TTC4900 kategori dağılımı", "Doküman sayısı", R / "d0_kategori_dagilimi.png")

    words = df["text"].str.split().str.len()
    words.groupby(df["category"]).describe().round(1).to_csv(R / "d0_dokuman_uzunlugu.csv")

    clean.cache_clear()  # soğuk önbellekle gerçek ön işleme süresi
    t0 = perf_counter()
    cleaned = TurkishPreprocessor().transform(df["text"])
    prep_s = perf_counter() - t0
    raw_vocab = len({w for doc in df["text"] for w in doc.split()})
    clean_vocab = len({w for doc in cleaned for w in doc.split()})
    print(f"D0: {len(df)} doküman, dağılım: {dist.to_dict()}")
    return {
        "dokuman_sayisi": len(df),
        "dagilim": dist.to_dict(),
        "ortalama_kelime": round(float(words.mean()), 1),
        "on_isleme_s_tum_derlem": round(prep_s, 2),
        "sozluk_ham_bosluk_ile": raw_vocab,
        "sozluk_on_isleme_sonrasi": clean_vocab,
    }


def grid_search(X, y) -> dict:
    """D1: PDF'teki C ve gamma değerleriyle 5-Fold Grid Search (tüm sözlük)."""
    grids = {
        "linear": {"svm__C": cfg.C_VALUES},
        "rbf": {"svm__C": cfg.C_VALUES, "svm__gamma": cfg.GAMMA_VALUES},
    }
    best = {}
    for kernel, grid in grids.items():
        gs = GridSearchCV(build_pipeline(kernel), grid, scoring=cfg.SCORING, cv=_cv(), n_jobs=-1)
        gs.fit(X, y)
        cols = [c for c in gs.cv_results_ if c.startswith("param_")] + [
            "mean_test_score", "std_test_score", "mean_fit_time", "mean_score_time", "rank_test_score"]
        res = pd.DataFrame(gs.cv_results_)[cols]
        res.columns = [c.replace("param_svm__", "") for c in res.columns]
        res.to_csv(R / f"d1_grid_{kernel}.csv", index=False)
        best[kernel] = {
            "params": {k.replace("svm__", ""): v for k, v in gs.best_params_.items()},
            "cv_macro_f1": gs.best_score_,
        }
        print(f"D1 {kernel}: en iyi {best[kernel]}")
        if kernel == "rbf":
            pivot = res.pivot(index="C", columns="gamma", values="mean_test_score")
            plot_heatmap(pivot, "RBF SVM Grid Search (5-Fold CV)", R / "d1_grid_rbf.png")
        else:
            plot_bar(res.set_index("C")["mean_test_score"], "Linear SVM Grid Search (5-Fold CV)",
                     "CV Macro-F1", R / "d1_grid_linear.png", fmt="%.3f")
    return best


def k_experiment(X, y, best) -> pd.DataFrame:
    """D2: MI ve χ² ile K özellik; en iyi C/gamma sabit, 5-Fold CV."""
    rows = []
    for kernel in ["linear", "rbf"]:
        params = best[kernel]["params"]
        for k in cfg.K_VALUES:
            # "all" seçim yapmaz; iki seçici için aynı sonuç, bir kez hesaplanır
            for sel in (cfg.SELECTORS[:1] if k == "all" else cfg.SELECTORS):
                pipe = build_pipeline(kernel, selector=sel, k=k, **params)
                r = cross_validate(pipe, X, y, cv=_cv(), scoring=["f1_macro", "f1_micro"], n_jobs=-1)
                row = {"kernel": kernel, "k": str(k),
                       "macro_f1": r["test_f1_macro"].mean(), "macro_f1_std": r["test_f1_macro"].std(),
                       "micro_f1": r["test_f1_micro"].mean(), "egitim_s": r["fit_time"].mean()}
                for s in (cfg.SELECTORS if k == "all" else [sel]):
                    rows.append({**row, "secici": s})
                print(f"D2 {kernel} {sel} K={k}: macro-F1={row['macro_f1']:.4f}")
    df = pd.DataFrame(rows)[["kernel", "secici", "k", "macro_f1", "macro_f1_std", "micro_f1", "egitim_s"]]
    df.to_csv(R / "d2_ozellik_secimi.csv", index=False)
    plot_k_curves(df, R / "d2_ozellik_secimi.png")
    return df


def final_configs(best, kdf) -> dict:
    """Her kernel için CV'de en iyi (seçici, K); test seti bu seçimde kullanılmaz."""
    configs = {}
    for kernel in ["linear", "rbf"]:
        row = kdf[kdf["kernel"] == kernel].sort_values("macro_f1", ascending=False).iloc[0]
        configs[kernel] = {**best[kernel]["params"],
                           "selector": None if row["k"] == "all" else row["secici"],
                           "k": _parse_k(row["k"]), "cv_macro_f1": float(row["macro_f1"])}
    return configs


def _pipe(kernel, conf, class_weight=None):
    params = {k: v for k, v in conf.items() if k != "cv_macro_f1"}
    return build_pipeline(kernel, class_weight=class_weight, **params)


def test_evaluation(X_tr, y_tr, X_te, y_te, configs):
    """D3 + D4: test seti metrikleri, karışıklık matrisi, süre ve bellek."""
    pipes, rows, preds = {}, [], {}
    for kernel, conf in configs.items():
        pipe = _pipe(kernel, conf)
        y_pred, info = measure(pipe, X_tr, y_tr, X_te)
        preds[kernel] = y_pred
        per_class_report(y_te, y_pred, cfg.LABELS).round(4).to_csv(R / f"d3_test_rapor_{kernel}.csv")
        plot_confusion(y_te, y_pred, cfg.LABELS, f"{kernel} SVM - test seti",
                       R / f"d3_karisiklik_{kernel}.png")
        rows.append({"kernel": kernel, **scores(y_te, y_pred), **info})
        pipes[kernel] = pipe
        print(f"D3/D4 {kernel}: {rows[-1]}")
    df = pd.DataFrame(rows)
    df.round(4).to_csv(R / "d4_test_ve_verimlilik.csv", index=False)
    plot_bar(df.set_index("kernel")[["egitim_s", "test_s"]], "Eğitim / test süresi", "saniye",
             R / "d4_sure.png", fmt="%.2f")
    test = mcnemar(y_te, preds["linear"], preds["rbf"])  # a = linear, b = rbf
    pd.DataFrame([test]).to_csv(R / "d3_mcnemar_linear_rbf.csv", index=False)
    print(f"D3 McNemar linear vs rbf: {test}")
    return pipes, df, test


def class_weight_experiment(train_df, X_te, y_te, configs) -> pd.DataFrame:
    """D6: YALNIZCA eğitim setinde yapay dengesizlik; test seti değiştirilmez."""
    parts = [g.sample(frac=cfg.IMBALANCE_KEEP[c], random_state=cfg.SEED)
             for c, g in train_df.groupby("category")]
    imb = pd.concat(parts)
    imb["category"].value_counts().reindex(cfg.LABELS).rename("dokuman_sayisi").to_csv(
        R / "d6_dengesiz_egitim_dagilimi.csv")
    rows = []
    for kernel, conf in configs.items():
        for cw in [None, "balanced"]:
            pipe = _pipe(kernel, conf, class_weight=cw).fit(imb["text"], imb["category"])
            y_pred = pipe.predict(X_te)
            rep = per_class_report(y_te, y_pred, cfg.LABELS)
            rows.append({"kernel": kernel, "class_weight": str(cw), **scores(y_te, y_pred),
                         **{f"recall_{c}": rep.loc[c, "recall"] for c in cfg.LABELS}})
            print(f"D6 {kernel} class_weight={cw}: macro-F1={rows[-1]['macro_f1']:.4f}")
    df = pd.DataFrame(rows)
    df.round(4).to_csv(R / "d6_class_weight.csv", index=False)
    plot_bar(df.pivot(index="kernel", columns="class_weight", values="macro_f1"),
             "Dengesiz eğitim seti: class_weight etkisi (test Macro-F1)", "Macro-F1",
             R / "d6_class_weight.png", fmt="%.3f")
    return df


def run_all():
    R.mkdir(parents=True, exist_ok=True)
    df = load_data()
    summary = {"seed": cfg.SEED, "d0": explore(df)}

    train_df, test_df = train_test_split(df, test_size=cfg.TEST_SIZE, stratify=df["category"],
                                         random_state=cfg.SEED)
    X_tr, y_tr = train_df["text"], train_df["category"]
    X_te, y_te = test_df["text"], test_df["category"]
    summary["egitim_test"] = {"egitim": len(train_df), "test": len(test_df)}

    best = grid_search(X_tr, y_tr)
    summary["d1_grid"] = best
    kdf = k_experiment(X_tr, y_tr, best)
    configs = final_configs(best, kdf)
    summary["final_config"] = configs

    pipes, test_df_res, summary["d3_mcnemar"] = test_evaluation(X_tr, y_tr, X_te, y_te, configs)
    summary["d3_d4_test"] = test_df_res.to_dict(orient="records")

    top = top_features(pipes["linear"])
    top.round(4).to_csv(R / "d5_top15.csv", index=False)
    plot_top_features(top, R / "d5_top15.png")

    summary["d6_class_weight"] = class_weight_experiment(train_df, X_te, y_te, configs).to_dict(
        orient="records")

    # Demo modeli: CV skoru en yüksek olan kernel (test skoru seçimde kullanılmaz).
    demo_kernel = max(configs, key=lambda k: configs[k]["cv_macro_f1"])
    joblib.dump(pipes[demo_kernel], cfg.MODEL_FILE)
    summary["demo_model"] = demo_kernel
    (R / "ozet.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                 encoding="utf-8")
    print(f"Bitti. Sonuçlar: {R}, demo modeli: {demo_kernel}")

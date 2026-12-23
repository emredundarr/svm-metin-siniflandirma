"""Proje 5.3 deney düzeneği: SVMExperiment sınıfı.

Akış (run):
  D0 veri keşfi -> %70/%30 ayrım -> D1 Grid Search (yalnızca eğitim seti, 5-Fold)
  -> D2 MI/χ² ile K deneyi -> D3/D4 test seti, süre ve bellek -> D5 Top-15 kelime
  -> D6 class_weight (yapay dengesizlik yalnızca eğitim setinde) -> demo modeli
Her adım sonuçlarını results/ klasörüne CSV ve PNG olarak yazar.
"""
import json
from pathlib import Path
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


class SVMExperiment:
    """Linear ve RBF SVM deneylerini yürütür.

    Adımlar arasında taşınan durum nesnede tutulur: veri bölmesi (train_df/test_df),
    Grid Search'ün en iyi parametreleri (best_params), K deneyinden sonra seçilen son
    yapılandırmalar (configs), test için eğitilmiş Pipeline'lar (pipes) ve özet (summary).
    Test seti yalnızca evaluate_on_test() ve class_weight_experiment() içinde kullanılır;
    hiçbir seçim test skoruna göre yapılmaz.
    """

    KERNELS = ("linear", "rbf")

    def __init__(self, results_dir=cfg.RESULTS_DIR):
        self.results_dir = Path(results_dir)
        self.df = self.train_df = self.test_df = None
        self.best_params: dict = {}
        self.configs: dict = {}
        self.pipes: dict = {}
        self.summary: dict = {"seed": cfg.SEED}

    # --- yardımcılar -------------------------------------------------------------------
    def _path(self, name: str) -> Path:
        return self.results_dir / name

    @staticmethod
    def _cv():
        return StratifiedKFold(n_splits=cfg.CV_FOLDS, shuffle=True, random_state=cfg.SEED)

    def _pipeline(self, kernel, class_weight=None):
        """Seçilmiş son yapılandırmayla (configs) yeni, eğitilmemiş bir Pipeline."""
        params = {k: v for k, v in self.configs[kernel].items() if k != "cv_macro_f1"}
        return build_pipeline(kernel, class_weight=class_weight, **params)

    @property
    def X_train(self):
        return self.train_df["text"]

    @property
    def y_train(self):
        return self.train_df["category"]

    @property
    def X_test(self):
        return self.test_df["text"]

    @property
    def y_test(self):
        return self.test_df["category"]

    # --- deney adımları ----------------------------------------------------------------
    def load_and_split(self):
        self.df = load_data()
        self.train_df, self.test_df = train_test_split(
            self.df, test_size=cfg.TEST_SIZE, stratify=self.df["category"], random_state=cfg.SEED)
        self.summary["egitim_test"] = {"egitim": len(self.train_df), "test": len(self.test_df)}

    def explore(self) -> dict:
        """D0: kategori dağılımı, doküman uzunluğu ve ön işleme süresi."""
        df = self.df
        dist = df["category"].value_counts().reindex(cfg.LABELS)
        dist.rename("dokuman_sayisi").to_csv(self._path("d0_kategori_dagilimi.csv"))
        plot_bar(dist, "TTC4900 kategori dağılımı", "Doküman sayısı",
                 self._path("d0_kategori_dagilimi.png"))

        words = df["text"].str.split().str.len()
        words.groupby(df["category"]).describe().round(1).to_csv(self._path("d0_dokuman_uzunlugu.csv"))

        clean.cache_clear()  # soğuk önbellekle gerçek ön işleme süresi
        t0 = perf_counter()
        cleaned = TurkishPreprocessor().transform(df["text"])
        prep_s = perf_counter() - t0
        print(f"D0: {len(df)} doküman, dağılım: {dist.to_dict()}")
        self.summary["d0"] = {
            "dokuman_sayisi": len(df),
            "dagilim": dist.to_dict(),
            "ortalama_kelime": round(float(words.mean()), 1),
            "on_isleme_s_tum_derlem": round(prep_s, 2),
            "sozluk_ham_bosluk_ile": len({w for doc in df["text"] for w in doc.split()}),
            "sozluk_on_isleme_sonrasi": len({w for doc in cleaned for w in doc.split()}),
        }
        return self.summary["d0"]

    def grid_search(self) -> dict:
        """D1: PDF'teki C ve gamma değerleriyle 5-Fold Grid Search (tüm sözlük)."""
        grids = {
            "linear": {"svm__C": cfg.C_VALUES},
            "rbf": {"svm__C": cfg.C_VALUES, "svm__gamma": cfg.GAMMA_VALUES},
        }
        for kernel, grid in grids.items():
            gs = GridSearchCV(build_pipeline(kernel), grid, scoring=cfg.SCORING, cv=self._cv(), n_jobs=-1)
            gs.fit(self.X_train, self.y_train)
            cols = [c for c in gs.cv_results_ if c.startswith("param_")] + [
                "mean_test_score", "std_test_score", "mean_fit_time", "mean_score_time", "rank_test_score"]
            res = pd.DataFrame(gs.cv_results_)[cols]
            res.columns = [c.replace("param_svm__", "") for c in res.columns]
            res.to_csv(self._path(f"d1_grid_{kernel}.csv"), index=False)
            self.best_params[kernel] = {
                "params": {k.replace("svm__", ""): v for k, v in gs.best_params_.items()},
                "cv_macro_f1": gs.best_score_,
            }
            print(f"D1 {kernel}: en iyi {self.best_params[kernel]}")
            if kernel == "rbf":
                pivot = res.pivot(index="C", columns="gamma", values="mean_test_score")
                plot_heatmap(pivot, "RBF SVM Grid Search (5-Fold CV)", self._path("d1_grid_rbf.png"))
            else:
                plot_bar(res.set_index("C")["mean_test_score"], "Linear SVM Grid Search (5-Fold CV)",
                         "CV Macro-F1", self._path("d1_grid_linear.png"), fmt="%.3f")
        self.summary["d1_grid"] = self.best_params
        return self.best_params

    def feature_selection(self) -> pd.DataFrame:
        """D2: MI ve χ² ile K özellik; en iyi C/gamma sabit, 5-Fold CV.

        Sonunda her kernel için CV'de en iyi (seçici, K) seçilir ve configs'e yazılır.
        """
        rows = []
        for kernel in self.KERNELS:
            params = self.best_params[kernel]["params"]
            for k in cfg.K_VALUES:
                # "all" seçim yapmaz; iki seçici için aynı sonuç, bir kez hesaplanır
                for sel in (cfg.SELECTORS[:1] if k == "all" else cfg.SELECTORS):
                    pipe = build_pipeline(kernel, selector=sel, k=k, **params)
                    r = cross_validate(pipe, self.X_train, self.y_train, cv=self._cv(),
                                       scoring=["f1_macro", "f1_micro"], n_jobs=-1)
                    row = {"kernel": kernel, "k": str(k),
                           "macro_f1": r["test_f1_macro"].mean(), "macro_f1_std": r["test_f1_macro"].std(),
                           "micro_f1": r["test_f1_micro"].mean(), "egitim_s": r["fit_time"].mean()}
                    for s in (cfg.SELECTORS if k == "all" else [sel]):
                        rows.append({**row, "secici": s})
                    print(f"D2 {kernel} {sel} K={k}: macro-F1={row['macro_f1']:.4f}")
        kdf = pd.DataFrame(rows)[["kernel", "secici", "k", "macro_f1", "macro_f1_std", "micro_f1", "egitim_s"]]
        kdf.to_csv(self._path("d2_ozellik_secimi.csv"), index=False)
        plot_k_curves(kdf, self._path("d2_ozellik_secimi.png"))

        for kernel in self.KERNELS:
            row = kdf[kdf["kernel"] == kernel].sort_values("macro_f1", ascending=False).iloc[0]
            self.configs[kernel] = {**self.best_params[kernel]["params"],
                                    "selector": None if row["k"] == "all" else row["secici"],
                                    "k": "all" if row["k"] == "all" else int(row["k"]),
                                    "cv_macro_f1": float(row["macro_f1"])}
        self.summary["final_config"] = self.configs
        return kdf

    def evaluate_on_test(self) -> pd.DataFrame:
        """D3 + D4: test seti metrikleri, karışıklık matrisi, McNemar, süre ve bellek."""
        rows, preds = [], {}
        for kernel in self.KERNELS:
            pipe = self._pipeline(kernel)
            y_pred, info = measure(pipe, self.X_train, self.y_train, self.X_test)
            preds[kernel], self.pipes[kernel] = y_pred, pipe
            per_class_report(self.y_test, y_pred, cfg.LABELS).round(4).to_csv(
                self._path(f"d3_test_rapor_{kernel}.csv"))
            plot_confusion(self.y_test, y_pred, cfg.LABELS, f"{kernel} SVM - test seti",
                           self._path(f"d3_karisiklik_{kernel}.png"))
            rows.append({"kernel": kernel, **scores(self.y_test, y_pred), **info})
            print(f"D3/D4 {kernel}: {rows[-1]}")
        df = pd.DataFrame(rows)
        df.round(4).to_csv(self._path("d4_test_ve_verimlilik.csv"), index=False)
        plot_bar(df.set_index("kernel")[["egitim_s", "test_s"]], "Eğitim / test süresi", "saniye",
                 self._path("d4_sure.png"), fmt="%.2f")

        test = mcnemar(self.y_test, preds["linear"], preds["rbf"])  # a = linear, b = rbf
        pd.DataFrame([test]).to_csv(self._path("d3_mcnemar_linear_rbf.csv"), index=False)
        print(f"D3 McNemar linear vs rbf: {test}")
        self.summary["d3_mcnemar"] = test
        self.summary["d3_d4_test"] = df.to_dict(orient="records")
        return df

    def top_features(self, n=15) -> pd.DataFrame:
        """D5: Linear SVM'in w katsayılarından sınıf başına en pozitif n terim."""
        top = top_features(self.pipes["linear"], n=n)
        top.round(4).to_csv(self._path("d5_top15.csv"), index=False)
        plot_top_features(top, self._path("d5_top15.png"))
        return top

    def class_weight_experiment(self) -> pd.DataFrame:
        """D6: YALNIZCA eğitim setinde yapay dengesizlik; test seti değiştirilmez."""
        parts = [g.sample(frac=cfg.IMBALANCE_KEEP[c], random_state=cfg.SEED)
                 for c, g in self.train_df.groupby("category")]
        imb = pd.concat(parts)
        imb["category"].value_counts().reindex(cfg.LABELS).rename("dokuman_sayisi").to_csv(
            self._path("d6_dengesiz_egitim_dagilimi.csv"))
        rows, tests = [], []
        for kernel in self.KERNELS:
            preds = {}
            for cw in [None, "balanced"]:
                pipe = self._pipeline(kernel, class_weight=cw).fit(imb["text"], imb["category"])
                y_pred = preds[cw] = pipe.predict(self.X_test)
                rep = per_class_report(self.y_test, y_pred, cfg.LABELS)
                rows.append({"kernel": kernel, "class_weight": str(cw), **scores(self.y_test, y_pred),
                             **{f"recall_{c}": rep.loc[c, "recall"] for c in cfg.LABELS}})
                print(f"D6 {kernel} class_weight={cw}: macro-F1={rows[-1]['macro_f1']:.4f}")
            test = mcnemar(self.y_test, preds["balanced"], preds[None])  # a = balanced, b = None
            tests.append({"kernel": kernel, **test})
            print(f"D6 McNemar {kernel} balanced vs None: {test}")
        df = pd.DataFrame(rows)
        df.round(4).to_csv(self._path("d6_class_weight.csv"), index=False)
        plot_bar(df.pivot(index="kernel", columns="class_weight", values="macro_f1"),
                 "Dengesiz eğitim seti: class_weight etkisi (test Macro-F1)", "Macro-F1",
                 self._path("d6_class_weight.png"), fmt="%.3f")
        pd.DataFrame(tests).to_csv(self._path("d6_mcnemar_class_weight.csv"), index=False)
        self.summary["d6_class_weight"] = df.to_dict(orient="records")
        self.summary["d6_mcnemar"] = tests
        return df

    def save_demo_model(self) -> str:
        """CV skoru en yüksek kernel'in modelini kaydeder (test skoru seçimde kullanılmaz)."""
        kernel = max(self.configs, key=lambda k: self.configs[k]["cv_macro_f1"])
        joblib.dump(self.pipes[kernel], self._path(cfg.MODEL_FILE.name))
        self.summary["demo_model"] = kernel
        return kernel

    def save_summary(self):
        self._path("ozet.json").write_text(
            json.dumps(self.summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def run(self) -> dict:
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.load_and_split()
        self.explore()
        self.grid_search()
        self.feature_selection()
        self.evaluate_on_test()
        self.top_features()
        self.class_weight_experiment()
        kernel = self.save_demo_model()
        self.save_summary()
        print(f"Bitti. Sonuçlar: {self.results_dir}, demo modeli: {kernel}")
        return self.summary

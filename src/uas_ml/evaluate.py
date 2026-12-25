"""CV yang adil (fold identik untuk semua model), pemilihan model, evaluasi test satu kali."""
from __future__ import annotations
import json, logging, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedGroupKFold

from .data import _groups
from .pipeline import BASELINE

log = logging.getLogger(__name__)

METRIC_FUNCS = {
    "f1_macro": lambda y, p: f1_score(y, p, average="macro", zero_division=0),
    "balanced_accuracy": balanced_accuracy_score,
    "accuracy": accuracy_score,
}


def metric_names(cfg) -> list[str]:
    m = cfg.raw["metrics"]
    names = [m["primary"], *[s for s in m["secondary"] if s != m["primary"]]]
    unknown = [n for n in names if n not in METRIC_FUNCS]
    if unknown:
        raise ValueError(f"Metrik tidak didukung: {unknown}. Pilihan: {list(METRIC_FUNCS)}")
    return names


def cross_validate_models(models: dict, train: pd.DataFrame, cfg):
    """Semua model memakai SPLIT FOLD YANG SAMA (disimpan eksplisit), data train saja."""
    d = cfg.data
    X, y, groups = train[cfg.feature_columns], train[d["target"]].to_numpy(), _groups(train, cfg)
    cv = StratifiedGroupKFold(n_splits=cfg.raw["cv"]["n_splits"], shuffle=True,
                              random_state=cfg.seed)
    splits = list(cv.split(X, y, groups))
    fold_assign = np.full(len(train), -1)
    for k, (_, va) in enumerate(splits):
        fold_assign[va] = k
    pd.DataFrame({d["id_column"]: train[d["id_column"]], "fold": fold_assign}).to_csv(
        cfg.tables_dir / "cv_folds.csv", index=False)

    names, rows = metric_names(cfg), []
    for mname, model in models.items():
        for k, (tr, va) in enumerate(splits):
            est = clone(model)
            t0 = time.perf_counter(); est.fit(X.iloc[tr], y[tr]); fit_t = time.perf_counter() - t0
            t0 = time.perf_counter(); pred = est.predict(X.iloc[va]); pred_t = time.perf_counter() - t0
            row = {"model": mname, "fold": k, "n_val": len(va),
                   "fit_time_s": fit_t, "predict_time_s": pred_t}
            row.update({m: METRIC_FUNCS[m](y[va], pred) for m in names})
            rows.append(row)
    folds = pd.DataFrame(rows)
    agg = {m: ["mean", "std"] for m in names}
    agg.update({"fit_time_s": "mean", "predict_time_s": "mean"})
    summ = folds.groupby("model").agg(agg)
    summ.columns = ["_".join(c) if c[1] else c[0] for c in summ.columns]
    summ = summ.sort_values(f"{names[0]}_mean", ascending=False).reset_index()
    return folds, summ


def select_model(summary: pd.DataFrame, cfg) -> dict:
    """Pilih kandidat (non-baseline) dengan rata-rata CV metrik utama tertinggi."""
    p = cfg.raw["metrics"]["primary"]
    s = summary.set_index("model")
    cand = s.drop(index=BASELINE).sort_values(f"{p}_mean", ascending=False)
    best, runner = cand.index[0], (cand.index[1] if len(cand) > 1 else None)
    gap = float(cand.iloc[0][f"{p}_mean"] - cand.iloc[1][f"{p}_mean"]) if runner else None
    best_std = float(cand.iloc[0][f"{p}_std"])
    out = {
        "selected": best, "criterion": f"{p} (rata-rata CV, data train)",
        "mean": float(cand.iloc[0][f"{p}_mean"]), "std": best_std,
        "runner_up": runner, "gap_to_runner_up": gap,
        "gap_within_one_std": bool(gap is not None and gap < best_std),
        "baseline_mean": float(s.loc[BASELINE, f"{p}_mean"]),
        "beats_baseline": bool(cand.iloc[0][f"{p}_mean"] > s.loc[BASELINE, f"{p}_mean"]),
        "note": ("Selisih dengan peringkat 2 lebih kecil dari 1 std antar-fold: pertimbangkan "
                 "model yang lebih sederhana/cepat dan jelaskan alasannya."
                 if gap is not None and gap < best_std else ""),
    }
    return out


def plot_cv(folds: pd.DataFrame, cfg, path):
    p = cfg.raw["metrics"]["primary"]
    order = folds.groupby("model")[p].mean().sort_values(ascending=False).index.tolist()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([folds.loc[folds.model == m, p] for m in order], showmeans=True)
    ax.set_xticks(range(1, len(order) + 1), order)
    ax.set_ylabel(f"{p} (validasi per-fold)")
    ax.set_title(f"Perbandingan model pada {cfg.raw['cv']['n_splits']}-fold CV grup (data train)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _group_bootstrap_ci(y, pred, groups, metric, n, ci, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"y": y, "p": pred, "g": groups})
    idx_by_g = df.groupby("g").indices
    keys = np.array(list(idx_by_g.keys()))
    vals = []
    for _ in range(n):
        pick = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([idx_by_g[k] for k in pick])
        vals.append(metric(df.y.to_numpy()[idx], df.p.to_numpy()[idx]))
    lo, hi = np.percentile(vals, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(lo), float(hi)


def _fingerprint(cfg, selected: str, train: pd.DataFrame) -> str:
    """Sidik jari prosedur: config + isi data + model terpilih + baris train."""
    from .env import file_sha256
    payload = json.dumps({"cfg": cfg.raw, "data": file_sha256(cfg.raw_path),
                          "selected": selected,
                          "train_ids": pd.util.hash_pandas_object(
                              train[cfg.data["id_column"]], index=False).sum().item()},
                         sort_keys=True, default=str)
    import hashlib
    return hashlib.sha256(payload.encode()).hexdigest()


def final_test_evaluation(models, selected: str, train, test, cfg, allow_retest=False):
    """Fit ulang pada SELURUH train, evaluasi test untuk baseline & model terpilih.
    Penjaga: test hanya boleh dievaluasi ulang jika prosedurnya IDENTIK (sidik jari sama,
    mis. 'Restart & Run All'). Perubahan apa pun setelah test dilihat -> ditolak, karena itu
    berarti menyetel ke test. Gunakan --allow-retest hanya bila sengaja memulai ulang & CATAT."""
    lock = cfg.logs_dir / "TEST_SUDAH_DIEVALUASI.lock"
    fp = _fingerprint(cfg, selected, train)
    if lock.exists() and not allow_retest:
        prev = json.loads(lock.read_text(encoding="utf-8"))
        if prev.get("fingerprint") != fp:
            raise RuntimeError(
                "Test set sudah pernah dievaluasi dengan prosedur yang BERBEDA "
                "(config/data/model terpilih berubah). Mengubah apa pun setelah melihat test "
                "= menyetel ke test. Jika memang memulai ulang secara sadar, hapus "
                "outputs/logs/TEST_SUDAH_DIEVALUASI.lock atau pakai --allow-retest dan CATAT alasannya."
            )
        log.info("Test dievaluasi ulang dengan prosedur identik (hasil harus sama).")
    d = cfg.data
    Xtr, ytr = train[cfg.feature_columns], train[d["target"]].to_numpy()
    Xte, yte, gte = test[cfg.feature_columns], test[d["target"]].to_numpy(), _groups(test, cfg)
    names, rows, preds = metric_names(cfg), [], {}
    for mname in (BASELINE, selected):
        est = clone(models[mname]).fit(Xtr, ytr)
        pred = est.predict(Xte)
        preds[mname] = (est, pred)
        row = {"model": mname, "n_test": len(yte)}
        row.update({m: METRIC_FUNCS[m](yte, pred) for m in names})
        lo, hi = _group_bootstrap_ci(yte, pred, gte, METRIC_FUNCS[names[0]],
                                     cfg.raw["bootstrap"]["n_resamples"],
                                     cfg.raw["bootstrap"]["ci"], cfg.seed)
        row[f"{names[0]}_ci_low"], row[f"{names[0]}_ci_high"] = lo, hi
        rows.append(row)
    res = pd.DataFrame(rows)
    est, pred = preds[selected]
    pred_df = pd.DataFrame({d["id_column"]: test[d["id_column"]], "y_true": yte, "y_pred": pred})
    if d.get("group_column"):
        pred_df[d["group_column"]] = test[d["group_column"]].to_numpy()
    if hasattr(est, "predict_proba"):
        pred_df["proba_pred"] = est.predict_proba(Xte).max(axis=1)
    lock.write_text(json.dumps({"fingerprint": fp, "selected": selected}), encoding="utf-8")
    return res, pred_df, est


def plot_confusion(y_true, y_pred, path, title):
    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > .5 else "black")
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual (dinormalisasi per baris)")
    ax.set_title(title); fig.colorbar(im, ax=ax, fraction=.046)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

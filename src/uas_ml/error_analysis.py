"""Analisis galat: per-kelas, per-segmen, per-grup, dan kesalahan paling 'yakin'.
Kode menyiapkan BUKTI; kolom penyebab/kategori/usulan harus diisi manusia."""
from __future__ import annotations
import pandas as pd
from sklearn.metrics import classification_report, f1_score

PLACEHOLDER = "⟦ISI⟧"


def per_class_report(y_true, y_pred) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T.reset_index().rename(columns={"index": "kelas"})


def segment_table(test: pd.DataFrame, pred_df: pd.DataFrame, cfg) -> pd.DataFrame:
    d, ea = cfg.data, cfg.raw["error_analysis"]
    t = pred_df.copy()
    rows = []
    cols = list(d.get("segment_columns") or [])
    for col in cols:
        t[col] = test[col].to_numpy()
        for val, g in t.groupby(col, dropna=False):
            if len(g) < ea["min_support"]:
                continue
            rows.append({"jenis": f"segmen:{col}", "nilai": str(val), "n": len(g),
                         "error_rate": float((g.y_true != g.y_pred).mean()),
                         "f1_macro": float(f1_score(g.y_true, g.y_pred, average="macro",
                                                    zero_division=0))})
    gcol = d.get("group_column")
    if gcol:
        for val, g in t.groupby(gcol):
            if len(g) < ea["min_support"]:
                continue
            rows.append({"jenis": f"grup:{gcol}", "nilai": str(val), "n": len(g),
                         "error_rate": float((g.y_true != g.y_pred).mean()),
                         "f1_macro": float(f1_score(g.y_true, g.y_pred, average="macro",
                                                    zero_division=0))})
    return (pd.DataFrame(rows).sort_values("error_rate", ascending=False).reset_index(drop=True)
            if rows else pd.DataFrame(columns=["jenis", "nilai", "n", "error_rate", "f1_macro"]))


def confident_errors(pred_df: pd.DataFrame, cfg) -> pd.DataFrame:
    k = cfg.raw["error_analysis"]["top_k"]
    err = pred_df[pred_df.y_true != pred_df.y_pred]
    if "proba_pred" in err:
        err = err.sort_values("proba_pred", ascending=False)
    return err.head(k).reset_index(drop=True)


def draft_error_table(per_class: pd.DataFrame, seg: pd.DataFrame, conf: pd.DataFrame, cfg) -> pd.DataFrame:
    """Tabel pra-isi (>=3 baris): kolom bukti terisi otomatis dari angka nyata."""
    rows = []
    cls = per_class[~per_class.kelas.isin(["accuracy", "macro avg", "weighted avg"])]
    for _, r in cls.sort_values("recall").head(2).iterrows():
        rows.append({"contoh_atau_segmen": f"kelas '{r.kelas}' (recall terendah)",
                     "bukti": f"recall={r.recall:.3f}, precision={r.precision:.3f}, support={int(r.support)} (test)"})
    for _, r in seg.head(2).iterrows():
        rows.append({"contoh_atau_segmen": f"{r.jenis} = {r.nilai}",
                     "bukti": f"error_rate={r.error_rate:.3f}, f1_macro={r.f1_macro:.3f}, n={int(r.n)} (test)"})
    if len(conf):
        r = conf.iloc[0]
        rows.append({"contoh_atau_segmen": f"kesalahan paling yakin, id={r.iloc[0]}",
                     "bukti": f"aktual={r.y_true}, prediksi={r.y_pred}"
                              + (f", prob={r.proba_pred:.3f}" if "proba_pred" in conf else "")})
    out = pd.DataFrame(rows)
    for c in ("kemungkinan_penyebab", "kategori_masalah", "usulan_uji"):
        out[c] = PLACEHOLDER  # kategori: data | representasi | model | threshold | evaluasi
    return out

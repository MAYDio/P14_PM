"""Muat data, audit, dan split train/test per grup. Tidak ada transformasi fitur di sini."""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .pipeline import build_preprocessor

log = logging.getLogger(__name__)


def load_raw(cfg) -> pd.DataFrame:
    p = cfg.raw_path
    if not p.exists():
        raise FileNotFoundError(
            f"{p} tidak ditemukan. Ikuti data/README.md untuk memperoleh/menyusun data."
        )
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    d = cfg.data
    needed = [d["id_column"], d["target"], *cfg.feature_columns]
    if d.get("group_column"):
        needed.append(d["group_column"])
    needed += list(d.get("segment_columns") or [])
    missing = [c for c in dict.fromkeys(needed) if c not in df.columns]
    if missing:
        raise KeyError(f"Kolom berikut diminta config.yaml tetapi tidak ada di data: {missing}")
    return df


def _groups(df, cfg) -> np.ndarray:
    g = cfg.data.get("group_column")
    return df[g].to_numpy() if g else np.arange(len(df))


def audit(df: pd.DataFrame, cfg, leakage_sample: int = 20000) -> dict[str, pd.DataFrame]:
    """Audit dasar: ukuran, duplikasi, missing, distribusi target, ukuran grup,
    dan skrining kebocoran per-fitur (pohon dangkal 1 fitur dengan CV per-grup)."""
    d = cfg.data
    y = df[d["target"]]
    groups = pd.Series(_groups(df, cfg))
    overview = pd.DataFrame({
        "ukuran": ["n_baris", "n_kolom", "n_duplikat_baris_penuh", "n_duplikat_id",
                   "n_grup", "n_kelas_target", "target_missing"],
        "nilai": [len(df), df.shape[1], int(df.duplicated().sum()),
                  int(df[d["id_column"]].duplicated().sum()), int(groups.nunique()),
                  int(y.nunique()), int(y.isna().sum())],
    })
    missing = (df[cfg.feature_columns + [d["target"]]].isna().agg(["sum", "mean"]).T
               .rename(columns={"sum": "n_missing", "mean": "proporsi"}).reset_index()
               .rename(columns={"index": "kolom"}))
    dtypes = df[cfg.feature_columns + [d["target"]]].dtypes.astype(str).rename("dtype").reset_index()
    dtypes = dtypes.rename(columns={"index": "kolom"})
    target_dist = (y.value_counts(dropna=False).rename_axis("kelas").reset_index(name="n"))
    target_dist["proporsi"] = target_dist["n"] / target_dist["n"].sum()
    grp = groups.value_counts().describe().rename("baris_per_grup").reset_index()
    grp = grp.rename(columns={"index": "statistik"})

    # skrining kebocoran: fitur tunggal yang "terlalu sempurna" patut dicurigai
    sub = df.dropna(subset=[d["target"]])
    if len(sub) > leakage_sample:
        sub = sub.sample(leakage_sample, random_state=cfg.seed)
    rows = []
    yy, gg = sub[d["target"]].to_numpy(), _groups(sub, cfg)
    n_splits = min(3, max(2, pd.Series(gg).nunique()))
    for col in cfg.feature_columns:
        sub_cfg_num = [col] if col in d["numeric_features"] else []
        sub_cfg_cat = [col] if col in d["categorical_features"] else []
        pre = build_preprocessor(sub_cfg_num, sub_cfg_cat, d.get("cat_min_frequency", 5))
        pipe = Pipeline([("pre", pre),
                         ("clf", DecisionTreeClassifier(max_depth=3, random_state=cfg.seed))])
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=cfg.seed)
        try:
            s = cross_val_score(pipe, sub[[col]], yy, groups=gg, cv=cv,
                                scoring="balanced_accuracy")
            rows.append({"fitur": col, "balanced_acc_pohon_1_fitur": float(s.mean())})
        except ValueError as e:  # mis. kelas terlalu sedikit
            rows.append({"fitur": col, "balanced_acc_pohon_1_fitur": np.nan})
            log.warning("Skrining kebocoran gagal untuk %s: %s", col, e)
    leak = pd.DataFrame(rows)
    leak["curiga_bocor(>0.95)"] = leak["balanced_acc_pohon_1_fitur"] > 0.95
    return {"audit_overview": overview, "audit_missing": missing, "audit_dtypes": dtypes,
            "audit_target": target_dist, "audit_ukuran_grup": grp, "audit_kebocoran": leak}


def make_split(df: pd.DataFrame, cfg):
    """Pisah train/test per grup (siaran) dengan stratifikasi target.
    Satu fold dari StratifiedGroupKFold dijadikan test -> tidak ada grup di kedua sisi."""
    d = cfg.data
    k = max(2, round(1 / cfg.raw["split"]["test_size"]))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=cfg.seed)
    y, groups = df[d["target"]].to_numpy(), _groups(df, cfg)
    train_idx, test_idx = next(sgkf.split(df, y, groups))
    assert set(groups[train_idx]).isdisjoint(set(groups[test_idx])), "Grup bocor antar split!"
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def split_summary(train: pd.DataFrame, test: pd.DataFrame, cfg) -> pd.DataFrame:
    t = cfg.data["target"]
    g = cfg.data.get("group_column")
    rows = []
    for name, part in (("train", train), ("test", test)):
        r = {"partisi": name, "n_baris": len(part),
             "n_grup": part[g].nunique() if g else len(part)}
        for k, v in part[t].value_counts(normalize=True).items():
            r[f"prop_{k}"] = v
        rows.append(r)
    return pd.DataFrame(rows)

"""Titik masuk tunggal. Tahap berjalan berurutan dan saling berkomunikasi LEWAT BERKAS:

  audit  -> outputs/tables/audit_*.csv
  split  -> data/processed/{train,test}.csv
  cv     -> outputs/tables/cv_*.csv, outputs/logs/selected_model.json   (hanya membaca train.csv)
  final  -> outputs/tables/test_*.csv, error analysis, figures          (test dipakai SATU kali)
  all    -> keempatnya berurutan

Tidak ada state tersembunyi: tiap tahap boleh dijalankan sendiri selama tahap sebelumnya sudah ada.
"""
from __future__ import annotations
import argparse, json, logging
import pandas as pd

from . import data as D, error_analysis as EA, evaluate as EV, env
from .config import load_config
from .pipeline import build_models

log = logging.getLogger("uas_ml")


def _need(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} belum ada. Jalankan tahap sebelumnya (lihat README: urutan tahap).")
    return path


def stage_audit(cfg):
    df = D.load_raw(cfg)
    for name, tbl in D.audit(df, cfg).items():
        tbl.to_csv(cfg.tables_dir / f"{name}.csv", index=False)
        log.info("audit -> %s (%d baris)", name, len(tbl))


def stage_split(cfg):
    df = D.load_raw(cfg)
    train, test = D.make_split(df, cfg)
    train.to_csv(cfg.processed_dir / "train.csv", index=False)
    test.to_csv(cfg.processed_dir / "test.csv", index=False)
    D.split_summary(train, test, cfg).to_csv(cfg.tables_dir / "split_summary.csv", index=False)
    log.info("split -> train=%d test=%d", len(train), len(test))


def stage_cv(cfg):
    train = pd.read_csv(_need(cfg.processed_dir / "train.csv"))
    folds, summ = EV.cross_validate_models(build_models(cfg), train, cfg)
    folds.to_csv(cfg.tables_dir / "cv_fold_scores.csv", index=False)
    summ.to_csv(cfg.tables_dir / "cv_summary.csv", index=False)
    EV.plot_cv(folds, cfg, cfg.figures_dir / "cv_boxplot.png")
    sel = EV.select_model(summ, cfg)
    (cfg.logs_dir / "selected_model.json").write_text(
        json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("cv -> terpilih: %s (%.4f ± %.4f); beats_baseline=%s",
             sel["selected"], sel["mean"], sel["std"], sel["beats_baseline"])


def stage_final(cfg, allow_retest=False):
    train = pd.read_csv(_need(cfg.processed_dir / "train.csv"))
    test = pd.read_csv(_need(cfg.processed_dir / "test.csv"))
    sel = json.loads(_need(cfg.logs_dir / "selected_model.json").read_text(encoding="utf-8"))
    models = build_models(cfg)
    res, pred_df, _ = EV.final_test_evaluation(models, sel["selected"], train, test, cfg, allow_retest)
    res.to_csv(cfg.tables_dir / "test_metrics.csv", index=False)
    pred_df.to_csv(cfg.tables_dir / "test_predictions.csv", index=False)
    EV.plot_confusion(pred_df.y_true, pred_df.y_pred, cfg.figures_dir / "confusion_matrix_test.png",
                      f"Confusion matrix test — {sel['selected']}")
    pc = EA.per_class_report(pred_df.y_true, pred_df.y_pred)
    seg = EA.segment_table(test, pred_df, cfg)
    conf = EA.confident_errors(pred_df, cfg)
    pc.to_csv(cfg.tables_dir / "error_per_class.csv", index=False)
    seg.to_csv(cfg.tables_dir / "error_per_segment.csv", index=False)
    conf.to_csv(cfg.tables_dir / "error_confident.csv", index=False)
    EA.draft_error_table(pc, seg, conf, cfg).to_csv(cfg.tables_dir / "analisis_kesalahan_draft.csv", index=False)
    log.info("final -> test metrics ditulis; lengkapi analisis_kesalahan_draft.csv secara manual")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="uas_ml")
    ap.add_argument("stage", choices=["audit", "split", "cv", "final", "all"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--allow-retest", action="store_true",
                    help="izinkan evaluasi test ulang (catat alasannya!)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    cfg.ensure_dirs()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(cfg.logs_dir / "run.log", encoding="utf-8")])
    env.set_seed(cfg.seed)
    info = env.record_environment(cfg)
    log.info("seed=%s python=%s sklearn=%s", info["seed"], info["python"], info["scikit-learn"])
    stages = {"audit": stage_audit, "split": stage_split, "cv": stage_cv,
              "final": lambda c: stage_final(c, a.allow_retest)}
    for s in (["audit", "split", "cv", "final"] if a.stage == "all" else [a.stage]):
        stages[s](cfg)


if __name__ == "__main__":
    main()

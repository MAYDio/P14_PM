"""Pembaca konfigurasi. Semua path diselesaikan relatif terhadap folder berkas config."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class Config:
    raw: dict
    root: Path

    # --- akses ringkas -------------------------------------------------
    @property
    def seed(self) -> int:
        return int(self.raw["project"]["seed"])

    @property
    def data(self) -> dict:
        return self.raw["data"]

    def path(self, key_path: str) -> Path:
        return (self.root / key_path).resolve()

    @property
    def raw_path(self) -> Path:
        return self.path(self.data["raw_path"])

    @property
    def out_dir(self) -> Path:
        return self.path(self.raw["output"]["dir"])

    @property
    def processed_dir(self) -> Path:
        return self.path(self.raw["output"]["processed_dir"])

    @property
    def tables_dir(self) -> Path:
        return self.out_dir / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.out_dir / "figures"

    @property
    def logs_dir(self) -> Path:
        return self.out_dir / "logs"

    @property
    def feature_columns(self) -> list[str]:
        return list(self.data["numeric_features"]) + list(self.data["categorical_features"])

    def ensure_dirs(self) -> None:
        for d in (self.tables_dir, self.figures_dir, self.logs_dir, self.processed_dir):
            d.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path = "config.yaml") -> Config:
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = Config(raw=raw, root=path.parent)
    if not cfg.feature_columns:
        raise ValueError(
            "config.yaml: numeric_features/categorical_features masih kosong. "
            "Isi daftar fitur sesuai kolom di data/raw/dataset.csv."
        )
    return cfg

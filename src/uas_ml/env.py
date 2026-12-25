"""Seed, versi pustaka, dan sidik jari data -> bukti reproduksibilitas."""
from __future__ import annotations
import hashlib, json, os, platform, random, subprocess, sys
from importlib import metadata
from pathlib import Path
import numpy as np

LIBS = ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "PyYAML", "joblib"]


def set_seed(seed: int) -> None:
    """Seed global. Estimator & splitter tetap diberi random_state eksplisit
    (seed global saja tidak cukup untuk sklearn)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)  # hanya berefek pada subproses baru


def library_versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for lib in LIBS:
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = "TIDAK TERPASANG"
    return out


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_commit(root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


def record_environment(cfg, extra: dict | None = None) -> dict:
    info = {"seed": cfg.seed, **library_versions(), "git_commit": git_commit(cfg.root)}
    if cfg.raw_path.exists():
        info["data_file"] = str(cfg.raw_path.relative_to(cfg.root))
        info["data_sha256"] = file_sha256(cfg.raw_path)
        info["data_size_bytes"] = cfg.raw_path.stat().st_size
    if extra:
        info.update(extra)
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.logs_dir / "environment.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    return info

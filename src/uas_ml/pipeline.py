"""Seluruh preprocessing + model berada DI DALAM Pipeline (fit hanya pada data latih tiap fold)."""
from __future__ import annotations
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASELINE = "baseline_dummy"


def build_preprocessor(numeric: list[str], categorical: list[str], cat_min_frequency: int = 5):
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=cat_min_frequency,
                                     sparse_output=False)),
        ]), categorical))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_models(cfg) -> dict[str, Pipeline]:
    """Baseline + 3 kandidat. Preprocessing identik (objek baru per model, konfigurasi sama)."""
    d, seed, mp = cfg.data, cfg.seed, cfg.raw["models"]

    def pre():
        return build_preprocessor(d["numeric_features"], d["categorical_features"],
                                  d.get("cat_min_frequency", 5))

    return {
        BASELINE: Pipeline([("pre", pre()),
                            ("clf", DummyClassifier(strategy="most_frequent"))]),
        "logistic_regression": Pipeline([("pre", pre()), ("clf", LogisticRegression(
            random_state=seed, **mp["logistic_regression"]))]),
        "random_forest": Pipeline([("pre", pre()), ("clf", RandomForestClassifier(
            random_state=seed, **mp["random_forest"]))]),
        "hist_gradient_boosting": Pipeline([("pre", pre()), ("clf", HistGradientBoostingClassifier(
            random_state=seed, **mp["hist_gradient_boosting"]))]),
    }

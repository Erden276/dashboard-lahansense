"""Pipeline training, evaluasi, dan live inference Machine Learning dengan scikit-learn."""

from __future__ import annotations

import json
import logging
import random
import threading
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from hydroshield.models import PredictionResult, TelemetryPayload

ML_CLASSES: tuple[str, ...] = ("AMAN", "SIAGA", "BAHAYA")
logger = logging.getLogger(__name__)
FEATURE_COLUMNS: tuple[str, ...] = (
    "jarak_cm",
    "suhu",
    "lembap",
    "batas_bahaya",
    "selisih_bahaya",
)


class DatasetValidationError(ValueError):
    """Error saat dataset tidak memenuhi syarat Stage 3."""


@dataclass(frozen=True)
class ModelEvaluation:
    """Hasil evaluasi lengkap model klasifikasi untuk ditampilkan dan dilaporkan."""

    model_name: str
    dataset_rows: int
    train_rows: int
    test_rows: int
    class_distribution: dict[str, int]
    accuracy: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    confusion_matrix: list[list[int]]
    labels: list[str]
    per_class_report: dict[str, dict[str, float]]
    source_dataset: str
    is_simulated_baseline: bool
    trained_at: str


@dataclass
class LoadedModelBundle:
    """Model terlatih dan metadata evaluasi yang dimuat ke memori."""

    pipeline: Pipeline
    evaluation: ModelEvaluation


class ModelRegistry:
    """Pemegang model ML aktif yang thread-safe agar bisa di-reload tanpa restart."""

    def __init__(self, model_path: str | Path) -> None:
        self._model_path = Path(model_path)
        self._lock = threading.Lock()
        self._bundle: LoadedModelBundle | None = load_model_bundle(self._model_path)

    def get_bundle(self) -> LoadedModelBundle | None:
        """Ambil model aktif saat ini secara thread-safe."""
        with self._lock:
            return self._bundle

    def set_bundle(self, bundle: LoadedModelBundle) -> Path:
        """Simpan model baru ke disk dan aktifkan langsung di memori."""
        saved_path = save_model_bundle(bundle, self._model_path)
        with self._lock:
            self._bundle = bundle
        return saved_path


def clean_and_prepare_dataframe(
    df: pd.DataFrame,
    *,
    default_batas_bahaya: int = 30,
    min_rows: int = 150,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Bersihkan dataset sensor dan siapkan fitur serta label yang valid."""
    if df.empty:
        raise DatasetValidationError("Dataset kosong.")

    working = df.copy()
    working.columns = [str(c).strip().lower() for c in working.columns]

    if "label" not in working.columns:
        if "status" in working.columns:
            working["label"] = working["status"]
        else:
            raise DatasetValidationError("Kolom target 'label' (atau 'status') tidak ditemukan.")

    if "jarak_cm" not in working.columns:
        raise DatasetValidationError("Kolom fitur wajib 'jarak_cm' tidak ditemukan.")

    if "suhu" not in working.columns:
        working["suhu"] = pd.NA
    if "lembap" not in working.columns:
        working["lembap"] = pd.NA
    if "batas_bahaya" not in working.columns:
        working["batas_bahaya"] = default_batas_bahaya

    for col in ("jarak_cm", "suhu", "lembap", "batas_bahaya"):
        working[col] = pd.to_numeric(working[col], errors="coerce")

    working["label"] = working["label"].astype(str).str.strip().str.upper()

    # Buang baris timeout/error jarak >= 999, negatif, NaN jarak, atau label tidak valid
    valid_mask = (
        working["jarak_cm"].notna()
        & (working["jarak_cm"] >= 0.0)
        & (working["jarak_cm"] < 999.0)
        & working["batas_bahaya"].notna()
        & working["label"].isin(ML_CLASSES)
    )
    cleaned = working.loc[valid_mask].copy()
    if deduplicate:
        cleaned = cleaned.drop_duplicates(
            subset=["jarak_cm", "suhu", "lembap", "batas_bahaya", "label"]
        )
    cleaned["selisih_bahaya"] = cleaned["jarak_cm"] - cleaned["batas_bahaya"]

    if len(cleaned) < min_rows:
        raise DatasetValidationError(
            f"Jumlah data bersih hanya {len(cleaned)} baris; minimal wajib {min_rows} baris."
        )

    present_classes = set(cleaned["label"].unique())
    missing_classes = [cls for cls in ML_CLASSES if cls not in present_classes]
    if missing_classes:
        raise DatasetValidationError(
            f"Dataset harus memiliki minimal 3 kelas (AMAN, SIAGA, BAHAYA). "
            f"Kelas yang belum ada: {', '.join(missing_classes)}"
        )

    return cleaned.reset_index(drop=True)


def _build_classifier(algorithm: str) -> tuple[str, Any]:
    if algorithm == "decision_tree":
        return "DecisionTreeClassifier", DecisionTreeClassifier(
            max_depth=6,
            class_weight="balanced",
            random_state=42,
        )
    if algorithm == "logistic_regression":
        return "LogisticRegression", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
    return "RandomForestClassifier", RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
    )


def _balance_training_data(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Seimbangkan jumlah sampel per kelas pada data latih (tanpa menyentuh data uji)."""
    counts = y_train.value_counts()
    if counts.empty:
        return x_train, y_train

    # Target berada di antara median dan maksimum (maks 250 per kelas) agar tidak terlalu timpang
    max_count = int(counts.max())
    target_per_class = min(max(max_count, 60), 250)
    rng = random.Random(seed)

    combined = x_train.copy()
    combined["_label"] = y_train.values
    balanced_parts: list[pd.DataFrame] = []

    for cls in ML_CLASSES:
        cls_df = combined[combined["_label"] == cls]
        if cls_df.empty:
            continue
        if len(cls_df) >= target_per_class:
            sampled = cls_df.sample(n=target_per_class, random_state=seed)
            balanced_parts.append(sampled)
        else:
            extra_needed = target_per_class - len(cls_df)
            base_rows = cls_df.to_dict(orient="records")
            synth_rows: list[dict[str, Any]] = []
            for _ in range(extra_needed):
                row = dict(rng.choice(base_rows))
                batas_bahaya = float(row["batas_bahaya"])
                batas_siaga = batas_bahaya + 15.0
                jarak = float(row["jarak_cm"]) + rng.uniform(-0.8, 0.8)
                if cls == "BAHAYA":
                    jarak = max(2.0, min(batas_bahaya, jarak))
                elif cls == "SIAGA":
                    jarak = max(batas_bahaya + 0.2, min(batas_siaga, jarak))
                else:
                    jarak = max(batas_siaga + 0.5, jarak)
                row["jarak_cm"] = round(jarak, 1)
                row["selisih_bahaya"] = round(jarak - batas_bahaya, 1)
                if pd.notna(row.get("suhu")):
                    row["suhu"] = round(float(row["suhu"]) + rng.uniform(-0.3, 0.3), 1)
                if pd.notna(row.get("lembap")):
                    row["lembap"] = round(
                        max(20.0, min(100.0, float(row["lembap"]) + rng.uniform(-1.5, 1.5))), 1
                    )
                synth_rows.append(row)
            balanced_parts.append(pd.concat([cls_df, pd.DataFrame(synth_rows)], ignore_index=True))

    balanced = (
        pd.concat(balanced_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    return balanced[list(FEATURE_COLUMNS)], balanced["_label"]


def train_and_evaluate(
    df: pd.DataFrame,
    *,
    algorithm: str = "random_forest",
    source_dataset: str = "dataset_real",
    is_simulated_baseline: bool = False,
    min_rows: int = 150,
    test_size: float = 0.2,
    balance_classes: bool = False,
    deduplicate: bool = True,
) -> LoadedModelBundle:
    """Jalankan pipeline Clean -> Dedup -> Split -> Train -> Evaluate scikit-learn."""
    cleaned = clean_and_prepare_dataframe(df, min_rows=min_rows, deduplicate=deduplicate)
    x_data = cleaned[list(FEATURE_COLUMNS)]
    y_data = cleaned["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x_data,
        y_data,
        test_size=test_size,
        stratify=y_data,
        random_state=42,
    )
    if balance_classes:
        x_train, y_train = _balance_training_data(x_train, y_train, seed=42)

    model_name, clf = _build_classifier(algorithm)
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", clf),
        ]
    )
    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)

    labels = list(ML_CLASSES)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    report_raw = classification_report(
        y_test,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        cls: {
            "precision": float(report_raw[cls]["precision"]),
            "recall": float(report_raw[cls]["recall"]),
            "f1-score": float(report_raw[cls]["f1-score"]),
            "support": float(report_raw[cls]["support"]),
        }
        for cls in labels
        if cls in report_raw
    }
    class_dist = {cls: int((y_data == cls).sum()) for cls in labels}

    evaluation = ModelEvaluation(
        model_name=model_name,
        dataset_rows=int(len(cleaned)),
        train_rows=int(len(x_train)),
        test_rows=int(len(x_test)),
        class_distribution=class_dist,
        accuracy=float(accuracy_score(y_test, y_pred)),
        precision_weighted=float(
            precision_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        recall_weighted=float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        f1_weighted=float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        confusion_matrix=[[int(cell) for cell in row] for row in cm.tolist()],
        labels=labels,
        per_class_report=per_class,
        source_dataset=source_dataset,
        is_simulated_baseline=is_simulated_baseline,
        trained_at=datetime.now().astimezone().isoformat(timespec="seconds"),
    )
    return LoadedModelBundle(pipeline=pipeline, evaluation=evaluation)


def save_model_bundle(bundle: LoadedModelBundle, model_path: str | Path) -> Path:
    """Simpan pipeline terlatih dan file metrics.json berdampingan."""
    target = Path(model_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": bundle.pipeline,
            "evaluation": asdict(bundle.evaluation),
        },
        target,
    )
    metrics_path = target.with_suffix(".metrics.json")
    metrics_path.write_text(
        json.dumps(asdict(bundle.evaluation), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return target


def load_model_bundle(model_path: str | Path) -> LoadedModelBundle | None:
    """Muat model terlatih dari disk, atau None jika file belum ada atau tidak kompatibel."""
    target = Path(model_path)
    if not target.exists():
        return None
    try:
        payload = joblib.load(target)
        eval_data = payload["evaluation"]
        evaluation = ModelEvaluation(**eval_data)
        return LoadedModelBundle(pipeline=payload["pipeline"], evaluation=evaluation)
    except (TypeError, ValueError, EOFError, AttributeError, ModuleNotFoundError, KeyError) as exc:
        logger.warning(
            "Model tersimpan di %s tidak kompatibel dengan versi scikit-learn saat ini (%s); "
            "model akan dibuat ulang.",
            target,
            exc,
        )
        return None


def predict_telemetry(
    bundle: LoadedModelBundle | None,
    telemetry: TelemetryPayload | None,
) -> PredictionResult | None:
    """Prediksi kelas status air dari satu pembacaan telemetry secara live."""
    if bundle is None or telemetry is None or telemetry.is_sensor_error:
        return None

    row = pd.DataFrame(
        [
            {
                "jarak_cm": telemetry.jarak_cm,
                "suhu": telemetry.suhu,
                "lembap": telemetry.lembap,
                "batas_bahaya": telemetry.batas_bahaya,
                "selisih_bahaya": telemetry.jarak_cm - telemetry.batas_bahaya,
            }
        ]
    )
    predicted = str(bundle.pipeline.predict(row)[0])
    classes = [str(c) for c in bundle.pipeline.classes_]
    probs_arr = bundle.pipeline.predict_proba(row)[0]
    probabilities = {cls: float(prob) for cls, prob in zip(classes, probs_arr, strict=True)}
    confidence = float(probabilities.get(predicted, max(probs_arr)))

    return PredictionResult(
        predicted_label=predicted,
        confidence=confidence,
        probabilities=probabilities,
        model_name=bundle.evaluation.model_name,
        source_dataset=bundle.evaluation.source_dataset,
    )


def generate_baseline_demo_dataset(
    rows_per_class: int = 60,
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Buat dataset simulasi awal (180 baris) hanya untuk bootstrap demo sebelum rekaman real."""
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []

    for _ in range(rows_per_class):
        batas = rng.choice([25, 30, 35, 40])
        jarak_aman = round(rng.uniform(batas + 18.0, 115.0), 1)
        records.append(
            {
                "jarak_cm": jarak_aman,
                "suhu": round(rng.uniform(25.5, 29.8), 1),
                "lembap": round(rng.uniform(58.0, 74.0), 0),
                "batas_bahaya": batas,
                "batas_siaga": batas + 15,
                "label": "AMAN",
            }
        )

        jarak_siaga = round(rng.uniform(batas + 1.5, batas + 14.5), 1)
        records.append(
            {
                "jarak_cm": jarak_siaga,
                "suhu": round(rng.uniform(27.0, 31.0), 1),
                "lembap": round(rng.uniform(66.0, 82.0), 0),
                "batas_bahaya": batas,
                "batas_siaga": batas + 15,
                "label": "SIAGA",
            }
        )

        jarak_bahaya = round(rng.uniform(4.0, max(5.0, batas - 0.5)), 1)
        records.append(
            {
                "jarak_cm": jarak_bahaya,
                "suhu": round(rng.uniform(28.5, 33.5), 1),
                "lembap": round(rng.uniform(74.0, 92.0), 0),
                "batas_bahaya": batas,
                "batas_siaga": batas + 15,
                "label": "BAHAYA",
            }
        )

    rng.shuffle(records)
    return pd.DataFrame(records)

"""Dataset-specific schemas and isolated artifact locations."""

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DatasetSchema:
    name: str
    columns: tuple[str, ...]
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    plot_categories: tuple[str, ...]
    currency: str
    mileage_column: str
    mileage_label: str
    price_bands: tuple[int, int]
    year_bands: tuple[int, int]
    mileage_bands: tuple[int, int]

    @property
    def feature_columns(self) -> list[str]:
        return [
            column for column in self.columns
            if column in self.numeric_features or column in self.categorical_features
        ]

    @property
    def group_columns(self) -> list[str]:
        return [column for column in self.columns if column != "selling_price"]

    @property
    def numeric_columns(self) -> list[str]:
        return [*self.numeric_features, "selling_price"]


DATASET = DatasetSchema(
    name="used_cars",
    columns=(
        "name", "brand", "model", "body", "year", "mileage",
        "engine_volume", "fuel", "registration", "selling_price",
    ),
    numeric_features=("year", "mileage", "engine_volume"),
    categorical_features=("brand", "model", "body", "fuel", "registration"),
    plot_categories=("brand", "body", "fuel", "registration"),
    currency="USD",
    mileage_column="mileage",
    mileage_label="Mileage (original dataset units; conversion unverified)",
    price_bands=(10000, 30000),
    year_bands=(2000, 2010),
    mileage_bands=(100, 200),
)

ACTIVE_SCHEMA = DATASET
ACTIVE_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "cars.csv"
ACTIVE_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ACTIVE_MODEL_DIR = PROJECT_ROOT / "models"
ACTIVE_REPORT_DIR = PROJECT_ROOT / "reports"
DATASET_SOURCE_URL = (
    "https://raw.githubusercontent.com/subha996/Used-Car-Price-Prediction/"
    "main/data/Car_Raw_Data.csv"
)


def schema_from_columns(columns) -> DatasetSchema:
    return ACTIVE_SCHEMA


def schema_for(data) -> DatasetSchema:
    return schema_from_columns(data.columns)

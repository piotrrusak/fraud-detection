from __future__ import annotations

from pathlib import Path
import json
import pickle
from typing import Any

import click
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler


TRANSACTION_ID_COL = "TransactionID"
FIT_SPLIT_NAME = "q1_q2_static_train"

D_COLS = [f"D{i}" for i in range(1, 16)]
DIST_COLS = ["dist1", "dist2"]
M_COLS = [f"M{i}" for i in range(1, 10)]

ONE_HOT_COLS = ["card4", "ProductCD"]
LABEL_ENCODE_COLS = ["P_emaildomain", "R_emaildomain"]


def read_split(input_dir: Path, split_name: str) -> pd.DataFrame:
    transaction_path = input_dir / f"{split_name}_transaction.csv"
    identity_path = input_dir / f"{split_name}_identity.csv"

    if not transaction_path.exists():
        raise click.ClickException(f"Nie znaleziono pliku: {transaction_path}")

    transaction_df = pd.read_csv(transaction_path)

    if identity_path.exists():
        identity_df = pd.read_csv(identity_path)
        return transaction_df.merge(identity_df, on=TRANSACTION_ID_COL, how="left")

    click.secho(
        f"Brak pliku identity dla splitu {split_name}. Używam samych transaction.",
        fg="yellow",
    )
    return transaction_df


def find_split_names(input_dir: Path) -> list[str]:
    split_names = []

    for path in sorted(input_dir.glob("*_transaction.csv")):
        split_name = path.name.removesuffix("_transaction.csv")
        split_names.append(split_name)

    if not split_names:
        raise click.ClickException(
            f"Nie znaleziono żadnych plików *_transaction.csv w {input_dir}"
        )

    if FIT_SPLIT_NAME not in split_names:
        raise click.ClickException(
            f"Brakuje splitu {FIT_SPLIT_NAME}. "
            f"Najpierw uruchom: fd split-ieeecis"
        )

    return split_names


def _series_to_clean_str(series: pd.Series) -> pd.Series:
    """
    Zamienia wartości typu 13926.0 na '13926', a braki na 'unknown'.
    Przydaje się do ID tworzonych z kolumn liczbowych.
    """
    numeric = pd.to_numeric(series, errors="coerce")

    result = series.astype("object").where(series.notna(), "unknown").astype(str)
    numeric_mask = numeric.notna()

    result.loc[numeric_mask] = numeric.loc[numeric_mask].astype("int64").astype(str)

    return result


def add_transaction_amount_log(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "TransactionAmt" in df.columns:
        df["TransactionAmt_log"] = np.log1p(df["TransactionAmt"])

    return df


def add_missing_flags(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()

    for col in columns:
        if col in df.columns:
            df[f"{col}_was_nan"] = df[col].isna().astype("int8")

    return df


def map_binary_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "card6" in df.columns:
        mapping = {
            "debit": 0,
            "credit": 1,
            "charge card": 2,
            "debit or credit": 3,
            "unknown": -1,
        }
        df["card6_bin"] = (
            df["card6"]
            .fillna("unknown")
            .astype(str)
            .str.lower()
            .map(mapping)
            .fillna(-1)
            .astype("int16")
        )

    if "DeviceType" in df.columns:
        mapping = {
            "desktop": 0,
            "mobile": 1,
            "unknown": -1,
        }
        df["DeviceType_bin"] = (
            df["DeviceType"]
            .fillna("unknown")
            .astype(str)
            .str.lower()
            .map(mapping)
            .fillna(-1)
            .astype("int16")
        )

    return df


def map_m_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in M_COLS:
        if col in df.columns:
            df[f"{col}_enc"] = (
                df[col]
                .map({"F": 0, "T": 1})
                .fillna(-1)
                .astype("int8")
            )

    return df


def add_client_uid(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "card1" in df.columns and "addr1" in df.columns:
        df["client_uid"] = (
            _series_to_clean_str(df["card1"])
            + "_"
            + _series_to_clean_str(df["addr1"])
        )

    return df


def add_device_id(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "DeviceInfo" in df.columns and "DeviceType" in df.columns:
        device_info = df["DeviceInfo"].fillna("unknown").astype(str)
        device_type = df["DeviceType"].fillna("unknown").astype(str)
        df["device_id"] = device_info + "_" + device_type
    elif "DeviceInfo" in df.columns:
        df["device_id"] = df["DeviceInfo"].fillna("unknown").astype(str)

    return df


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cechy tworzone przed fitowaniem/transformacją:
    - log TransactionAmt,
    - flagi braków,
    - binarne/kodowane pomocnicze kolumny,
    - client_uid,
    - device_id.
    """
    df = df.copy()

    df = add_transaction_amount_log(df)
    df = add_missing_flags(df, D_COLS + DIST_COLS)
    df = map_binary_columns(df)
    df = map_m_columns(df)
    df = add_client_uid(df)
    df = add_device_id(df)

    return df


def fit_preprocessor(train_df: pd.DataFrame, id_nan_threshold: float) -> dict[str, Any]:
    all_cols = list(train_df.columns)

    id_cols = [col for col in all_cols if col.startswith("id_")]
    id_cols_to_drop = [
        col for col in id_cols if train_df[col].isna().mean() >= id_nan_threshold
    ]

    numeric_cols = train_df.select_dtypes(include=["number"]).columns.tolist()

    # Etykieta nie jest featurem.
    numeric_cols = [col for col in numeric_cols if col != "isFraud"]

    # Kolumny id_* usuwane przez threshold nie powinny być imputowane ani skalowane.
    numeric_cols = [col for col in numeric_cols if col not in id_cols_to_drop]

    numeric_imputer = SimpleImputer(strategy="median")
    numeric_imputer.fit(train_df[numeric_cols])

    imputed_train_numeric = numeric_imputer.transform(train_df[numeric_cols])

    numeric_scaler = StandardScaler()
    numeric_scaler.fit(imputed_train_numeric)

    one_hot_categories: dict[str, list[str]] = {}

    for col in ONE_HOT_COLS:
        if col in train_df.columns:
            categories = (
                train_df[col]
                .fillna("unknown")
                .astype(str)
                .sort_values()
                .unique()
                .tolist()
            )
            one_hot_categories[col] = categories

    label_cols_existing = [
        col for col in LABEL_ENCODE_COLS if col in train_df.columns
    ]

    label_encoder = None
    if label_cols_existing:
        label_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
        )
        label_encoder.fit(train_df[label_cols_existing].fillna("unknown").astype(str))

    return {
        "id_cols_to_drop": id_cols_to_drop,
        "numeric_cols": numeric_cols,
        "numeric_imputer": numeric_imputer,
        "numeric_scaler": numeric_scaler,
        "one_hot_categories": one_hot_categories,
        "label_cols": label_cols_existing,
        "label_encoder": label_encoder,
    }


def transform_df(df: pd.DataFrame, preprocessor: dict[str, Any]) -> pd.DataFrame:
    df = df.copy()
    df = add_basic_features(df)

    id_cols_to_drop = preprocessor["id_cols_to_drop"]
    df = df.drop(columns=[col for col in id_cols_to_drop if col in df.columns])

    numeric_cols = preprocessor["numeric_cols"]

    for col in numeric_cols:
        if col not in df.columns:
            df[col] = pd.NA

    imputed_numeric = preprocessor["numeric_imputer"].transform(df[numeric_cols])
    scaled_numeric = preprocessor["numeric_scaler"].transform(imputed_numeric)

    df[numeric_cols] = scaled_numeric

    label_cols = preprocessor["label_cols"]
    label_encoder = preprocessor["label_encoder"]

    if label_cols and label_encoder is not None:
        for col in label_cols:
            if col not in df.columns:
                df[col] = "unknown"

        encoded = label_encoder.transform(
            df[label_cols].fillna("unknown").astype(str)
        )

        for idx, col in enumerate(label_cols):
            df[f"{col}_enc"] = encoded[:, idx].astype("int32")

    for col, categories in preprocessor["one_hot_categories"].items():
        if col not in df.columns:
            df[col] = "unknown"

        values = df[col].fillna("unknown").astype(str)

        for category in categories:
            safe_category = (
                str(category)
                .replace(" ", "_")
                .replace("/", "_")
                .replace(".", "_")
                .replace("-", "_")
            )
            df[f"{col}_{safe_category}"] = (values == category).astype("int8")

    # Surowe kolumny tekstowe zostawiamy tylko tam, gdzie są potrzebne do grafu.
    keep_text_cols = {
        "client_uid",
        "device_id",
        "P_emaildomain",
        "R_emaildomain",
        "DeviceInfo",
    }

    object_cols_to_drop = [
        col
        for col in df.select_dtypes(include=["object"]).columns
        if col not in keep_text_cols
    ]

    df = df.drop(columns=object_cols_to_drop)

    return df


@click.command("preprocess-ieeecis")
@click.option(
    "--input-dir",
    "-i",
    type=click.Path(path_type=Path),
    default=Path("data") / "ieeecis" / "splits",
    show_default=True,
    help="Folder ze splitami z komendy split-ieeecis.",
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(path_type=Path),
    default=Path("data") / "ieeecis" / "preprocessed",
    show_default=True,
    help="Folder wyjściowy na preprocessed CSV.",
)
@click.option(
    "--id-nan-threshold",
    type=float,
    default=0.9,
    show_default=True,
    help="Próg usuwania kolumn id_* z dużym procentem NaN.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Nadpisz istniejące pliki.",
)
def preprocess_ieeecis(
    input_dir: Path,
    output_dir: Path,
    id_nan_threshold: float,
    force: bool,
) -> None:
    """Preprocessing IEEE-CIS po splitach czasowych."""
    if not 0.0 <= id_nan_threshold <= 1.0:
        raise click.ClickException("--id-nan-threshold musi być z zakresu [0, 1].")

    if output_dir.exists() and any(output_dir.iterdir()) and not force:
        raise click.ClickException(
            f"Folder {output_dir} już istnieje i nie jest pusty. "
            "Użyj --force, żeby nadpisać."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    split_names = find_split_names(input_dir)

    click.secho("Wczytuję split treningowy do fitowania preprocessingu...", fg="cyan")
    fit_df = read_split(input_dir, FIT_SPLIT_NAME)
    fit_df = add_basic_features(fit_df)

    click.secho(
        "Fituję imputery, encodery i scaler tylko na q1_q2_static_train...",
        fg="cyan",
    )
    preprocessor = fit_preprocessor(fit_df, id_nan_threshold=id_nan_threshold)

    metadata = {
        "fit_split": FIT_SPLIT_NAME,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "id_nan_threshold": id_nan_threshold,
        "dropped_id_columns": preprocessor["id_cols_to_drop"],
        "numeric_imputed_columns": preprocessor["numeric_cols"],
        "scaled_numeric_columns": preprocessor["numeric_cols"],
        "transaction_amount_log": "TransactionAmt_log" in preprocessor["numeric_cols"],
        "label_encoded_columns": preprocessor["label_cols"],
        "one_hot_columns": list(preprocessor["one_hot_categories"].keys()),
        "one_hot_categories": preprocessor["one_hot_categories"],
        "splits": {},
    }

    click.secho("Transformuję wszystkie splity...", fg="cyan")

    for split_name in split_names:
        click.echo(f"- {split_name}")

        raw_df = read_split(input_dir, split_name)
        processed_df = transform_df(raw_df, preprocessor)

        output_path = output_dir / f"{split_name}.csv"
        processed_df.to_csv(output_path, index=False)

        metadata["splits"][split_name] = {
            "rows": int(len(processed_df)),
            "columns": int(len(processed_df.columns)),
            "output_path": str(output_path),
            "fraud_rate": (
                float(processed_df["isFraud"].mean())
                if "isFraud" in processed_df.columns
                else None
            ),
        }

    metadata_path = output_dir / "preprocess_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    preprocessor_path = output_dir / "preprocessor.pkl"
    with preprocessor_path.open("wb") as f:
        pickle.dump(preprocessor, f)

    click.secho("Gotowe.", fg="green")
    click.echo(f"Folder: {output_dir}")
    click.echo(f"Metadata: {metadata_path}")
    click.echo(f"Preprocessor: {preprocessor_path}")
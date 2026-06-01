from __future__ import annotations

from pathlib import Path
import json

import click
import pandas as pd


TRANSACTION_ID_COL = "TransactionID"
TIMESTAMP_COL = "TransactionDT"
LABEL_COL = "isFraud"


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise click.ClickException(f"Nie znaleziono pliku: {path}")
    return pd.read_csv(path)


def _write_split(
    split_name: str,
    transaction_df: pd.DataFrame,
    identity_df: pd.DataFrame | None,
    output_dir: Path,
) -> dict:
    transaction_path = output_dir / f"{split_name}_transaction.csv"
    transaction_df.to_csv(transaction_path, index=False)

    identity_rows = 0
    identity_path = None

    if identity_df is not None:
        transaction_ids = set(transaction_df[TRANSACTION_ID_COL])
        split_identity_df = identity_df[
            identity_df[TRANSACTION_ID_COL].isin(transaction_ids)
        ].copy()

        identity_path = output_dir / f"{split_name}_identity.csv"
        split_identity_df.to_csv(identity_path, index=False)
        identity_rows = len(split_identity_df)

    fraud_rate = None
    fraud_count = None

    if LABEL_COL in transaction_df.columns:
        fraud_count = int(transaction_df[LABEL_COL].sum())
        fraud_rate = float(transaction_df[LABEL_COL].mean())

    return {
        "name": split_name,
        "transaction_path": str(transaction_path),
        "identity_path": str(identity_path) if identity_path else None,
        "transaction_rows": int(len(transaction_df)),
        "identity_rows": int(identity_rows),
        "transaction_dt_min": int(transaction_df[TIMESTAMP_COL].min()),
        "transaction_dt_max": int(transaction_df[TIMESTAMP_COL].max()),
        "fraud_count": fraud_count,
        "fraud_rate": fraud_rate,
    }


@click.command("split-ieeecis")
@click.option(
    "--input-dir",
    "-i",
    type=click.Path(path_type=Path),
    default=Path("data") / "ieeecis" / "raw",
    show_default=True,
    help="Folder z train_transaction.csv i train_identity.csv.",
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(path_type=Path),
    default=Path("data") / "ieeecis" / "splits",
    show_default=True,
    help="Folder wyjściowy na splity czasowe.",
)
@click.option(
    "--test-size",
    type=float,
    default=0.05,
    show_default=True,
    help="Ostatni procent danych chronologicznie wydzielony jako test.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Nadpisz istniejący folder splitów.",
)
def split_ieeecis(input_dir: Path, output_dir: Path, test_size: float, force: bool) -> None:
    """
    Podziel IEEE-CIS chronologicznie po TransactionDT.

    Wynik:
    - q1
    - q2
    - q1_q2_static_train
    - q3_pyclad_task1
    - q4_pyclad_task2
    - test
    """
    if not 0 < test_size < 0.25:
        raise click.ClickException("--test-size musi być z zakresu (0, 0.25).")

    if output_dir.exists() and any(output_dir.iterdir()) and not force:
        raise click.ClickException(
            f"Folder {output_dir} już istnieje i nie jest pusty. "
            "Użyj --force, żeby nadpisać."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    transaction_path = input_dir / "train_transaction.csv"
    identity_path = input_dir / "train_identity.csv"

    click.secho("Wczytuję dane IEEE-CIS...", fg="cyan")

    transaction_df = _read_csv(transaction_path)

    identity_df = None
    if identity_path.exists():
        identity_df = _read_csv(identity_path)
    else:
        click.secho(
            f"Nie znaleziono {identity_path}. Zostaną zapisane tylko pliki transaction.",
            fg="yellow",
        )

    required_cols = {TRANSACTION_ID_COL, TIMESTAMP_COL}
    missing_cols = required_cols - set(transaction_df.columns)

    if missing_cols:
        raise click.ClickException(
            "Brakuje wymaganych kolumn w train_transaction.csv: "
            + ", ".join(sorted(missing_cols))
        )

    if LABEL_COL not in transaction_df.columns:
        click.secho(
            f"Uwaga: nie znaleziono kolumny {LABEL_COL}. "
            "Fraud rate nie zostanie policzony.",
            fg="yellow",
        )

    click.secho("Sortuję chronologicznie po TransactionDT...", fg="cyan")

    transaction_df = transaction_df.sort_values(
        by=[TIMESTAMP_COL, TRANSACTION_ID_COL],
        ascending=True,
    ).reset_index(drop=True)

    n_rows = len(transaction_df)

    q1_end = int(n_rows * 0.25)
    q2_end = int(n_rows * 0.50)
    q3_end = int(n_rows * 0.75)
    test_start = int(n_rows * (1.0 - test_size))

    if test_start <= q3_end:
        raise click.ClickException(
            "Test zaczyna się przed końcem Q3. Zmniejsz --test-size."
        )

    dt_min = int(transaction_df[TIMESTAMP_COL].min())
    dt_max = int(transaction_df[TIMESTAMP_COL].max())
    dt_range_seconds = dt_max - dt_min
    dt_range_days = dt_range_seconds / 60 / 60 / 24

    click.secho("Zakres czasowy train_transaction.csv:", fg="green")
    click.echo(f"- min TransactionDT: {dt_min}")
    click.echo(f"- max TransactionDT: {dt_max}")
    click.echo(f"- zakres sekund:     {dt_range_seconds}")
    click.echo(f"- zakres dni:        {dt_range_days:.2f}")
    click.echo(f"- liczba transakcji: {n_rows}")

    splits = {
        "q1": transaction_df.iloc[:q1_end].copy(),
        "q2": transaction_df.iloc[q1_end:q2_end].copy(),
        "q1_q2_static_train": transaction_df.iloc[:q2_end].copy(),
        "q3_pyclad_task1": transaction_df.iloc[q2_end:q3_end].copy(),
        "q4_pyclad_task2": transaction_df.iloc[q3_end:test_start].copy(),
        "test": transaction_df.iloc[test_start:].copy(),
    }

    metadata = {
        "source": {
            "input_dir": str(input_dir),
            "transaction_file": str(transaction_path),
            "identity_file": str(identity_path) if identity_path.exists() else None,
        },
        "split_strategy": {
            "sort_by": [TIMESTAMP_COL, TRANSACTION_ID_COL],
            "q1": "0% - 25%",
            "q2": "25% - 50%",
            "q1_q2_static_train": "0% - 50%",
            "q3_pyclad_task1": "50% - 75%",
            "q4_pyclad_task2": f"75% - {100 * (1.0 - test_size):.2f}%",
            "test": f"{100 * (1.0 - test_size):.2f}% - 100%",
            "test_size": test_size,
        },
        "time_range": {
            "transaction_dt_min": dt_min,
            "transaction_dt_max": dt_max,
            "range_seconds": dt_range_seconds,
            "range_days": dt_range_days,
        },
        "splits": [],
    }

    click.secho("Zapisuję splity...", fg="cyan")

    for split_name, split_df in splits.items():
        info = _write_split(
            split_name=split_name,
            transaction_df=split_df,
            identity_df=identity_df,
            output_dir=output_dir,
        )
        metadata["splits"].append(info)

    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    click.secho("Gotowe.", fg="green")
    click.echo(f"Folder splitów: {output_dir}")
    click.echo(f"Metadata: {metadata_path}")

    click.echo("")
    click.secho("Podsumowanie:", fg="green")

    for split_info in metadata["splits"]:
        fraud_rate = split_info["fraud_rate"]
        fraud_rate_str = f"{fraud_rate:.4f}" if fraud_rate is not None else "N/A"

        click.echo(
            f"- {split_info['name']}: "
            f"{split_info['transaction_rows']} transakcji, "
            f"DT {split_info['transaction_dt_min']}–{split_info['transaction_dt_max']}, "
            f"fraud_rate={fraud_rate_str}"
        )
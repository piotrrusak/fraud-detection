from __future__ import annotations

from pathlib import Path
import json
from typing import Any

import click
import numpy as np
import pandas as pd


TRANSACTION_ID_COL = "TransactionID"
LABEL_COL = "isFraud"

STATIC_SPLIT = "q1_q2_static_train"
TASK1_SPLIT = "q3_pyclad_task1"
TASK2_SPLIT = "q4_pyclad_task2"
TEST_SPLIT = "test"


def _require_pyg() -> tuple[Any, Any]:
    try:
        import torch
        from torch_geometric.data import HeteroData
    except ImportError as exc:
        raise click.ClickException(
            "Brakuje zależności torch / torch-geometric.\n"
            "Zainstaluj je np.:\n"
            "pdm add torch torch-geometric"
        ) from exc

    return torch, HeteroData


def _read_preprocessed_split(input_dir: Path, split_name: str) -> pd.DataFrame:
    path = input_dir / f"{split_name}.csv"

    if not path.exists():
        raise click.ClickException(f"Nie znaleziono pliku: {path}")

    df = pd.read_csv(path)
    df["__split__"] = split_name

    return df


def _clean_string_id(series: pd.Series, unknown_value: str = "unknown") -> pd.Series:
    return series.fillna(unknown_value).astype(str)


def _safe_std(series: pd.Series) -> float:
    value = series.std()
    if pd.isna(value):
        return 0.0
    return float(value)


def _get_amount_col(df: pd.DataFrame) -> str:
    if "TransactionAmt_log" in df.columns:
        return "TransactionAmt_log"
    if "TransactionAmt" in df.columns:
        return "TransactionAmt"

    raise click.ClickException(
        "Brakuje kolumny TransactionAmt_log albo TransactionAmt w danych."
    )


def _tensor_from_frame(torch: Any, frame: pd.DataFrame):
    values = frame.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    return torch.tensor(values, dtype=torch.float)


def _build_id_mapping(values: pd.Series) -> dict[str, int]:
    unique_values = sorted(values.dropna().astype(str).unique().tolist())
    return {value: idx for idx, value in enumerate(unique_values)}


def _build_edge_index(
    torch: Any,
    edges_df: pd.DataFrame,
    src_col: str,
    dst_col: str,
    src_mapping: dict[str, int],
    dst_mapping: dict[str, int],
):
    if edges_df.empty:
        return torch.empty((2, 0), dtype=torch.long)

    src = edges_df[src_col].astype(str).map(src_mapping)
    dst = edges_df[dst_col].astype(str).map(dst_mapping)

    valid = src.notna() & dst.notna()
    src = src[valid].astype("int64").to_numpy()
    dst = dst[valid].astype("int64").to_numpy()

    if len(src) == 0:
        return torch.empty((2, 0), dtype=torch.long)

    edge_index = np.vstack([src, dst])
    return torch.tensor(edge_index, dtype=torch.long)


def _make_client_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    amount_col = _get_amount_col(df)

    if "client_uid" not in df.columns:
        raise click.ClickException("Brakuje kolumny client_uid. Uruchom preprocess.")

    agg_spec: dict[str, Any] = {
        "avg_amt": (amount_col, "mean"),
        "std_amt": (amount_col, _safe_std),
        "max_amt": (amount_col, "max"),
        "n_transactions": (TRANSACTION_ID_COL, "count"),
    }

    if "D1" in df.columns:
        agg_spec["avg_D1"] = ("D1", "mean")

    if "card6_bin" in df.columns:
        agg_spec["card6_bin"] = ("card6_bin", "first")

    card4_one_hot_cols = [
        col for col in df.columns
        if col.startswith("card4_") and pd.api.types.is_numeric_dtype(df[col])
    ]

    product_one_hot_cols = [
        col for col in df.columns
        if col.startswith("ProductCD_") and pd.api.types.is_numeric_dtype(df[col])
    ]

    for col in card4_one_hot_cols + product_one_hot_cols:
        agg_spec[col] = (col, "mean")

    client_features = df.groupby("client_uid", sort=True).agg(**agg_spec)

    if LABEL_COL in df.columns:
        client_labels = df.groupby("client_uid", sort=True)[LABEL_COL].max().astype("int64")
    else:
        client_labels = pd.Series(
            data=np.zeros(len(client_features), dtype=np.int64),
            index=client_features.index,
        )

    client_features = client_features.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return client_features, client_labels


def _make_device_features(df: pd.DataFrame) -> pd.DataFrame:
    amount_col = _get_amount_col(df)

    if "device_id" not in df.columns:
        return pd.DataFrame(
            columns=["n_unique_clients", "n_transactions", "avg_amt"],
            dtype=float,
        )

    device_df = df.copy()

    if "DeviceInfo" in device_df.columns:
        device_df = device_df[
            device_df["DeviceInfo"].notna()
            & (device_df["DeviceInfo"].astype(str) != "unknown")
        ]

    device_df = device_df[
        device_df["device_id"].notna()
        & (device_df["device_id"].astype(str) != "unknown")
        & (device_df["device_id"].astype(str) != "unknown_unknown")
    ]

    if device_df.empty:
        return pd.DataFrame(
            columns=["n_unique_clients", "n_transactions", "avg_amt"],
            dtype=float,
        )

    device_features = device_df.groupby("device_id", sort=True).agg(
        n_unique_clients=("client_uid", "nunique"),
        n_transactions=(TRANSACTION_ID_COL, "count"),
        avg_amt=(amount_col, "mean"),
    )

    device_features = device_features.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return device_features


def _make_email_features(
    df: pd.DataFrame,
    include_label_features: bool,
) -> pd.DataFrame:
    amount_col = _get_amount_col(df)

    if "P_emaildomain" not in df.columns:
        return pd.DataFrame(
            columns=["n_unique_clients", "n_transactions", "avg_amt"],
            dtype=float,
        )

    email_df = df.copy()
    email_df["email_id"] = _clean_string_id(email_df["P_emaildomain"])

    agg_spec: dict[str, Any] = {
        "n_unique_clients": ("client_uid", "nunique"),
        "n_transactions": (TRANSACTION_ID_COL, "count"),
        "avg_amt": (amount_col, "mean"),
    }

    if include_label_features and LABEL_COL in email_df.columns:
        agg_spec["fraud_rate"] = (LABEL_COL, "mean")

    email_features = email_df.groupby("email_id", sort=True).agg(**agg_spec)
    email_features = email_features.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return email_features


def _make_current_client_mask(
    torch: Any,
    snapshot_df: pd.DataFrame,
    client_mapping: dict[str, int],
    current_split_name: str,
):
    current_clients = (
        snapshot_df.loc[snapshot_df["__split__"] == current_split_name, "client_uid"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    mask = torch.zeros(len(client_mapping), dtype=torch.bool)

    for client_uid in current_clients:
        idx = client_mapping.get(client_uid)
        if idx is not None:
            mask[idx] = True

    return mask


def build_hetero_graph(
    snapshot_df: pd.DataFrame,
    current_split_name: str,
    include_label_features: bool,
):
    torch, HeteroData = _require_pyg()

    snapshot_df = snapshot_df.copy()

    if "client_uid" not in snapshot_df.columns:
        raise click.ClickException("Brakuje client_uid w danych preprocessed.")

    snapshot_df["client_uid"] = _clean_string_id(snapshot_df["client_uid"])

    if "device_id" in snapshot_df.columns:
        snapshot_df["device_id"] = _clean_string_id(snapshot_df["device_id"])

    if "P_emaildomain" in snapshot_df.columns:
        snapshot_df["email_id"] = _clean_string_id(snapshot_df["P_emaildomain"])
    else:
        snapshot_df["email_id"] = "unknown"

    client_features, client_labels = _make_client_features(snapshot_df)
    device_features = _make_device_features(snapshot_df)
    email_features = _make_email_features(
        snapshot_df,
        include_label_features=include_label_features,
    )

    client_mapping = {client_uid: idx for idx, client_uid in enumerate(client_features.index.astype(str))}
    device_mapping = {device_id: idx for idx, device_id in enumerate(device_features.index.astype(str))}
    email_mapping = {email_id: idx for idx, email_id in enumerate(email_features.index.astype(str))}

    data = HeteroData()

    data["client"].x = _tensor_from_frame(torch, client_features)
    data["client"].y = torch.tensor(client_labels.to_numpy(dtype=np.int64), dtype=torch.long)
    data["client"].current_mask = _make_current_client_mask(
        torch=torch,
        snapshot_df=snapshot_df,
        client_mapping=client_mapping,
        current_split_name=current_split_name,
    )

    data["device"].x = _tensor_from_frame(torch, device_features)
    data["email"].x = _tensor_from_frame(torch, email_features)

    device_edges_df = pd.DataFrame(columns=["client_uid", "device_id"])
    if "device_id" in snapshot_df.columns:
        device_edges_df = snapshot_df.copy()

        if "DeviceInfo" in device_edges_df.columns:
            device_edges_df = device_edges_df[
                device_edges_df["DeviceInfo"].notna()
                & (device_edges_df["DeviceInfo"].astype(str) != "unknown")
            ]

        device_edges_df = (
            device_edges_df[
                device_edges_df["device_id"].notna()
                & (device_edges_df["device_id"].astype(str) != "unknown")
                & (device_edges_df["device_id"].astype(str) != "unknown_unknown")
            ][["client_uid", "device_id"]]
            .drop_duplicates()
        )

    email_edges_df = (
        snapshot_df[["client_uid", "email_id"]]
        .dropna()
        .drop_duplicates()
    )

    client_device_edge_index = _build_edge_index(
        torch=torch,
        edges_df=device_edges_df,
        src_col="client_uid",
        dst_col="device_id",
        src_mapping=client_mapping,
        dst_mapping=device_mapping,
    )

    client_email_edge_index = _build_edge_index(
        torch=torch,
        edges_df=email_edges_df,
        src_col="client_uid",
        dst_col="email_id",
        src_mapping=client_mapping,
        dst_mapping=email_mapping,
    )

    data["client", "used", "device"].edge_index = client_device_edge_index
    data["device", "rev_used", "client"].edge_index = client_device_edge_index.flip(0)

    data["client", "used", "email"].edge_index = client_email_edge_index
    data["email", "rev_used", "client"].edge_index = client_email_edge_index.flip(0)

    metadata = {
        "current_split_name": current_split_name,
        "include_label_features": include_label_features,
        "num_rows": int(len(snapshot_df)),
        "num_clients": int(data["client"].num_nodes),
        "num_devices": int(data["device"].num_nodes),
        "num_emails": int(data["email"].num_nodes),
        "num_client_device_edges": int(client_device_edge_index.shape[1]),
        "num_client_email_edges": int(client_email_edge_index.shape[1]),
        "client_feature_columns": client_features.columns.tolist(),
        "device_feature_columns": device_features.columns.tolist(),
        "email_feature_columns": email_features.columns.tolist(),
        "client_mapping": client_mapping,
        "device_mapping": device_mapping,
        "email_mapping": email_mapping,
    }

    return data, metadata


@click.command("build-graphs-ieeecis")
@click.option(
    "--input-dir",
    "-i",
    type=click.Path(path_type=Path),
    default=Path("data") / "ieeecis" / "preprocessed",
    show_default=True,
    help="Folder z CSV po preprocessingu.",
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(path_type=Path),
    default=Path("data") / "ieeecis" / "graphs",
    show_default=True,
    help="Folder wyjściowy na grafy PyG.",
)
@click.option(
    "--include-label-features",
    is_flag=True,
    help=(
        "Dodaj label-derived features, np. fraud_rate dla email. "
        "Domyślnie wyłączone, żeby ograniczyć ryzyko leakage."
    ),
)
@click.option(
    "--force",
    is_flag=True,
    help="Nadpisz istniejące grafy.",
)
def build_graphs_ieeecis(
    input_dir: Path,
    output_dir: Path,
    include_label_features: bool,
    force: bool,
) -> None:
    """
    Zbuduj heterogeniczne grafy PyTorch Geometric dla IEEE-CIS.

    Snapshoty:
    - q1_q2_static_train: Q1+Q2
    - q3_pyclad_task1: Q1+Q2+Q3
    - q4_pyclad_task2: Q1+Q2+Q3+Q4
    - test_eval: Q1+Q2+Q3+Q4+test, z current_mask na klientach z testu
    """
    torch, _ = _require_pyg()

    if output_dir.exists() and any(output_dir.iterdir()) and not force:
        raise click.ClickException(
            f"Folder {output_dir} już istnieje i nie jest pusty. "
            "Użyj --force, żeby nadpisać."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    click.secho("Wczytuję dane preprocessed...", fg="cyan")

    q1_q2_df = _read_preprocessed_split(input_dir, STATIC_SPLIT)
    q3_df = _read_preprocessed_split(input_dir, TASK1_SPLIT)
    q4_df = _read_preprocessed_split(input_dir, TASK2_SPLIT)
    test_df = _read_preprocessed_split(input_dir, TEST_SPLIT)

    snapshots: dict[str, tuple[pd.DataFrame, str]] = {
        "q1_q2_static_train": (
            q1_q2_df,
            STATIC_SPLIT,
        ),
        "q3_pyclad_task1": (
            pd.concat([q1_q2_df, q3_df], ignore_index=True),
            TASK1_SPLIT,
        ),
        "q4_pyclad_task2": (
            pd.concat([q1_q2_df, q3_df, q4_df], ignore_index=True),
            TASK2_SPLIT,
        ),
        "test_eval": (
            pd.concat([q1_q2_df, q3_df, q4_df, test_df], ignore_index=True),
            TEST_SPLIT,
        ),
    }

    all_metadata = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "strategy": "heterogeneous_multigraph",
        "node_types": ["client", "device", "email"],
        "edge_types": [
            ["client", "used", "device"],
            ["device", "rev_used", "client"],
            ["client", "used", "email"],
            ["email", "rev_used", "client"],
        ],
        "include_label_features": include_label_features,
        "snapshots": {},
    }

    click.secho("Buduję grafy PyG...", fg="cyan")

    for graph_name, (snapshot_df, current_split_name) in snapshots.items():
        click.echo(f"- {graph_name}")

        graph, metadata = build_hetero_graph(
            snapshot_df=snapshot_df,
            current_split_name=current_split_name,
            include_label_features=include_label_features,
        )

        graph_path = output_dir / f"{graph_name}.pt"
        metadata_path = output_dir / f"{graph_name}_metadata.json"

        torch.save(graph, graph_path)

        metadata_to_save = metadata.copy()
        metadata_to_save["graph_path"] = str(graph_path)

        metadata_path.write_text(
            json.dumps(metadata_to_save, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        all_metadata["snapshots"][graph_name] = {
            "graph_path": str(graph_path),
            "metadata_path": str(metadata_path),
            "num_rows": metadata["num_rows"],
            "num_clients": metadata["num_clients"],
            "num_devices": metadata["num_devices"],
            "num_emails": metadata["num_emails"],
            "num_client_device_edges": metadata["num_client_device_edges"],
            "num_client_email_edges": metadata["num_client_email_edges"],
            "current_split_name": metadata["current_split_name"],
        }

    all_metadata_path = output_dir / "graphs_metadata.json"
    all_metadata_path.write_text(
        json.dumps(all_metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    click.secho("Gotowe.", fg="green")
    click.echo(f"Folder grafów: {output_dir}")
    click.echo(f"Metadata: {all_metadata_path}")

    click.echo("")
    click.secho("Podsumowanie:", fg="green")

    for graph_name, info in all_metadata["snapshots"].items():
        click.echo(
            f"- {graph_name}: "
            f"clients={info['num_clients']}, "
            f"devices={info['num_devices']}, "
            f"emails={info['num_emails']}, "
            f"client-device edges={info['num_client_device_edges']}, "
            f"client-email edges={info['num_client_email_edges']}"
        )
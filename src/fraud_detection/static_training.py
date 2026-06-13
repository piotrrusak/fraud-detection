from __future__ import annotations
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from pathlib import Path
import json
import pickle
from typing import Any

import click
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


STATIC_GRAPH = "q1_q2_static_train"
DEFAULT_EVAL_GRAPH = "q3_pyclad_task1"

CLIENT_NODE_TYPE = "client"


def _require_backend() -> tuple[Any, dict[str, Any]]:
    try:
        import torch
    except ImportError as exc:
        raise click.ClickException(
            "Brakuje zależności torch.\n"
            "Zainstaluj np.: pdm add torch torch-geometric"
        ) from exc

    try:
        from pygod.detector import GAE, DOMINANT, CoLA
    except ImportError as exc:
        raise click.ClickException(
            "Brakuje zależności pygod.\n"
            "Zainstaluj np.: pdm add pygod"
        ) from exc

    return torch, {"GAE": GAE, "DOMINANT": DOMINANT, "CoLA": CoLA}


def _load_graph(torch: Any, graphs_dir: Path, name: str):
    path = graphs_dir / f"{name}.pt"
    if not path.exists():
        raise click.ClickException(f"Nie znaleziono grafu: {path}")

    # PyG HeteroData is not a plain state-dict; torch>=2.6 defaults weights_only=True
    # which would refuse to unpickle it.
    return torch.load(path, weights_only=False)


def _max_feature_dim(data) -> int:
    return max(int(data[ntype].x.shape[1]) for ntype in data.node_types)


def _pad_x(torch: Any, x, target_dim: int):
    current = int(x.shape[1])

    if current == target_dim:
        return x
    if current > target_dim:
        return x[:, :target_dim]

    pad = torch.zeros((x.shape[0], target_dim - current), dtype=x.dtype)
    return torch.cat([x, pad], dim=1)


def _hetero_to_homo(torch: Any, data, target_dim: int, num_types: int):
    data = data.clone()

    # All node types must share one feature width before they can be stacked
    # into a single homogeneous feature matrix.
    for ntype in data.node_types:
        data[ntype].x = _pad_x(torch, data[ntype].x, target_dim)

    homo = data.to_homogeneous(node_attrs=["x"], add_node_type=True, add_edge_type=True)

    node_type = homo.node_type
    one_hot = torch.zeros((node_type.shape[0], num_types), dtype=homo.x.dtype)
    one_hot[torch.arange(node_type.shape[0]), node_type] = 1.0
    homo.x = torch.cat([homo.x, one_hot], dim=1)

    return homo, node_type


def _client_arrays(torch: Any, data, homo_node_type, node_type_order: list[str]):
    client_type_id = node_type_order.index(CLIENT_NODE_TYPE)
    client_mask = (homo_node_type == client_type_id).detach().cpu().numpy()

    y = data[CLIENT_NODE_TYPE].y.detach().cpu().numpy().astype(int)

    current_mask = getattr(data[CLIENT_NODE_TYPE], "current_mask", None)
    if current_mask is not None:
        current_mask = current_mask.detach().cpu().numpy().astype(bool)

    return client_mask, y, current_mask


def _to_numpy(torch: Any, array) -> np.ndarray:
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def _metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    n = int(len(y_true))
    n_fraud = int(y_true.sum())

    result: dict[str, Any] = {
        "n_nodes": n,
        "n_fraud": n_fraud,
        "fraud_rate": float(n_fraud / n) if n else 0.0,
    }

    if n == 0 or n_fraud == 0 or n_fraud == n:
        result.update(
            roc_auc=None,
            auc_pr=None,
            f1=None,
            threshold=None,
            confusion_matrix=None,
            note="Tylko jedna klasa w tym podzbiorze — metryki niedostępne.",
        )
        return result

    # Threshold so that the top fraud_rate fraction of nodes is flagged anomalous,
    # mirroring the real prevalence instead of an arbitrary 0.5 cut.
    fraud_rate = n_fraud / n
    threshold = float(np.quantile(scores, 1.0 - fraud_rate))
    y_pred = (scores >= threshold).astype(int)

    result.update(
    roc_auc=float(roc_auc_score(y_true, scores)),
    auc_pr=float(average_precision_score(y_true, scores)),
    precision=float(precision_score(y_true, y_pred, zero_division=0)),
    recall=float(recall_score(y_true, y_pred, zero_division=0)),
    f1=float(f1_score(y_true, y_pred, zero_division=0)),
    threshold=threshold,
    confusion_matrix=confusion_matrix(y_true, y_pred).tolist(),
)
    return result


def _selection_score(model_result: dict[str, Any]) -> tuple[float, str]:
    new_clients = model_result.get("eval_new_clients") or {}
    if new_clients.get("auc_pr") is not None:
        return new_clients["auc_pr"], "eval_new_clients_auc_pr"

    train = model_result.get("train") or {}
    if train.get("auc_pr") is not None:
        return train["auc_pr"], "train_auc_pr"

    return -1.0, "unavailable"


def _load_client_uids(graphs_dir: Path, n_clients: int) -> list[str | None] | None:
    meta_path = graphs_dir / f"{STATIC_GRAPH}_metadata.json"
    if not meta_path.exists():
        return None

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mapping = meta.get("client_mapping")
    if not mapping:
        return None

    inverse = {int(idx): uid for uid, idx in mapping.items()}
    return [inverse.get(i) for i in range(n_clients)]


@click.command("train-static-ieeecis")
@click.option(
    "--input-dir",
    "-i",
    type=click.Path(path_type=Path),
    default=Path("data") / "ieeecis" / "graphs",
    show_default=True,
    help="Folder z grafami PyG z komendy build-graphs-ieeecis.",
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(path_type=Path),
    default=Path("data") / "ieeecis" / "static_models",
    show_default=True,
    help="Folder wyjściowy na modele i metryki.",
)
@click.option(
    "--eval-graph",
    default=DEFAULT_EVAL_GRAPH,
    show_default=True,
    help="Graf do selekcji modelu na nowych klientach (current_mask).",
)
@click.option("--hid-dim", type=int, default=64, show_default=True)
@click.option("--num-layers", type=int, default=4, show_default=True)
@click.option("--epoch", type=int, default=100, show_default=True)
@click.option("--lr", type=float, default=0.005, show_default=True)
@click.option("--force", is_flag=True, help="Nadpisz istniejące wyniki.")
def train_static_ieeecis(
    input_dir: Path,
    output_dir: Path,
    eval_graph: str,
    hid_dim: int,
    num_layers: int,
    epoch: int,
    lr: float,
    force: bool,
) -> None:
    """
    Faza statyczna PyGOD: trening GAE, DOMINANT i CoLA na q1_q2_static_train,
    porównanie metryk i wybór najlepszego modelu do uczenia ciągłego.
    """
    torch, detector_classes = _require_backend()

    if output_dir.exists() and any(output_dir.iterdir()) and not force:
        raise click.ClickException(
            f"Folder {output_dir} już istnieje i nie jest pusty. "
            "Użyj --force, żeby nadpisać."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    click.secho("Wczytuję graf treningowy...", fg="cyan")
    train_graph = _load_graph(torch, input_dir, STATIC_GRAPH)

    node_type_order = list(train_graph.node_types)
    num_types = len(node_type_order)

    eval_graph_data = None
    try:
        eval_graph_data = _load_graph(torch, input_dir, eval_graph)
    except click.ClickException:
        click.secho(
            f"Brak grafu ewaluacyjnego '{eval_graph}'. "
            "Selekcja modelu odbędzie się na grafie treningowym.",
            fg="yellow",
        )

    target_dim = _max_feature_dim(train_graph)
    if eval_graph_data is not None:
        target_dim = max(target_dim, _max_feature_dim(eval_graph_data))

    train_homo, train_node_type = _hetero_to_homo(torch, train_graph, target_dim, num_types)
    train_client_mask, train_y, _ = _client_arrays(
        torch, train_graph, train_node_type, node_type_order
    )

    eval_homo = None
    eval_y = None
    eval_client_mask = None
    eval_current = None
    if eval_graph_data is not None:
        eval_homo, eval_node_type = _hetero_to_homo(
            torch, eval_graph_data, target_dim, num_types
        )
        eval_client_mask, eval_y, eval_current = _client_arrays(
            torch, eval_graph_data, eval_node_type, node_type_order
        )

    gpu = 0 if torch.cuda.is_available() else -1

    config = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "train_graph": STATIC_GRAPH,
        "eval_graph": eval_graph if eval_graph_data is not None else None,
        "homogeneous_feature_dim": int(train_homo.x.shape[1]),
        "node_type_order": node_type_order,
        "hyperparams": {
            "hid_dim": hid_dim,
            "num_layers": num_layers,
            "epoch": epoch,
            "lr": lr,
        },
    }

    results: dict[str, Any] = {}
    fitted: dict[str, Any] = {}

    for name, detector_cls in detector_classes.items():
        click.secho(f"Trenuję {name}...", fg="cyan")

        model = detector_cls(
            hid_dim=hid_dim,
            num_layers=num_layers,
            epoch=epoch,
            lr=lr,
            gpu=gpu,
        )
        model.fit(train_homo)
        fitted[name] = model

        train_scores = _to_numpy(torch, model.decision_score_)[train_client_mask]
        model_result: dict[str, Any] = {"train": _metrics(train_y, train_scores)}

        if eval_homo is not None:
            try:
                eval_scores_all = model.predict(
                    eval_homo, return_pred=False, return_score=True
                )
                eval_scores = _to_numpy(torch, eval_scores_all)[eval_client_mask]

                model_result["eval_all_clients"] = _metrics(eval_y, eval_scores)

                if eval_current is not None and eval_current.any():
                    model_result["eval_new_clients"] = _metrics(
                        eval_y[eval_current], eval_scores[eval_current]
                    )
            except Exception as exc:  # predict() API varies across pygod versions
                click.secho(
                    f"Nie udało się policzyć metryk ewaluacyjnych dla {name}: {exc}",
                    fg="yellow",
                )

        score, basis = _selection_score(model_result)
        model_result["selection_score"] = score
        model_result["selection_basis"] = basis
        results[name] = model_result

        train_metrics = model_result["train"]
        click.echo(
            f"  train: AUC-PR={train_metrics['auc_pr']:.4f}, "
            f"AUC-ROC={train_metrics['roc_auc']:.4f}, "
            f"precision={train_metrics['precision']:.4f}, "
            f"recall={train_metrics['recall']:.4f}, "
            f"F1={train_metrics['f1']:.4f}"
        )

    best_model = max(results, key=lambda n: results[n]["selection_score"])
    click.secho(
        f"Najlepszy model: {best_model} "
        f"(podstawa selekcji: {results[best_model]['selection_basis']}, "
        f"score={results[best_model]['selection_score']:.4f})",
        fg="green",
    )

    metrics_path = output_dir / "static_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {"config": config, "best_model": best_model, "results": results},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    best_meta_path = output_dir / "best_model_meta.json"
    best_meta_path.write_text(
        json.dumps(
            {
                "best_model": best_model,
                "homogeneous_feature_dim": int(train_homo.x.shape[1]),
                "node_type_order": node_type_order,
                "target_feature_dim": int(target_dim),
                "num_node_types": num_types,
                "hyperparams": config["hyperparams"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    model_path = output_dir / "best_model.pkl"
    try:
        with model_path.open("wb") as handle:
            pickle.dump(fitted[best_model], handle)
    except Exception as exc:
        click.secho(
            f"Nie udało się zapisać modelu przez pickle: {exc}. "
            "Metryki zostały zapisane.",
            fg="yellow",
        )
        model_path = None

    client_uids = _load_client_uids(input_dir, len(train_y))
    best_train_scores = _to_numpy(torch, fitted[best_model].decision_score_)[train_client_mask]
    scores_df = pd.DataFrame(
        {
            "client_uid": client_uids if client_uids is not None else range(len(train_y)),
            "label": train_y,
            "anomaly_score": best_train_scores,
        }
    )
    scores_path = output_dir / f"{best_model}_train_client_scores.csv"
    scores_df.to_csv(scores_path, index=False)

    click.secho("Gotowe.", fg="green")
    click.echo(f"Metryki:  {metrics_path}")
    click.echo(f"Meta:     {best_meta_path}")
    if model_path is not None:
        click.echo(f"Model:    {model_path}")
    click.echo(f"Scores:   {scores_path}")

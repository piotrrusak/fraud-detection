"""Etap 4: uczenie ciągłe wykonane w pyCLAD.

Architektura integracji:
- pyCLAD orkiestruje przebieg (ConceptIncrementalScenario), strategie
  (Naive/Cumulative/ReplayEnhanced + własne EWC w interfejsie pyCLAD)
  oraz ewaluację (ConceptMetricCallback: macierz metryk, ContinualAverage,
  BackwardTransfer, ForwardTransfer).
- Nasz wkład to adapter modelu (GraphGAEModel, podklasa pyclad Model),
  zgodnie z dokumentacją pyCLAD, która dopuszcza modele PyTorch z dowolnie
  złożonym fit().
- Dane konceptu przepływające przez pyCLAD to tablica numpy (n, 2):
  [ordynał snapshotu, indeks węzła klienta w homogenicznym grafie tego
  snapshotu]. Dzięki temu replay buffer pyCLADa buforuje i odtwarza
  KONKRETNYCH klientów (ich podgrafy), a konkatenacja bufora z nowym
  konceptem ma naturalną interpretację grafową.
- Każdy koncept wskazuje na własny snapshot (q1q2 / q3 / q4 / test_eval),
  więc cechy węzłów pochodzą wyłącznie z okresu do końca danego konceptu —
  bez przecieku przyszłych agregatów.
"""

from __future__ import annotations

from pathlib import Path
import json
from typing import Any

import click
import numpy as np

PRETRAIN_CONCEPT = "q1_q2"

SNAPSHOT_FILES = {
    "q1_q2": "q1_q2_static_train",
    "q3": "q3_pyclad_task1",
    "q4": "q4_pyclad_task2",
    "test": "test_eval",
}

TRAIN_VARIANTS = {
    "q3q4": ["q1_q2", "q3", "q4"],
    "q3_only": ["q1_q2", "q3"],
}

# Both requested evaluation flavours live in one list: the train concepts
# themselves (eval "na zbiorze treningowym" + forgetting probe) and the
# held-out ones (Q4 in q3_only, test always).
TEST_CONCEPTS = ["q1_q2", "q3", "q4", "test"]

CLIENT_NODE_TYPE = "client"


def _require_backend() -> dict[str, Any]:
    try:
        import torch
        import torch.nn.functional as F
        from torch_geometric.nn import GCNConv
        from torch_geometric.utils import k_hop_subgraph, negative_sampling
    except ImportError as exc:
        raise click.ClickException(
            "Brakuje torch / torch-geometric (sekcja 3 WINDOWS_SETUP.md)."
        ) from exc

    try:
        from pyclad.callbacks.evaluation.concept_metric_evaluation import ConceptMetricCallback
        from pyclad.callbacks.evaluation.time_evaluation import TimeEvaluationCallback
        from pyclad.data.concept import Concept
        from pyclad.data.datasets.concepts_dataset import ConceptsDataset
        from pyclad.metrics.base.base_metric import BaseMetric
        from pyclad.metrics.base.roc_auc import RocAuc
        from pyclad.metrics.continual.average_continual import ContinualAverage
        from pyclad.metrics.continual.backward_transfer import BackwardTransfer
        from pyclad.metrics.continual.forward_transfer import ForwardTransfer
        from pyclad.models.model import Model
        from pyclad.output.json_writer import JsonOutputWriter
        from pyclad.scenarios.concept_incremental import ConceptIncrementalScenario
        from pyclad.strategies.baselines.cumulative import CumulativeStrategy
        from pyclad.strategies.baselines.naive import NaiveStrategy
        from pyclad.strategies.replay.buffers.adaptive_balanced import AdaptiveBalancedReplayBuffer
        from pyclad.strategies.replay.replay import ReplayEnhancedStrategy
        from pyclad.strategies.replay.selection.random import RandomSelection
        from pyclad.strategies.strategy import ConceptIncrementalStrategy
    except ImportError as exc:
        raise click.ClickException(
            "Brakuje pyclad. Zainstaluj: pdm run python -m pip install pyclad"
        ) from exc

    return dict(
        torch=torch,
        F=F,
        GCNConv=GCNConv,
        k_hop_subgraph=k_hop_subgraph,
        negative_sampling=negative_sampling,
        Concept=Concept,
        ConceptsDataset=ConceptsDataset,
        ConceptIncrementalScenario=ConceptIncrementalScenario,
        ConceptMetricCallback=ConceptMetricCallback,
        TimeEvaluationCallback=TimeEvaluationCallback,
        BaseMetric=BaseMetric,
        RocAuc=RocAuc,
        ContinualAverage=ContinualAverage,
        BackwardTransfer=BackwardTransfer,
        ForwardTransfer=ForwardTransfer,
        Model=Model,
        JsonOutputWriter=JsonOutputWriter,
        NaiveStrategy=NaiveStrategy,
        CumulativeStrategy=CumulativeStrategy,
        ReplayEnhancedStrategy=ReplayEnhancedStrategy,
        AdaptiveBalancedReplayBuffer=AdaptiveBalancedReplayBuffer,
        RandomSelection=RandomSelection,
        ConceptIncrementalStrategy=ConceptIncrementalStrategy,
    )


# ---------------------------------------------------------------------------
# Graph snapshots → homogeneous graphs + concept index arrays.
# ---------------------------------------------------------------------------


def _load_graph(torch: Any, graphs_dir: Path, file_stem: str):
    path = graphs_dir / f"{file_stem}.pt"
    if not path.exists():
        raise click.ClickException(f"Nie znaleziono grafu: {path}")
    return torch.load(path, weights_only=False)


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
    for ntype in data.node_types:
        data[ntype].x = _pad_x(torch, data[ntype].x, target_dim)

    homo = data.to_homogeneous(node_attrs=["x"], add_node_type=True, add_edge_type=True)
    node_type = homo.node_type
    one_hot = torch.zeros((node_type.shape[0], num_types), dtype=homo.x.dtype)
    one_hot[torch.arange(node_type.shape[0]), node_type] = 1.0
    homo.x = torch.cat([homo.x, one_hot], dim=1)
    return homo, node_type


class GraphStore:
    """Trzyma homogeniczne snapshoty; tłumaczy wiersze konceptów pyCLADa
    [ordynał, indeks węzła] na podgrafy i cechy."""

    def __init__(self, backend: dict[str, Any], graphs_dir: Path):
        torch = backend["torch"]
        heteros = {
            name: _load_graph(torch, graphs_dir, stem)
            for name, stem in SNAPSHOT_FILES.items()
        }

        node_type_order = list(heteros[PRETRAIN_CONCEPT].node_types)
        num_types = len(node_type_order)
        target_dim = max(
            max(int(h[nt].x.shape[1]) for nt in h.node_types) for h in heteros.values()
        )

        self.concept_names = list(SNAPSHOT_FILES)
        self.homo: dict[str, Any] = {}
        self.client_idx: dict[str, np.ndarray] = {}
        self.client_y: dict[str, np.ndarray] = {}
        self.current_mask: dict[str, np.ndarray] = {}
        self.in_dim = None

        client_type_id = node_type_order.index(CLIENT_NODE_TYPE)

        for name, hetero in heteros.items():
            homo, node_type = _hetero_to_homo(torch, hetero, target_dim, num_types)
            self.homo[name] = homo
            self.in_dim = int(homo.x.shape[1])

            client_nodes = (
                (node_type == client_type_id).nonzero(as_tuple=True)[0].cpu().numpy()
            )
            self.client_idx[name] = client_nodes
            self.client_y[name] = (
                hetero[CLIENT_NODE_TYPE].y.detach().cpu().numpy().astype(int)
            )

            mask = getattr(hetero[CLIENT_NODE_TYPE], "current_mask", None)
            if mask is not None:
                self.current_mask[name] = mask.detach().cpu().numpy().astype(bool)
            else:
                self.current_mask[name] = np.ones(len(client_nodes), dtype=bool)

    def ordinal(self, concept_name: str) -> int:
        return self.concept_names.index(concept_name)

    def concept_rows_and_labels(self, concept_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Wiersze konceptu = nowi klienci danego snapshotu (current_mask)."""
        mask = self.current_mask[concept_name]
        nodes = self.client_idx[concept_name][mask]
        labels = self.client_y[concept_name][mask]
        rows = np.stack(
            [np.full(len(nodes), self.ordinal(concept_name), dtype=np.int64), nodes],
            axis=1,
        )
        return rows, labels


# ---------------------------------------------------------------------------
# pyCLAD Model adapter: GAE trenowany warm-startem na podgrafach klientów.
# ---------------------------------------------------------------------------


def make_model_class(backend: dict[str, Any]):
    torch = backend["torch"]
    F = backend["F"]
    GCNConv = backend["GCNConv"]
    k_hop_subgraph = backend["k_hop_subgraph"]
    negative_sampling = backend["negative_sampling"]
    PycladModel = backend["Model"]

    class GAEEncoder(torch.nn.Module):
        def __init__(self, in_dim: int, hid_dim: int, num_layers: int):
            super().__init__()
            dims = [in_dim] + [hid_dim] * num_layers
            self.convs = torch.nn.ModuleList(
                GCNConv(dims[i], dims[i + 1]) for i in range(num_layers)
            )

        def forward(self, x, edge_index):
            for i, conv in enumerate(self.convs):
                x = conv(x, edge_index)
                if i < len(self.convs) - 1:
                    x = F.relu(x)
                    x = F.dropout(x, p=0.3, training=self.training)
            return x

    class GraphGAEModel(PycladModel):
        """Adapter pyCLAD: fit() doszkala (warm-start) GAE na podgrafach
        klientów wskazanych w wierszach konceptu; predict() zwraca
        (etykiety, anomaly scores) dla wskazanych klientów."""

        def __init__(
            self,
            store: GraphStore,
            hid_dim: int,
            num_layers: int,
            epochs: int,
            lr: float,
            contamination: float,
            ewc_lambda: float = 0.0,
        ):
            self._store = store
            self._epochs = epochs
            self._lr = lr
            self._contamination = contamination
            self._ewc_lambda = ewc_lambda
            self._fisher: dict[str, Any] = {}
            self._optimal: dict[str, Any] = {}
            self._hid_dim = hid_dim
            self._num_layers = num_layers
            self._net = GAEEncoder(store.in_dim, hid_dim, num_layers)
            self._fit_calls = 0

        # ------------------------------------------------------ pyCLAD API
        def name(self) -> str:
            return "GraphGAE"

        def additional_info(self):
            return {
                "hid_dim": self._hid_dim,
                "num_layers": self._num_layers,
                "epochs_per_fit": self._epochs,
                "lr": self._lr,
                "contamination": self._contamination,
                "ewc_lambda": self._ewc_lambda,
                "fit_calls": self._fit_calls,
            }

        def fit(self, data: np.ndarray):
            self._fit_calls += 1
            groups = list(self._group_rows(data))
            subgraphs = [self._client_subgraph(name, nodes) for name, nodes in groups]

            optimizer = torch.optim.Adam(self._net.parameters(), lr=self._lr)
            self._net.train()

            for _ in range(self._epochs):
                # Interleave concepts within one epoch so the order of
                # snapshots inside a replayed batch does not bias training.
                for sub_x, sub_edge_index in subgraphs:
                    optimizer.zero_grad()
                    z = self._net(sub_x, sub_edge_index)
                    loss = self._recon_loss(z, sub_edge_index)
                    if self._ewc_lambda > 0 and self._fisher:
                        loss = loss + self._ewc_penalty()
                    loss.backward()
                    optimizer.step()

        def predict(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            self._net.eval()
            scores = np.zeros(len(data), dtype=np.float64)

            for name, nodes, positions in self._group_rows(data, with_positions=True):
                homo = self._store.homo[name]
                with torch.no_grad():
                    z = self._net(homo.x, homo.edge_index)
                    node_scores = self._node_scores(z, homo.edge_index)
                scores[positions] = node_scores[nodes].cpu().numpy()

            threshold = np.quantile(scores, 1.0 - self._contamination)
            labels = (scores >= threshold).astype(int)
            return labels, scores

        # ----------------------------------------------------------- EWC
        def consolidate(self, data: np.ndarray, n_passes: int = 5) -> None:
            """Liczy diagonalną informację Fishera na podgrafach konceptu
            i zamraża punkt odniesienia wag (wołane przez EWCStrategy)."""
            groups = list(self._group_rows(data))
            subgraphs = [self._client_subgraph(name, nodes) for name, nodes in groups]

            new_fisher = {
                n: torch.zeros_like(p)
                for n, p in self._net.named_parameters()
                if p.requires_grad
            }
            self._net.eval()
            for _ in range(n_passes):
                for sub_x, sub_edge_index in subgraphs:
                    self._net.zero_grad()
                    z = self._net(sub_x, sub_edge_index)
                    loss = self._recon_loss(z, sub_edge_index)
                    loss.backward()
                    for n, p in self._net.named_parameters():
                        if p.grad is not None:
                            new_fisher[n] += p.grad.data.pow(2)

            denom = max(n_passes * len(subgraphs), 1)
            for n in new_fisher:
                new_fisher[n] /= denom

            if not self._fisher:
                self._fisher = new_fisher
            else:
                for n, v in new_fisher.items():
                    self._fisher[n] = self._fisher[n] + v

            self._optimal = {
                n: p.detach().clone() for n, p in self._net.named_parameters()
            }
            self._net.zero_grad()

        # ------------------------------------------------------- internals
        def _ewc_penalty(self):
            penalty = 0.0
            for n, p in self._net.named_parameters():
                if n in self._fisher:
                    penalty = penalty + (
                        self._fisher[n] * (p - self._optimal[n]).pow(2)
                    ).sum()
            return self._ewc_lambda * penalty

        def _recon_loss(self, z, edge_index):
            pos_logits = (z[edge_index[0]] * z[edge_index[1]]).sum(dim=-1)
            pos_loss = F.binary_cross_entropy_with_logits(
                pos_logits, torch.ones_like(pos_logits)
            )
            neg_edge_index = negative_sampling(
                edge_index, num_nodes=z.size(0), num_neg_samples=edge_index.size(1)
            )
            neg_logits = (z[neg_edge_index[0]] * z[neg_edge_index[1]]).sum(dim=-1)
            neg_loss = F.binary_cross_entropy_with_logits(
                neg_logits, torch.zeros_like(neg_logits)
            )
            return pos_loss + neg_loss

        def _node_scores(self, z, edge_index):
            prob = torch.sigmoid((z[edge_index[0]] * z[edge_index[1]]).sum(dim=-1))
            log_prob = -torch.log(prob.clamp(min=1e-9))
            n = z.size(0)
            sums = torch.zeros(n)
            counts = torch.zeros(n)
            sums.scatter_add_(0, edge_index[0], log_prob)
            counts.scatter_add_(0, edge_index[0], torch.ones_like(log_prob))
            mean = (sums.sum() / counts.sum().clamp(min=1)).item()
            return torch.where(
                counts > 0, sums / counts.clamp(min=1), torch.tensor(mean)
            )

        def _group_rows(self, data: np.ndarray, with_positions: bool = False):
            data = np.asarray(data, dtype=np.int64).reshape(-1, 2)
            for ordinal in np.unique(data[:, 0]):
                name = self._store.concept_names[int(ordinal)]
                positions = np.nonzero(data[:, 0] == ordinal)[0]
                nodes = torch.as_tensor(data[positions, 1], dtype=torch.long)
                if with_positions:
                    yield name, nodes, positions
                else:
                    yield name, nodes

        def _client_subgraph(self, concept_name: str, client_nodes):
            homo = self._store.homo[concept_name]
            subset, sub_edge_index, _, _ = k_hop_subgraph(
                client_nodes,
                num_hops=1,
                edge_index=homo.edge_index,
                relabel_nodes=True,
                num_nodes=homo.x.size(0),
            )
            return homo.x[subset], sub_edge_index

    return GraphGAEModel


# ---------------------------------------------------------------------------
# EWC jako strategia pyCLAD (biblioteka nie zawiera EWC out of the box).
# ---------------------------------------------------------------------------


def make_ewc_strategy_class(backend: dict[str, Any]):
    ConceptIncrementalStrategy = backend["ConceptIncrementalStrategy"]

    class EWCStrategy(ConceptIncrementalStrategy):
        """Elastic Weight Consolidation w interfejsie strategii pyCLAD:
        learn = fit + konsolidacja Fishera; kara EWC działa wewnątrz fit()."""

        def __init__(self, model, fisher_passes: int = 5):
            self._model = model
            self._fisher_passes = fisher_passes

        def learn(self, data: np.ndarray, **kwargs) -> None:
            self._model.fit(data)
            self._model.consolidate(data, n_passes=self._fisher_passes)

        def predict(self, data: np.ndarray, **kwargs):
            return self._model.predict(data)

        def name(self) -> str:
            return "EWC"

        def additional_info(self):
            return {"fisher_passes": self._fisher_passes}

    return EWCStrategy


# ---------------------------------------------------------------------------
# Metryka AUC-PR dla callbacków pyCLAD (RocAuc jest wbudowany, AP nie).
# ---------------------------------------------------------------------------


def make_average_precision_class(backend: dict[str, Any]):
    from sklearn.metrics import average_precision_score

    BaseMetric = backend["BaseMetric"]

    class AveragePrecision(BaseMetric):
        def compute(self, anomaly_scores, y_pred, y_true) -> float:
            return float(average_precision_score(y_true=y_true, y_score=anomaly_scores))

        def name(self) -> str:
            return "AUC-PR"

    return AveragePrecision


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


@click.command("train-continual-pyclad-ieeecis")
@click.option(
    "--variant",
    type=click.Choice(list(TRAIN_VARIANTS)),
    required=True,
    help="q3q4: trening q1_q2→Q3→Q4. q3_only: trening q1_q2→Q3 (Q4 held-out).",
)
@click.option(
    "--input-dir",
    "-i",
    type=click.Path(path_type=Path),
    default=Path("data") / "ieeecis" / "graphs",
    show_default=True,
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(path_type=Path),
    default=Path("data") / "ieeecis" / "continual_pyclad",
    show_default=True,
)
@click.option("--epochs", type=int, default=100, show_default=True, help="Epoki na każdy fit().")
@click.option("--hid-dim", type=int, default=64, show_default=True)
@click.option("--num-layers", type=int, default=2, show_default=True)
@click.option("--lr", type=float, default=0.005, show_default=True)
@click.option("--contamination", type=float, default=0.035, show_default=True)
@click.option("--ewc-lambda", type=float, default=1000.0, show_default=True)
@click.option("--ewc-fisher-passes", type=int, default=5, show_default=True)
@click.option("--replay-buffer-size", type=int, default=4000, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--force", is_flag=True)
def train_continual_pyclad_ieeecis(
    variant: str,
    input_dir: Path,
    output_dir: Path,
    epochs: int,
    hid_dim: int,
    num_layers: int,
    lr: float,
    contamination: float,
    ewc_lambda: float,
    ewc_fisher_passes: int,
    replay_buffer_size: int,
    seed: int,
    force: bool,
) -> None:
    """
    Uczenie ciągłe w pyCLAD: scenariusz concept-incremental nad konceptami
    q1_q2 (pretrain) → Q3 (→ Q4 w wariancie q3q4). Strategie: Naive,
    Cumulative, ReplayEnhanced (pyCLAD) i EWC (własna w interfejsie pyCLAD).
    Ewaluacja po każdym koncepcie na: q1_q2 (proba zapominania), Q3, Q4
    i zbiorze testowym.
    """
    backend = _require_backend()
    torch = backend["torch"]

    run_dir = output_dir / variant
    if run_dir.exists() and any(run_dir.iterdir()) and not force:
        raise click.ClickException(f"Folder {run_dir} już istnieje. Użyj --force.")
    run_dir.mkdir(parents=True, exist_ok=True)

    click.secho("Wczytuję snapshoty i buduję koncepty pyCLAD...", fg="cyan")
    store = GraphStore(backend, input_dir)

    Concept = backend["Concept"]
    ConceptsDataset = backend["ConceptsDataset"]

    def build_concept(name: str) -> Any:
        rows, labels = store.concept_rows_and_labels(name)
        return Concept(name=name, data=rows, labels=labels)

    train_concepts = [build_concept(n) for n in TRAIN_VARIANTS[variant]]
    test_concepts = [build_concept(n) for n in TEST_CONCEPTS]

    for concept in train_concepts:
        click.echo(
            f"- train concept {concept.name}: {len(concept.data)} klientów, "
            f"fraud_rate={concept.labels.mean():.4f}"
        )

    GraphGAEModel = make_model_class(backend)
    EWCStrategy = make_ewc_strategy_class(backend)
    AveragePrecision = make_average_precision_class(backend)

    def fresh_model(ewc: bool = False):
        torch.manual_seed(seed)
        np.random.seed(seed)
        return GraphGAEModel(
            store=store,
            hid_dim=hid_dim,
            num_layers=num_layers,
            epochs=epochs,
            lr=lr,
            contamination=contamination,
            ewc_lambda=ewc_lambda if ewc else 0.0,
        )

    def strategy_runs():
        model = fresh_model()
        yield "naive", model, backend["NaiveStrategy"](model)

        model = fresh_model()
        yield "cumulative", model, backend["CumulativeStrategy"](model)

        model = fresh_model()
        buffer = backend["AdaptiveBalancedReplayBuffer"](
            selection_method=backend["RandomSelection"](),
            max_size=replay_buffer_size,
        )
        yield "replay", model, backend["ReplayEnhancedStrategy"](model, buffer)

        model = fresh_model(ewc=True)
        yield "ewc", model, EWCStrategy(model, fisher_passes=ewc_fisher_passes)

    summary_paths: dict[str, str] = {}

    for label, model, strategy in strategy_runs():
        click.secho(f"\n=== Strategia: {strategy.name()} ===", fg="cyan")

        dataset = ConceptsDataset(
            name=f"ieeecis_{variant}",
            train_concepts=train_concepts,
            test_concepts=test_concepts,
        )
        callbacks = [
            backend["ConceptMetricCallback"](
                base_metric=backend["RocAuc"](),
                metrics=[
                    backend["ContinualAverage"](),
                    backend["BackwardTransfer"](),
                    backend["ForwardTransfer"](),
                ],
            ),
            backend["ConceptMetricCallback"](
                base_metric=AveragePrecision(),
                metrics=[
                    backend["ContinualAverage"](),
                    backend["BackwardTransfer"](),
                    backend["ForwardTransfer"](),
                ],
            ),
            backend["TimeEvaluationCallback"](),
        ]

        scenario = backend["ConceptIncrementalScenario"](
            dataset=dataset, strategy=strategy, callbacks=callbacks
        )
        scenario.run()

        result_path = run_dir / f"{label}_results.json"
        writer = backend["JsonOutputWriter"](result_path)
        writer.write([model, strategy, dataset, *callbacks])
        summary_paths[label] = str(result_path)

        torch.save(model._net.state_dict(), run_dir / f"{label}_final.pt")
        click.secho(f"Wyniki: {result_path}", fg="green")

    manifest = {
        "variant": variant,
        "train_concepts": TRAIN_VARIANTS[variant],
        "test_concepts": TEST_CONCEPTS,
        "hyperparams": {
            "epochs": epochs,
            "hid_dim": hid_dim,
            "num_layers": num_layers,
            "lr": lr,
            "contamination": contamination,
            "ewc_lambda": ewc_lambda,
            "ewc_fisher_passes": ewc_fisher_passes,
            "replay_buffer_size": replay_buffer_size,
            "seed": seed,
        },
        "results": summary_paths,
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    click.secho("\nGotowe.", fg="green")
    click.echo(f"Folder: {run_dir}")

from __future__ import annotations

import hashlib
import math
import os
import random
import shutil
import urllib.request
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
from torch import nn

from .chem import ATOM_CARDINALITIES, random_walk_structural_encoding
from .dataset import collate_dense, collate_sparse, move_batch


BREC_ARCHIVE_URL = (
    "https://raw.githubusercontent.com/GraphPKU/BREC/Release/BREC_data_all.zip"
)
BREC_ARCHIVE_SHA256 = (
    "3a2c8e7ba068f774b1115422d1bc04749432dde9f19631e6625cba142659530f"
)
BREC_V3_SHA256 = (
    "6975d172d27aedcdf4eb2c747450ede7928c111caeb2689fbc67e6b62fbd5562"
)
BREC_V3_SIZE = 166_656_128
BREC_PAIR_COUNT = 400
BREC_RELABEL_COUNT = 32
BREC_GRAPH_COUNT = BREC_PAIR_COUNT * BREC_RELABEL_COUNT * 2 * 2

# These are the official BREC v3 pair ranges. The two difficult regular-graph
# subsets are reported separately, following the reference evaluation code.
BREC_PART_RANGES: Mapping[str, Tuple[int, int]] = OrderedDict(
    (
        ("Basic", (0, 60)),
        ("Regular", (60, 160)),
        ("Extension", (160, 260)),
        ("CFI", (260, 360)),
        ("4-Vertex_Condition", (360, 380)),
        ("Distance_Regular", (380, 400)),
    )
)


@dataclass(frozen=True)
class RPCConfig:
    """Hyperparameters for BREC Reliable Paired Comparisons (RPC)."""

    output_dim: int = 16
    epochs: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 16
    margin: float = 0.0
    loss_threshold: float = 0.2
    t2_threshold: float = 72.34
    comparison_atol: float = 1e-6

    def validate(self) -> None:
        if not 1 <= self.output_dim < BREC_RELABEL_COUNT:
            raise ValueError(
                f"output_dim must be in [1, {BREC_RELABEL_COUNT - 1}]"
            )
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        if self.batch_size < 2 or self.batch_size % 2:
            raise ValueError("batch_size must be a positive even integer")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("invalid optimizer hyperparameters")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_brec_v3(path: str | Path, verify_checksum: bool = True) -> Path:
    """Validate the official fixed-width graph6 array without loading it."""

    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != BREC_V3_SIZE:
        raise ValueError(
            f"Unexpected BREC v3 size for {path}: {path.stat().st_size:,} bytes"
        )
    if verify_checksum and _sha256(path) != BREC_V3_SHA256:
        raise ValueError(f"BREC v3 SHA-256 mismatch: {path}")
    graphs = np.load(path, mmap_mode="r", allow_pickle=False)
    if graphs.shape != (BREC_GRAPH_COUNT,) or graphs.dtype.kind != "S":
        raise ValueError(
            f"Unexpected BREC v3 array: shape={graphs.shape}, dtype={graphs.dtype}"
        )
    return path


def ensure_brec_v3(root: str | Path, verify_checksum: bool = True) -> Path:
    """Download and extract the official BREC v3 array if it is absent."""

    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / "brec_v3.npy"
    if target.exists():
        return validate_brec_v3(target, verify_checksum=verify_checksum)

    archive = root / "BREC_data_all.zip"
    if archive.exists():
        if _sha256(archive) != BREC_ARCHIVE_SHA256:
            raise ValueError(f"BREC archive SHA-256 mismatch: {archive}")
    else:
        temporary_archive = root / "BREC_data_all.zip.download"
        try:
            with urllib.request.urlopen(BREC_ARCHIVE_URL) as response, temporary_archive.open(
                "wb"
            ) as output:
                shutil.copyfileobj(response, output)
            if _sha256(temporary_archive) != BREC_ARCHIVE_SHA256:
                raise ValueError("Downloaded BREC archive failed SHA-256 validation")
            os.replace(temporary_archive, archive)
        finally:
            temporary_archive.unlink(missing_ok=True)

    temporary_target = root / "brec_v3.npy.extracting"
    try:
        with zipfile.ZipFile(archive) as bundle, bundle.open("brec_v3.npy") as source:
            with temporary_target.open("wb") as output:
                shutil.copyfileobj(source, output)
        validate_brec_v3(temporary_target, verify_checksum=verify_checksum)
        os.replace(temporary_target, target)
    finally:
        temporary_target.unlink(missing_ok=True)
    return validate_brec_v3(target, verify_checksum=False)


def load_brec_v3(path: str | Path) -> np.ndarray:
    """Memory-map BREC v3; the 166 MB array stays off the Python heap."""

    path = validate_brec_v3(path, verify_checksum=False)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def category_for_pair(pair_id: int) -> str:
    if not 0 <= pair_id < BREC_PAIR_COUNT:
        raise IndexError(f"BREC pair id out of range: {pair_id}")
    for category, (start, stop) in BREC_PART_RANGES.items():
        if start <= pair_id < stop:
            return category
    raise RuntimeError(f"No category registered for BREC pair {pair_id}")


def select_pair_ids(pairs_per_category: int | None) -> List[int]:
    """Select evenly spaced pairs from every category, or all 400 pairs."""

    if pairs_per_category is None:
        return list(range(BREC_PAIR_COUNT))
    if pairs_per_category < 1:
        raise ValueError("pairs_per_category must be positive or None")
    selected: List[int] = []
    for start, stop in BREC_PART_RANGES.values():
        count = min(pairs_per_category, stop - start)
        selected.extend(
            np.linspace(start, stop - 1, num=count, dtype=np.int64).tolist()
        )
    return selected


def pair_graph_indices(pair_id: int, reliability: bool = False) -> range:
    """Return one 64-graph block (A/B alternating over 32 relabelings)."""

    category_for_pair(pair_id)  # validates the id
    block_id = pair_id + (BREC_PAIR_COUNT if reliability else 0)
    start = block_id * BREC_RELABEL_COUNT * 2
    return range(start, start + BREC_RELABEL_COUNT * 2)


def _directed_edges(graph: nx.Graph) -> np.ndarray:
    undirected = sorted((min(u, v), max(u, v)) for u, v in graph.edges())
    directed = [(u, v) for u, v in undirected for u, v in ((u, v), (v, u))]
    if not directed:
        return np.empty((2, 0), dtype=np.int64)
    return np.asarray(directed, dtype=np.int64).T


def graph6_to_sample(
    encoded_graph: bytes | np.bytes_,
    sample_id: int,
    rwse_steps: int = 20,
    random_group_seed: int | None = None,
) -> Dict[str, np.ndarray | int | float]:
    """Adapt one unlabeled BREC graph to the repository's molecule batches.

    Every node and edge receives the same valid categorical value. When
    ``random_group_seed`` is set, the BREC-only FG-PPGN receives uniformly
    sampled 3--5-node groups. The A/B graphs at a relabeling position share a
    random draw (common random numbers), while different relabelings do not.
    """

    if rwse_steps < 0:
        raise ValueError("rwse_steps cannot be negative")
    graph = nx.from_graph6_bytes(bytes(encoded_graph).rstrip(b"\x00"))
    graph = nx.convert_node_labels_to_integers(graph, ordering="sorted")
    num_nodes = graph.number_of_nodes()
    if num_nodes == 0:
        raise ValueError(f"BREC graph {sample_id} is empty")
    edge_index = _directed_edges(graph)
    rwse = (
        random_walk_structural_encoding(num_nodes, edge_index, rwse_steps).astype(
            np.float32
        )
        if rwse_steps
        else np.empty((num_nodes, 0), dtype=np.float32)
    )
    group_types = np.empty((0,), dtype=np.uint8)
    group_members = np.empty((0,), dtype=np.int16)
    group_member_ptr = np.asarray([0], dtype=np.int64)
    if random_group_seed is not None:
        group_types, group_members, group_member_ptr = random_node_groups(
            num_nodes=num_nodes,
            seed=random_group_seed,
            draw_id=sample_id // 2,
        )
    return {
        "dataset_index": int(sample_id),
        "raw_index": int(sample_id),
        "atoms": np.zeros((num_nodes, len(ATOM_CARDINALITIES)), dtype=np.uint8),
        "edge_index": edge_index,
        "edge_type": np.zeros(edge_index.shape[1], dtype=np.uint8),
        "rwse": rwse,
        "group_type": group_types,
        "group_members": group_members,
        "group_member_ptr": group_member_ptr,
        "label": 0.0,
        "properties": np.zeros(3, dtype=np.float32),
    }


def random_node_groups(
    num_nodes: int,
    seed: int,
    draw_id: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample reproducible BREC-only groups of three, four, or five nodes.

    There are ``ceil(num_nodes / 4)`` independently sampled groups. Nodes do
    not repeat within one group, while separate groups may overlap. Group type
    0/1/2 records group size 3/4/5 for the BREC-only type embedding.
    """

    if num_nodes < 3:
        raise ValueError("Random BREC groups require at least three nodes")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(draw_id)]))
    group_count = max(1, math.ceil(num_nodes / 4))
    maximum_size = min(5, num_nodes)
    pointers = [0]
    members: List[int] = []
    group_types: List[int] = []
    for _ in range(group_count):
        size = int(rng.integers(3, maximum_size + 1))
        selected = np.sort(rng.choice(num_nodes, size=size, replace=False))
        members.extend(int(node) for node in selected)
        pointers.append(len(members))
        group_types.append(size - 3)
    return (
        np.asarray(group_types, dtype=np.uint8),
        np.asarray(members, dtype=np.int16),
        np.asarray(pointers, dtype=np.int64),
    )


def prepare_brec_pair(
    graphs: np.ndarray,
    pair_id: int,
    rwse_steps: int = 20,
    random_group_seed: int | None = None,
) -> Tuple[List[Dict], List[Dict]]:
    """Decode a non-isomorphic pair block and its isomorphic reliability block."""

    if graphs.shape != (BREC_GRAPH_COUNT,):
        raise ValueError(f"Unexpected BREC graph array shape: {graphs.shape}")

    def prepare(indices: range) -> List[Dict]:
        return [
            graph6_to_sample(
                graphs[index],
                index,
                rwse_steps=rwse_steps,
                random_group_seed=random_group_seed,
            )
            for index in indices
        ]

    return prepare(pair_graph_indices(pair_id)), prepare(
        pair_graph_indices(pair_id, reliability=True)
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _chunks(samples: Sequence[Dict], batch_size: int) -> Iterator[Sequence[Dict]]:
    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        if len(chunk) % 2:
            raise ValueError("Every BREC batch must preserve complete A/B pairs")
        yield chunk


def _collate(
    samples: Sequence[Dict], model_name: str, device: torch.device
) -> Dict[str, torch.Tensor]:
    collate = collate_sparse if model_name == "gin_plus_rwse" else collate_dense
    return move_batch(collate(samples), device)


def _model_embeddings(model: nn.Module, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    embeddings = model(batch)
    if embeddings.ndim == 1:
        embeddings = embeddings.unsqueeze(-1)
    if embeddings.ndim != 2:
        raise ValueError(f"Expected graph embeddings [B,D], got {embeddings.shape}")
    return embeddings


def collect_embeddings(
    model: nn.Module,
    samples: Sequence[Dict],
    model_name: str,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    model.eval()
    predictions = []
    with torch.no_grad():
        for chunk in _chunks(samples, batch_size):
            batch = _collate(chunk, model_name, device)
            predictions.append(_model_embeddings(model, batch).detach().cpu())
    return torch.cat(predictions, dim=0)


def hotelling_t2(embeddings: torch.Tensor) -> float:
    """Paired Hotelling T-squared statistic used by the official BREC code."""

    if embeddings.ndim != 2 or embeddings.shape[0] % 2:
        raise ValueError("embeddings must have shape [2 * num_relabels, output_dim]")
    differences = (
        embeddings[0::2].double() - embeddings[1::2].double()
    ).transpose(0, 1)
    mean = differences.mean(dim=1, keepdim=True)
    covariance = torch.cov(differences)
    if covariance.ndim == 0:
        covariance = covariance.reshape(1, 1)
    inverse = torch.linalg.pinv(covariance)
    statistic = mean.transpose(0, 1) @ inverse @ mean
    return float(statistic.squeeze().item())


def train_and_evaluate_pair(
    model: nn.Module,
    model_name: str,
    train_samples: Sequence[Dict],
    reliability_samples: Sequence[Dict],
    device: torch.device,
    config: RPCConfig,
) -> Dict[str, float | int | bool]:
    """Run contrastive training and the two RPC tests for one BREC pair."""

    config.validate()
    expected_samples = BREC_RELABEL_COUNT * 2
    if len(train_samples) != expected_samples or len(reliability_samples) != expected_samples:
        raise ValueError(
            f"RPC expects {expected_samples} train and reliability graphs"
        )
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    loss_function = nn.CosineEmbeddingLoss(margin=config.margin)
    final_loss = math.nan
    epochs_ran = 0

    for epoch in range(config.epochs):
        model.train()
        loss_sum = 0.0
        pair_count = 0
        for chunk in _chunks(train_samples, config.batch_size):
            batch = _collate(chunk, model_name, device)
            optimizer.zero_grad(set_to_none=True)
            embeddings = _model_embeddings(model, batch)
            targets = -torch.ones(
                embeddings.shape[0] // 2,
                dtype=embeddings.dtype,
                device=device,
            )
            loss = loss_function(embeddings[0::2], embeddings[1::2], targets)
            loss.backward()
            optimizer.step()
            current_pairs = embeddings.shape[0] // 2
            loss_sum += float(loss.detach().item()) * current_pairs
            pair_count += current_pairs
        final_loss = loss_sum / pair_count
        epochs_ran = epoch + 1
        if final_loss < config.loss_threshold:
            break
        scheduler.step(final_loss)

    train_embeddings = collect_embeddings(
        model, train_samples, model_name, device, config.batch_size
    )
    reliability_embeddings = collect_embeddings(
        model, reliability_samples, model_name, device, config.batch_size
    )
    train_t2 = hotelling_t2(train_embeddings)
    reliability_t2 = hotelling_t2(reliability_embeddings)
    separated_from_control = not math.isclose(
        train_t2,
        reliability_t2,
        rel_tol=1e-5,
        abs_tol=config.comparison_atol,
    )
    distinguished = train_t2 > config.t2_threshold and separated_from_control
    reliable = reliability_t2 < config.t2_threshold
    return {
        "epochs_ran": epochs_ran,
        "final_loss": final_loss,
        "train_t2": train_t2,
        "reliability_t2": reliability_t2,
        "distinguished": distinguished,
        "reliable": reliable,
        "rpc_success": distinguished and reliable,
    }

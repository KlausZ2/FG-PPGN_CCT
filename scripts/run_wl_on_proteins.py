#!/usr/bin/env python3
"""Run WL kernels on the TUDataset PROTEINS and save results.

Usage examples:
  python3 scripts/run_wl_on_proteins.py --wl 1 --n 200
  python3 scripts/run_wl_on_proteins.py --wl 2 --n 100 --h2 1
  python3 scripts/run_wl_on_proteins.py --wl both --n 200

Notes:
 - Requires PyTorch Geometric: `pip install torch-geometric` (and its deps).
 - Default limits to first 200 graphs to keep runtimes reasonable. Set `--all` to use whole dataset.
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np


def load_wl_utils(path):
    spec = importlib.util.spec_from_file_location("wl_utils", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_adj_list(data):
    # data.edge_index is [2, E]
    edge_index = data.edge_index.numpy()
    n = data.num_nodes
    G = {i: [] for i in range(n)}
    for u, v in edge_index.T:
        u = int(u); v = int(v)
        if v not in G[u]:
            G[u].append(v)
        if u not in G[v]:
            G[v].append(u)
    return G


def compute_kernel_for_graphs(wl_utils, graphs, which='1', h1=3, h2=2):
    # graphs: list of adjacency dicts
    results = {}
    if which in ('1', 'both'):
        phis, hists = wl_utils.wl_1_features_all(graphs, h1)
        n = len(phis)
        K = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(i, n):
                kij = wl_utils.dot_phi(phis[i], phis[j])
                K[i, j] = kij
                K[j, i] = kij
        # normalized
        diag = np.diag(K)
        denom = np.sqrt(np.outer(diag, diag))
        with np.errstate(divide='ignore', invalid='ignore'):
            Knorm = np.where(denom == 0, 0.0, K / denom)
        results['1wl'] = dict(K=K, Knorm=Knorm, phis=phis, hists=hists)

    if which in ('2', 'both'):
        phis, hists = wl_utils.wl_2_features_all(graphs, h2)
        n = len(phis)
        K = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(i, n):
                kij = wl_utils.dot_phi(phis[i], phis[j])
                K[i, j] = kij
                K[j, i] = kij
        diag = np.diag(K)
        denom = np.sqrt(np.outer(diag, diag))
        with np.errstate(divide='ignore', invalid='ignore'):
            Knorm = np.where(denom == 0, 0.0, K / denom)
        results['2wl'] = dict(K=K, Knorm=Knorm, phis=phis, hists=hists)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=200, help='number of graphs to use (default 200)')
    parser.add_argument('--all', action='store_true', help='use all graphs in dataset')
    parser.add_argument('--wl', choices=['1', '2', 'both'], default='1')
    parser.add_argument('--h1', type=int, default=3, help='iterations for 1-WL (default 3)')
    parser.add_argument('--h2', type=int, default=2, help='iterations for 2-WL (default 2)')
    parser.add_argument('--out', type=str, default='results/wl_proteins.npz')
    parser.add_argument('--dataset', type=str, default='PROTEINS', help='TU dataset name')
    parser.add_argument('--balanced', action='store_true', help='sample balanced classes (if multi-class)')
    args = parser.parse_args()

    try:
        from torch_geometric.datasets import TUDataset
    except Exception as e:
        print('Failed to import torch_geometric. Install it first: pip install torch-geometric')
        raise

    ds = TUDataset(root='data/TUDataset', name=args.dataset)
    total = len(ds)
    
    # Get labels
    labels = np.array([ds[i].y.item() for i in range(total)])
    unique_labels = np.unique(labels)
    
    # Determine which indices to use
    if args.balanced and len(unique_labels) > 1:
        # Sample balanced classes
        indices = []
        per_class = args.n // len(unique_labels)
        for label in unique_labels:
            class_indices = np.where(labels == label)[0]
            sampled = np.random.choice(class_indices, size=min(per_class, len(class_indices)), replace=False)
            indices.extend(sampled)
        indices = np.array(indices[:args.n])
        selected_labels = labels[indices]
    else:
        # Use first n graphs
        if args.all:
            n = total
        else:
            n = min(args.n, total)
        indices = np.arange(n)
        selected_labels = labels[:n]
    
    n = len(indices)
    print(f'Loaded {args.dataset} dataset, total graphs={total}, using n={n}')
    print(f'Label distribution: {np.bincount(selected_labels)}')

    graphs = []
    ids = []
    for i in indices:
        data = ds[i]
        G = build_adj_list(data)
        graphs.append(G)
        ids.append(i)

    # load wl utils from tests file
    repo_root = Path(__file__).resolve().parents[1]
    wl_path = repo_root / 'tests' / 'synthetic_wl_tests.py'
    if not wl_path.exists():
        raise FileNotFoundError(f'Expected WL utilities at {wl_path}')
    wl_utils = load_wl_utils(str(wl_path))

    results = compute_kernel_for_graphs(wl_utils, graphs, which=args.wl, h1=args.h1, h2=args.h2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    save_dict = {'ids': np.array(ids), 'labels': selected_labels}
    if '1wl' in results:
        save_dict['K_1wl'] = results['1wl']['K']
        save_dict['Knorm_1wl'] = results['1wl']['Knorm']
    if '2wl' in results:
        save_dict['K_2wl'] = results['2wl']['K']
        save_dict['Knorm_2wl'] = results['2wl']['Knorm']

    np.savez_compressed(str(out_path), **save_dict)
    print('Saved results to', out_path)

    # print brief stats
    if '1wl' in results:
        Kn = results['1wl']['Knorm']
        print('-- 1-WL normalized similarity stats --')
        print('min,mean,max:', float(np.nanmin(Kn)), float(np.nanmean(Kn)), float(np.nanmax(Kn)))
    if '2wl' in results:
        Kn = results['2wl']['Knorm']
        print('-- 2-WL normalized similarity stats --')
        print('min,mean,max:', float(np.nanmin(Kn)), float(np.nanmean(Kn)), float(np.nanmax(Kn)))


if __name__ == '__main__':
    main()

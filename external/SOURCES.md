# External source manifest

The external repositories are preserved as provenance snapshots. The unified
ZINC-250K experiment does not import their legacy training stacks directly; it
adapts the documented architectures to one common data split and evaluator.

| Component | Upstream | Pinned commit | License |
|---|---|---|---|
| Provably Powerful Graph Networks (PyTorch) | https://github.com/hadarser/ProvablyPowerfulGraphNetworks_torch | `4576eff7dc9137c70bdcef724392b82a1642c562` | Apache-2.0 |
| GNN+ / ModernGNN (ICML 2025) | https://github.com/LUOyk1999/GNNPlus | `0e02ad9acc2f1e54b5ad71c051bf5dfb1fcb4f28` | MIT |

Dataset: Chemical VAE ZINC-250K CSV from
https://github.com/the-matter-lab/chemical_vae, MD5
`b59078b2b04c6e9431280e3dc42048d5`.


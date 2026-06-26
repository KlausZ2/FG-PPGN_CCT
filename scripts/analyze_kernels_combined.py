#!/usr/bin/env python3
"""Analyze 1-WL, 2-WL, and combined kernels with covariance matrices."""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def load_results(npz_path):
    data = np.load(npz_path)
    return {key: data[key] for key in data.files}


def normalize_kernel(K):
    """Normalize kernel to unit diagonal."""
    diag = np.diag(K)
    denom = np.sqrt(np.outer(diag, diag))
    with np.errstate(divide='ignore', invalid='ignore'):
        K_norm = np.where(denom == 0, 0.0, K / denom)
    return K_norm


def combine_kernels(K1, K2, w1=0.5, w2=0.5):
    """Combine two kernels with weights and normalize."""
    K_combined = w1 * K1 + w2 * K2
    return normalize_kernel(K_combined)


def compute_class_covariance(K, labels):
    """
    Compute matrix of average kernel values between class pairs.
    Result[i,j] = mean K(g_a, g_b) where g_a in class i, g_b in class j
    """
    unique_labels = np.unique(labels)
    n_classes = len(unique_labels)
    
    cov_matrix = np.zeros((n_classes, n_classes))
    
    for i, label_i in enumerate(unique_labels):
        indices_i = np.where(labels == label_i)[0]
        
        for j, label_j in enumerate(unique_labels):
            indices_j = np.where(labels == label_j)[0]
            
            # Compute mean kernel between class i and class j
            K_subset = K[np.ix_(indices_i, indices_j)]
            cov_matrix[i, j] = np.mean(K_subset)
    
    return cov_matrix, unique_labels.tolist()


def analyze_kernel(K, labels, kernel_name):
    """Compute statistics and covariance matrix."""
    same_sims, diff_sims = [], []
    
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            k_val = K[i, j]
            if labels[i] == labels[j]:
                same_sims.append(k_val)
            else:
                diff_sims.append(k_val)
    
    same_sims = np.array(same_sims) if same_sims else np.array([])
    diff_sims = np.array(diff_sims) if diff_sims else np.array([])
    
    cov_matrix, class_labels = compute_class_covariance(K, labels)
    
    result = {
        'kernel_name': kernel_name,
        'same': {
            'values': same_sims,
            'mean': np.mean(same_sims) if len(same_sims) > 0 else np.nan,
            'count': len(same_sims),
        },
        'diff': {
            'values': diff_sims,
            'mean': np.mean(diff_sims) if len(diff_sims) > 0 else np.nan,
            'count': len(diff_sims),
        },
        'cov_matrix': cov_matrix,
        'class_labels': class_labels,
    }
    return result


def print_result(result):
    print(f"\n{'='*70}")
    print(f"Kernel: {result['kernel_name']}")
    print(f"{'='*70}\n")
    
    print(f"Same-Label Pairs: {result['same']['count']}")
    print(f"  Mean Similarity: {result['same']['mean']:.6f}")
    
    print(f"\nDifferent-Label Pairs: {result['diff']['count']}")
    print(f"  Mean Similarity: {result['diff']['mean']:.6f}")
    
    if len(result['same']['values']) > 0 and len(result['diff']['values']) > 0:
        diff = result['same']['mean'] - result['diff']['mean']
        ratio = result['same']['mean'] / result['diff']['mean']
        print(f"\nComparison:")
        print(f"  Mean Difference: {diff:.6f}")
        print(f"  Mean Ratio: {ratio:.4f}")
        
        from scipy import stats
        t_stat, p_val = stats.ttest_ind(result['same']['values'], result['diff']['values'])
        print(f"  T-test p-value: {p_val:.2e}")
        
        if p_val < 0.05:
            print(f"  ✓ Significant (p < 0.05)")
        else:
            print(f"  ✗ Not significant")
    
    print(f"\nClass Covariance Matrix ({result['kernel_name']}):")
    print(f"  Shape: {result['cov_matrix'].shape}")
    print(f"  Classes: {result['class_labels']}")
    print(f"  Matrix:\n{result['cov_matrix']}")


def plot_covariance_matrices(results):
    """Plot covariance matrices for all kernels."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 4))
    
    if n == 1:
        axes = [axes]
    
    for idx, result in enumerate(results):
        ax = axes[idx]
        
        cov = result['cov_matrix']
        im = ax.imshow(cov, cmap='viridis', aspect='auto')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Mean Kernel Value')
        
        # Labels
        ax.set_xticks(range(len(result['class_labels'])))
        ax.set_yticks(range(len(result['class_labels'])))
        ax.set_xticklabels(result['class_labels'])
        ax.set_yticklabels(result['class_labels'])
        
        ax.set_xlabel('Class', fontsize=10)
        ax.set_ylabel('Class', fontsize=10)
        ax.set_title(f"{result['kernel_name']}\nCovariance Matrix", fontsize=11, fontweight='bold')
        
        # Add text annotations
        for i in range(len(result['class_labels'])):
            for j in range(len(result['class_labels'])):
                text = ax.text(j, i, f'{cov[i, j]:.3f}',
                             ha="center", va="center", color="w", fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    Path('results').mkdir(exist_ok=True)
    plt.savefig('results/wl_covariance_matrices.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Covariance matrices plot saved to results/wl_covariance_matrices.png")
    plt.close()


def main():
    print("Loading IMDB-BINARY WL results...")
    results_data = load_results('results/wl_imdb_both.npz')
    
    labels = results_data['labels']
    print(f"Loaded {len(labels)} graphs, {len(np.unique(labels))} classes")
    print(f"Label distribution: {np.bincount(labels)}")
    
    # Load kernels (not normalized yet)
    K1_raw = results_data['K_1wl']
    K2_raw = results_data['K_2wl']
    
    # Normalize individually
    K1 = normalize_kernel(K1_raw)
    K2 = normalize_kernel(K2_raw)
    
    # Combine with equal weights
    K_combined = combine_kernels(K1, K2, w1=0.5, w2=0.5)
    
    print("\n" + "="*70)
    print("Computing statistics and covariance matrices...")
    print("="*70)
    
    analyses = [
        analyze_kernel(K1, labels, '1-WL'),
        analyze_kernel(K2, labels, '2-WL'),
        analyze_kernel(K_combined, labels, '1-WL + 2-WL (combined)'),
    ]
    
    for result in analyses:
        print_result(result)
    
    # Plot covariance matrices
    print("\n" + "="*70)
    print("Creating visualizations...")
    plot_covariance_matrices(analyses)
    
    print("\n" + "="*70)
    print("✓ Analysis Complete!")
    
    return analyses


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Comprehensive multi-kernel analysis for multiple datasets."""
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
    """Compute matrix of average kernel values between class pairs."""
    unique_labels = np.unique(labels)
    n_classes = len(unique_labels)
    
    cov_matrix = np.zeros((n_classes, n_classes))
    
    for i, label_i in enumerate(unique_labels):
        indices_i = np.where(labels == label_i)[0]
        
        for j, label_j in enumerate(unique_labels):
            indices_j = np.where(labels == label_j)[0]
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
    print(f"\n{'-'*70}")
    print(f"Kernel: {result['kernel_name']}")
    print(f"{'-'*70}")
    
    print(f"Same-Label Pairs: {result['same']['count']}")
    print(f"  Mean Similarity: {result['same']['mean']:.6f}")
    
    print(f"Different-Label Pairs: {result['diff']['count']}")
    print(f"  Mean Similarity: {result['diff']['mean']:.6f}")
    
    if len(result['same']['values']) > 0 and len(result['diff']['values']) > 0:
        diff = result['same']['mean'] - result['diff']['mean']
        ratio = result['same']['mean'] / result['diff']['mean']
        print(f"Mean Difference: {diff:.6f} ({ratio:.4f}x)")
        
        from scipy import stats
        t_stat, p_val = stats.ttest_ind(result['same']['values'], result['diff']['values'])
        
        sig = "YES" if p_val < 0.05 else "NO"
        print(f"Significant (p<0.05): {sig} (p={p_val:.2e})")


def plot_covariance_for_dataset(dataset_results, dataset_name):
    """Plot covariance matrices for a single dataset."""
    n = len(dataset_results)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 4))
    
    if n == 1:
        axes = [axes]
    
    for idx, result in enumerate(dataset_results):
        ax = axes[idx]
        
        cov = result['cov_matrix']
        im = ax.imshow(cov, cmap='viridis', aspect='auto')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Mean K')
        
        ax.set_xticks(range(len(result['class_labels'])))
        ax.set_yticks(range(len(result['class_labels'])))
        ax.set_xticklabels(result['class_labels'])
        ax.set_yticklabels(result['class_labels'])
        
        ax.set_xlabel('Class')
        ax.set_ylabel('Class')
        ax.set_title(f"{result['kernel_name']}", fontsize=11, fontweight='bold')
        
        for i in range(len(result['class_labels'])):
            for j in range(len(result['class_labels'])):
                ax.text(j, i, f'{cov[i, j]:.3f}',
                       ha="center", va="center", color="w", fontsize=9, fontweight='bold')
    
    plt.suptitle(f'{dataset_name} - Covariance Matrices', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    Path('results').mkdir(exist_ok=True)
    filename = f'results/wl_cov_{dataset_name.lower()}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {filename}")
    plt.close()


def main():
    # Analyze two datasets
    datasets = [
        ('results/wl_imdb_both.npz', 'IMDB-BINARY', 2),
        ('results/wl_imdb_multi.npz', 'IMDB-MULTI', 3),
    ]
    
    all_reports = []
    
    for npz_file, ds_name, n_classes in datasets:
        print("\n" + "="*70)
        print(f"DATASET: {ds_name} ({n_classes} classes)")
        print("="*70)
        
        results_data = load_results(npz_file)
        labels = results_data['labels']
        
        print(f"Total graphs: {len(labels)}")
        print(f"Class distribution: {np.bincount(labels)}")
        
        # Load and normalize kernels
        K1 = normalize_kernel(results_data['K_1wl'])
        K2 = normalize_kernel(results_data['K_2wl'])
        K_combined = combine_kernels(K1, K2, w1=0.5, w2=0.5)
        
        # Analyze each kernel
        analyses = [
            analyze_kernel(K1, labels, '1-WL'),
            analyze_kernel(K2, labels, '2-WL'),
            analyze_kernel(K_combined, labels, '1-WL+2-WL'),
        ]
        
        for result in analyses:
            print_result(result)
        
        # Plot covariance
        plot_covariance_for_dataset(analyses, ds_name)
        
        all_reports.append({
            'dataset': ds_name,
            'n_classes': n_classes,
            'analyses': analyses
        })
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print("\nGenerated files:")
    print("  - results/wl_cov_imdb-binary.png")
    print("  - results/wl_cov_imdb-multi.png")
    
    return all_reports


if __name__ == '__main__':
    main()

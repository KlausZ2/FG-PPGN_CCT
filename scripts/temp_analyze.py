#!/usr/bin/env python3
"""Analyze WL kernel similarity vs labels on IMDB-BINARY."""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def load_results(npz_path):
    data = np.load(npz_path)
    return {key: data[key] for key in data.files}


def analyze_kernel(K, labels, kernel_name):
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
        }
    }
    return result


def print_result(result):
    print(f"\n{'='*70}")
    print(f"Analysis: {result['kernel_name']}")
    print(f"{'='*70}\n")
    
    print(f"Same-Label Pairs (y_i = y_j): {result['same']['count']}")
    print(f"  Mean: {result['same']['mean']:.6f}")
    
    print(f"\nDifferent-Label Pairs (y_i != y_j): {result['diff']['count']}")
    print(f"  Mean: {result['diff']['mean']:.6f}")
    
    if len(result['same']['values']) > 0 and len(result['diff']['values']) > 0:
        diff = result['same']['mean'] - result['diff']['mean']
        ratio = result['same']['mean'] / result['diff']['mean']
        print(f"\nComparison:")
        print(f"  Mean Difference: {diff:.6f}")
        print(f"  Mean Ratio: {ratio:.4f}")
        
        from scipy import stats
        t_stat, p_val = stats.ttest_ind(result['same']['values'], result['diff']['values'])
        print(f"  T-test p-value: {p_val:.2e}")
        
        if p_val < 0.001:
            print(f"  ✓ HIGHLY SIGNIFICANT (p < 0.001)")
            print(f"  ✓ Same-label pairs have SIGNIFICANTLY HIGHER similarity!")


def plot_results(results):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6*n, 5))
    if n == 1:
        axes = [axes]
    
    for idx, result in enumerate(results):
        ax = axes[idx]
        
        same_vals = result['same']['values']
        diff_vals = result['diff']['values']
        
        if len(same_vals) > 0:
            ax.hist(same_vals, bins=25, alpha=0.6, label=f"Same ({len(same_vals)})", color='green', density=True)
        if len(diff_vals) > 0:
            ax.hist(diff_vals, bins=25, alpha=0.6, label=f"Diff ({len(diff_vals)})", color='red', density=True)
        
        if len(same_vals) > 0:
            ax.axvline(result['same']['mean'], color='green', linestyle='--', linewidth=2.5,
                      label=f"μ(same)={result['same']['mean']:.3f}")
        if len(diff_vals) > 0:
            ax.axvline(result['diff']['mean'], color='red', linestyle='--', linewidth=2.5,
                      label=f"μ(diff)={result['diff']['mean']:.3f}")
        
        ax.set_xlabel('Kernel Similarity', fontsize=11)
        ax.set_ylabel('Density', fontsize=11)
        ax.set_title(f"{result['kernel_name']} Distribution", fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    Path('results').mkdir(exist_ok=True)
    plt.savefig('results/wl_label_analysis_both.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Plot saved to results/wl_label_analysis_imdb.png")
    plt.close()


def main():
    print("Loading IMDB-BINARY WL results (1-WL and 2-WL)...")
    results = load_results('results/wl_imdb_both.npz')
    
    labels = results['labels']
    print(f"Loaded {len(labels)} graphs, {len(np.unique(labels))} classes")
    print(f"Label distribution: {np.bincount(labels)}")
    
    analyses = []
    
    if 'K_1wl' in results:
        print("\n>>> 1-WL Kernel Analysis <<<")
        analysis = analyze_kernel(results['Knorm_1wl'], labels, '1-WL')
        print_result(analysis)
        analyses.append(analysis)
    
    if 'K_2wl' in results:
        print("\n>>> 2-WL Kernel Analysis <<<")
        analysis = analyze_kernel(results['Knorm_2wl'], labels, '2-WL')
        print_result(analysis)
        analyses.append(analysis)
    
    if analyses:
        plot_results(analyses)
    
    print("\n" + "="*70)
    print("✓ Analysis Complete!")


if __name__ == '__main__':
    main()

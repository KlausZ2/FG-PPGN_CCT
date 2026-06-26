#!/usr/bin/env python3
"""Analyze relationship between WL kernel similarity and graph labels.

This script checks if same-class graphs have higher WL similarity than different-class graphs,
validating whether WL structure captures discriminative information.
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def load_results(npz_path):
    """Load WL kernel results from npz file."""
    data = np.load(npz_path)
    results = {key: data[key] for key in data.files}
    return results


def analyze_kernel_by_labels(K, labels, kernel_name='1-WL'):
    """Analyze kernel values conditioned on label pairs.
    
    Args:
        K: Kernel matrix (n x n)
        labels: Label array (n,)
        kernel_name: Name of kernel for reporting
        
    Returns:
        Dictionary with analysis results
    """
    n = len(labels)
    same_label_similarities = []
    diff_label_similarities = []
    
    # Collect upper triangle to avoid duplicates
    for i in range(n):
        for j in range(i + 1, n):
            k_val = K[i, j]
            if labels[i] == labels[j]:
                same_label_similarities.append(k_val)
            else:
                diff_label_similarities.append(k_val)
    
    same_label_similarities = np.array(same_label_similarities) if same_label_similarities else np.array([])
    diff_label_similarities = np.array(diff_label_similarities) if diff_label_similarities else np.array([])
    
    results = {
        'kernel_name': kernel_name,
        'has_same_label': len(same_label_similarities) > 0,
        'has_diff_label': len(diff_label_similarities) > 0,
        'same_label': {
            'mean': np.mean(same_label_similarities) if len(same_label_similarities) > 0 else np.nan,
            'std': np.std(same_label_similarities) if len(same_label_similarities) > 0 else np.nan,
            'min': np.min(same_label_similarities) if len(same_label_similarities) > 0 else np.nan,
            'max': np.max(same_label_similarities) if len(same_label_similarities) > 0 else np.nan,
            'median': np.median(same_label_similarities) if len(same_label_similarities) > 0 else np.nan,
            'count': len(same_label_similarities),
            'values': same_label_similarities,
        },
        'diff_label': {
            'mean': np.mean(diff_label_similarities) if len(diff_label_similarities) > 0 else np.nan,
            'std': np.std(diff_label_similarities) if len(diff_label_similarities) > 0 else np.nan,
            'min': np.min(diff_label_similarities) if len(diff_label_similarities) > 0 else np.nan,
            'max': np.max(diff_label_similarities) if len(diff_label_similarities) > 0 else np.nan,
            'median': np.median(diff_label_similarities) if len(diff_label_similarities) > 0 else np.nan,
            'count': len(diff_label_similarities),
            'values': diff_label_similarities,
        }
    }
    
    # Calculate mean difference if both exist
    if len(same_label_similarities) > 0 and len(diff_label_similarities) > 0:
        results['mean_difference'] = results['same_label']['mean'] - results['diff_label']['mean']
        results['mean_ratio'] = results['same_label']['mean'] / results['diff_label']['mean']
    else:
        results['mean_difference'] = np.nan
        results['mean_ratio'] = np.nan
    
    return results


def print_analysis(analysis):
    """Print analysis results in a readable format."""
    kernel_name = analysis['kernel_name']
    print(f"\n{'='*70}")
    print(f"Analysis: {kernel_name}")
    print(f"{'='*70}")
    
    same = analysis['same_label']
    diff = analysis['diff_label']
    
    print(f"\n### Same-Label Pairs (y_i = y_j) ###")
    print(f"  Count:  {same['count']}")
    if same['count'] > 0:
        print(f"  Mean:   {same['mean']:.6f}")
        print(f"  Median: {same['median']:.6f}")
        print(f"  Std:    {same['std']:.6f}")
        print(f"  Range:  [{same['min']:.6f}, {same['max']:.6f}]")
    else:
        print(f"  (No same-label pairs)")
    
    print(f"\n### Different-Label Pairs (y_i ≠ y_j) ###")
    print(f"  Count:  {diff['count']}")
    if diff['count'] > 0:
        print(f"  Mean:   {diff['mean']:.6f}")
        print(f"  Median: {diff['median']:.6f}")
        print(f"  Std:    {diff['std']:.6f}")
        print(f"  Range:  [{diff['min']:.6f}, {diff['max']:.6f}]")
    else:
        print(f"  (No different-label pairs)")
    
    if analysis['has_same_label'] and analysis['has_diff_label']:
        print(f"\n### Comparison ###")
        print(f"  Mean Difference (same - diff): {analysis['mean_difference']:.6f}")
        print(f"  Mean Ratio (same / diff):      {analysis['mean_ratio']:.4f}")
        
        # Statistical test (t-test)
        from scipy import stats
        t_stat, p_value = stats.ttest_ind(same['values'], diff['values'])
        print(f"  T-test p-value: {p_value:.2e}")
        if p_value < 0.001:
            print(f"  ✓ Highly significant difference (p < 0.001)")
        elif p_value < 0.05:
            print(f"  ✓ Significant difference (p < 0.05)")
        else:
            print(f"  ✗ No significant difference (p >= 0.05)")
    else:
        if not analysis['has_same_label']:
            print("\n! Warning: No same-label pairs found (all graphs have same label)")
        if not analysis['has_diff_label']:
            print("\n! Warning: No different-label pairs found (dataset is single-class)")


def plot_analysis(analyses, out_path='results/wl_label_analysis.png'):
    """Create visualization comparing same-label and different-label similarities."""
    n_kernels = len(analyses)
    fig, axes = plt.subplots(2, n_kernels, figsize=(6*n_kernels, 10))
    
    if n_kernels == 1:
        axes = axes.reshape(1, -1)
    
    for idx, analysis in enumerate(analyses):
        kernel_name = analysis['kernel_name']
        same_vals = analysis['same_label']['values']
        diff_vals = analysis['diff_label']['values']
        
        # Histogram
        ax = axes[0, idx]
        if len(same_vals) > 0:
            ax.hist(same_vals, bins=30, alpha=0.6, label='Same-label', color='green', density=True)
        if len(diff_vals) > 0:
            ax.hist(diff_vals, bins=30, alpha=0.6, label='Diff-label', color='red', density=True)
        
        if len(same_vals) > 0:
            ax.axvline(analysis['same_label']['mean'], color='green', linestyle='--', linewidth=2, 
                      label=f'Mean (same): {analysis["same_label"]["mean"]:.3f}')
        if len(diff_vals) > 0:
            ax.axvline(analysis['diff_label']['mean'], color='red', linestyle='--', linewidth=2, 
                      label=f'Mean (diff): {analysis["diff_label"]["mean"]:.3f}')
        
        ax.set_xlabel('Kernel Similarity')
        ax.set_ylabel('Density')
        ax.set_title(f'{kernel_name} Kernel Similarity Distribution')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        
        # Box plot
        ax = axes[1, idx]
        data_to_plot = []
        labels_to_plot = []
        
        if len(same_vals) > 0:
            data_to_plot.append(same_vals)
            labels_to_plot.append('Same-label')
        if len(diff_vals) > 0:
            data_to_plot.append(diff_vals)
            labels_to_plot.append('Diff-label')
        
        if data_to_plot:
            bp = ax.boxplot(data_to_plot, labels=labels_to_plot, patch_artist=True)
            colors = ['lightgreen', 'lightcoral']
            for patch, color in zip(bp['boxes'], colors[:len(bp['boxes'])]):
                patch.set_facecolor(color)
        
        ax.set_ylabel('Kernel Similarity')
        ax.set_title(f'{kernel_name} Box Plot Comparison')
        ax.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Plot saved to {out_path}")
    plt.close()


def main():
    # Load WL kernel results
    print("Loading WL kernel results...")
    results_path = Path('results/wl_proteins.npz')
    if not results_path.exists():
        print(f"Error: {results_path} not found. Run run_wl_on_proteins.py first.")
        return
    
    results = load_results(str(results_path))
    ids = results['ids']
    n_graphs = len(ids)
    print(f"Loaded {n_graphs} graph kernels")
    
    # Load labels from results file if available
    if 'labels' in results:
        labels = results['labels']
        print(f"Loaded {len(labels)} labels from results")
    else:
        print("No labels found in results file. Skipping analysis.")
        return
    
    n_classes = len(np.unique(labels))
    print(f"Number of classes: {n_classes}")
    print(f"Label distribution: {np.bincount(labels)}")
    
    # Analyze each kernel
    analyses = []
    
    if 'K_1wl' in results:
        print("\n>>> Analyzing 1-WL normalized kernel <<<")
        K_norm = results['Knorm_1wl']
        analysis = analyze_kernel_by_labels(K_norm, labels, kernel_name='1-WL (normalized)')
        print_analysis(analysis)
        analyses.append(analysis)
    
    if 'K_2wl' in results:
        print("\n>>> Analyzing 2-WL normalized kernel <<<")
        K_norm = results['Knorm_2wl']
        analysis = analyze_kernel_by_labels(K_norm, labels, kernel_name='2-WL (normalized)')
        print_analysis(analysis)
        analyses.append(analysis)
    
    # Create visualizations
    if analyses:
        print("\n>>> Creating visualizations <<<")
        plot_analysis(analyses)
    
    print("\n" + "="*70)
    print("Analysis complete!")


if __name__ == '__main__':
    main()

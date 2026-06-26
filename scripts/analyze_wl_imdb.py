#!/usr/bin/env python3
"""Analyze WL kernel similarity relationship with labels on IMDB-BINARY dataset."""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys


def load_results(npz_path):
    """Load WL kernel results from npz file."""
    data = np.load(npz_path)
    results = {key: data[key] for key in data.files}
    return results


def analyze_kernel_by_labels(K, labels, kernel_name='1-WL'):
    """Analyze kernel values conditioned on label pairs."""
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
    """Print analysis results."""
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
    
    print(f"\n### Different-Label Pairs (y_i != y_j) ###")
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
            print(f"  ✓ HIGHLY SIGNIFICANT (p < 0.001)")
            print(f"  ✓ Same-label pairs have SIGNIFICANTLY HIGHER similarity!")
        elif p_value < 0.05:
            print(f"  ✓ SIGNIFICANT (p < 0.05)")
            print(f"  ✓ Same-label pairs have significantly higher similarity")
        else:
            print(f"  ✗ No significant difference (p >= 0.05)")
    else:
        if not analysis['has_same_label']:
            print("\n! Warning: No same-label pairs found")
        if not analysis['has_diff_label']:
            print("\n! Warning: No different-label pairs found")


def plot_analysis(analyses, out_path='results/wl_label_analysis.png'):
    """Create visualization."""
    n_kernels = len(analyses)
    fig, axes = plt.subplots(2, n_kernels, figsize=(6*n_kernels, 10))
    
    if n_kernels == 1:
        axes = axes.reshape(2, 1)
    
    for idx, analysis in enumerate(analyses):
        kernel_name = analysis['kernel_name']
        same_vals = analysis['same_label']['values']
        diff_vals = analysis['diff_label']['values']
        
        # Histogram
        if n_kernels == 1:
            ax = axes[0]
        else:
            ax = axes[0, idx]
        if len(same_vals) > 0:
            ax.hist(same_vals, bins=30, alpha=0.6, label='Same-label', color='green', density=True)
        if len(diff_vals) > 0:
            ax.hist(diff_vals, bins=30, alpha=0.6, label='Diff-label', color='red', density=True)
        
        if len(same_vals) > 0:
            ax.axvline(analysis['same_label']['mean'], color='green', linestyle='--', linewidth=2.5, 
                      label=f'Mean (same): {analysis["same_label"]["mean"]:.3f}')
        if len(diff_vals) > 0:
            ax.axvline(analysis['diff_label']['mean'], color='red', linestyle='--', linewidth=2.5, 
                      label=f'Mean (diff): {analysis["diff_label"]["mean"]:.3f}')
        
        ax.set_xlabel('Normalized Kernel Similarity', fontsize=11)
        ax.set_ylabel('Density', fontsize=11)
        ax.set_title(f'{kernel_name}\nKernel Similarity Distribution', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9, loc='upper right')
        ax.grid(alpha=0.3)
        
        # Box plot
        if n_kernels == 1:
            ax = axes[1]
        else:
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
            bp = ax.boxplot(data_to_plot, labels=labels_to_plot, patch_artist=True, showmeans=True)
            colors = ['lightgreen', 'lightcoral']
            for patch, color in zip(bp['boxes'], colors[:len(bp['boxes'])]):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            # Style mean marker
            for mean_marker in bp['means']:
                mean_marker.set_marker('D')
                mean_marker.set_markerfacecolor('darkgreen')
                mean_marker.set_markeredgecolor('darkgreen')
        
        ax.set_ylabel('Similarity', fontsize=11)
        ax.set_title(f'{kernel_name}\nBox Plot Comparison', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved to {out_path}")
    plt.close()


def main():
    print("Loading IMDB-BINARY WL kernel results...")
    results_path = Path('results/wl_imdb_binary.npz')
    if not results_path.exists():
        print(f"Error: {results_path} not found")
        return
    
    results = load_results(str(results_path))
    labels = results['labels']
    n_graphs = len(labels)
    
    print(f"Loaded {n_graphs} graphs")
    print(f"Number of classes: {len(np.unique(labels))}")
    print(f"Label distribution: {np.bincount(labels)}")
    
    analyses = []
    
    if 'K_1wl' in results:
        print("\n>>> Analyzing 1-WL Normalized Kernel <<<")
        K_norm = results['Knorm_1wl']
        analysis = analyze_kernel_by_labels(K_norm, labels, kernel_name='1-WL')
        print_analysis(analysis)
        analyses.append(analysis)
    
    if 'K_2wl' in results:
        print("\n>>> Analyzing 2-WL Normalized Kernel <<<")
        K_norm = results['Knorm_2wl']
        analysis = analyze_kernel_by_labels(K_norm, labels, kernel_name='2-WL')
        print_analysis(analysis)
        analyses.append(analysis)
    
    if analyses:
        print("\n>>> Creating Visualizations <<<")
        plot_analysis(analyses, out_path='results/wl_label_analysis_imdb.png')
    
    print("\n" + "="*70)
    print("✓ Analysis Complete!")
    print("="*70)


if __name__ == '__main__':
    main()

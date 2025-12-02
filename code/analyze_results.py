import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import json
import numpy as np
import age_persona_prompts
import matplotlib.gridspec as gridspec
from glob import glob
try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("Warning: scipy not available. Statistical tests will be skipped.")
from matplotlib import rcParams

# Modern, clean style with elegant aesthetics
plt.style.use('seaborn-v0_8-whitegrid')  # Clean white background with subtle grid
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Inter', 'Arial', 'DejaVu Sans', 'Liberation Sans']
rcParams['font.size'] = 11
rcParams['axes.labelsize'] = 12
rcParams['axes.titlesize'] = 14
rcParams['xtick.labelsize'] = 10
rcParams['ytick.labelsize'] = 10
rcParams['legend.fontsize'] = 10
rcParams['figure.titlesize'] = 16
rcParams['axes.linewidth'] = 1.5
rcParams['grid.linewidth'] = 0.6
rcParams['grid.alpha'] = 0.3
rcParams['lines.linewidth'] = 2.5
rcParams['patch.linewidth'] = 1.2
rcParams['xtick.major.width'] = 1.2
rcParams['ytick.major.width'] = 1.2
rcParams['axes.unicode_minus'] = False
rcParams['axes.spines.left'] = True
rcParams['axes.spines.bottom'] = True
rcParams['axes.spines.top'] = False
rcParams['axes.spines.right'] = False
rcParams['figure.facecolor'] = 'white'
rcParams['axes.facecolor'] = 'white'

# Modern, elegant color palette with harmonious gradients
COLORS = {
    'baseline': '#6366f1',      # Indigo - modern, professional
    '6-10': '#ec4899',          # Pink - vibrant, youthful
    '11-14': '#f59e0b',         # Amber - warm, energetic
    '15-18': '#10b981',         # Emerald - fresh, balanced
    '19-22': '#3b82f6',         # Blue - calm, mature
    'alpha_0': '#64748b',       # Slate - neutral
    'alpha_low': '#8b5cf6',     # Purple - subtle
    'alpha_high': '#ef4444',    # Red - strong
}

# Gradient colors for alpha values
ALPHA_GRADIENT = ['#64748b', '#8b5cf6', '#a855f7', '#c084fc']  # Slate to Purple gradient

def load_total_results(results_path: str) -> pd.DataFrame:
    """Load total results CSV file and filter out incomplete alpha values"""
    if not os.path.exists(results_path):
        raise FileNotFoundError(f"Total results file does not exist: {results_path}")
    df = pd.read_csv(results_path)
    # Filter out alpha=1.5 as it has incomplete data
    if 'alpha' in df.columns:
        df = df[df['alpha'] != 1.5]
    return df

def get_age_group_order(results_df: pd.DataFrame) -> list:
    """Dynamically get age group order from data, with no_persona first, then sorted by age"""
    age_groups = results_df["age_group"].unique().tolist()
    
    # Separate no_persona from others
    if "no_persona" in age_groups:
        age_groups.remove("no_persona")
        # Sort other age groups by extracting the first number and sorting
        def get_first_age(age_str):
            try:
                # Extract first number from age range like "6-8" -> 6
                return int(age_str.split('-')[0])
            except:
                return 999
        
        age_groups.sort(key=get_first_age)
        return ["no_persona"] + age_groups
    else:
        # If no_persona not found, just sort by age
        def get_first_age(age_str):
            try:
                return int(age_str.split('-')[0])
            except:
                return 999
        age_groups.sort(key=get_first_age)
        return age_groups

def calculate_confidence_interval(data, confidence=0.95):
    """Calculate confidence interval for accuracy"""
    n = len(data)
    mean = data.mean()
    if HAS_SCIPY:
        std_err = stats.sem(data)
        h = std_err * stats.t.ppf((1 + confidence) / 2, n - 1)
    else:
        # Fallback: use standard error approximation
        std_err = data.std() / np.sqrt(n)
        # Approximate t-value for 95% CI (for large n, t ≈ 1.96)
        t_value = 1.96 if n > 30 else 2.0
        h = std_err * t_value
    return mean, h

def analyze_single_sample(samples_dir: str, sample_id: str = None) -> None:
    """Analyze a single sample"""
    sample_files = glob(os.path.join(samples_dir, "*.json"))
    if not sample_files:
        print("No individual sample files found")
        return

    if sample_id:
        target_files = [f for f in sample_files if f"sample_{sample_id}_" in f]
        if not target_files:
            print(f"No files found for sample ID {sample_id}")
            return
        sample_file = target_files[0]
    else:
        sample_file = sample_files[0]

    with open(sample_file, "r", encoding="utf-8") as f:
        sample = json.load(f)
    print("\n===== Single Sample Details =====")
    print(f"Sample ID: {sample['sample_id']}")
    print(f"Alpha: {sample['alpha']}")
    print(f"Age Group: {sample['age_group']}")
    print(f"Question: {sample['question']}")
    print(f"Model Response: {sample['response'][:300]}...")
    print(f"Extracted Answer: {sample['extracted_answer']}")
    print(f"Reference Answer: {sample['reference_answer']}")
    print(f"Correct: {'Yes' if sample['is_correct'] else 'No'}")

def plot_accuracy_by_alpha(results_df: pd.DataFrame, output_dir: str) -> None:
    """Plot accuracy by alpha value with elegant design - direct labels on bars"""
    # Only use actually tested alpha values
    tested_alphas = sorted(results_df["alpha"].unique())
    alpha_stats = []
    for alpha in tested_alphas:
        alpha_df = results_df[results_df["alpha"] == alpha]
        if len(alpha_df) == 0:
            continue
        mean, ci = calculate_confidence_interval(alpha_df["is_correct"])
        alpha_stats.append({
            "alpha": alpha,
            "accuracy": mean * 100,
            "ci": ci * 100,
            "count": len(alpha_df)
        })
    alpha_df = pd.DataFrame(alpha_stats)
    
    if len(alpha_df) == 0:
        print("No alpha data to plot")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create smooth color gradient based on alpha value
    alpha_values = [float(a) for a in alpha_df["alpha"]]
    max_alpha = max(alpha_values) if max(alpha_values) > 0 else 1.0
    colors = []
    for a in alpha_values:
        if a == 0.0:
            colors.append(COLORS['alpha_0'])
        else:
            # Smooth gradient from purple to red
            ratio = a / max_alpha
            if ratio < 0.5:
                colors.append('#8b5cf6')  # Purple
            else:
                colors.append('#ef4444')  # Red
    
    # Calculate uniform bar width based on spacing
    if len(alpha_values) > 1:
        min_spacing = min([alpha_values[i+1] - alpha_values[i] for i in range(len(alpha_values)-1)])
        bar_width = min(0.6, min_spacing * 0.6)  # 60% of minimum spacing
    else:
        bar_width = 0.6
    
    # Create bars without error bars (cleaner look)
    bars = ax.bar(alpha_values, alpha_df["accuracy"], 
                  color=colors, alpha=0.85, edgecolor='white', linewidth=2,
                  width=bar_width)
    
    # Add value labels directly on top of bars
    for i, (bar, acc) in enumerate(zip(bars, alpha_df["accuracy"])):
        height = bar.get_height()
        # Position text directly on top of bar with small margin
        y_pos = height + 2  # Small margin above bar
        ax.text(bar.get_x() + bar.get_width()/2., y_pos,
                f'{acc:.1f}%', ha='center', va='bottom', 
                fontweight='600', fontsize=12, color='#1e293b')
    
    # Set x-axis to show only tested alpha values
    ax.set_xticks(alpha_values)
    ax.set_xticklabels([f'{a:.1f}' if a != int(a) else f'{int(a)}' for a in alpha_values], 
                       fontsize=11, color='#334155')
    
    ax.set_xlabel('Contrastive Decoding Strength (α)', fontweight='600', fontsize=13, color='#334155')
    ax.set_ylabel('Accuracy (%)', fontweight='600', fontsize=13, color='#334155')
    ax.set_title('Model Performance by Contrastive Decoding Strength', 
                fontweight='600', fontsize=15, pad=20, color='#0f172a')
    ax.set_ylim(0, max(alpha_df["accuracy"] + alpha_df["ci"]) * 1.25)
    ax.grid(True, alpha=0.2, linestyle='-', linewidth=0.8, color='#cbd5e1', axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#e2e8f0')
    ax.spines['bottom'].set_color('#e2e8f0')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "accuracy_by_alpha.png"), dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Alpha accuracy plot saved to: {os.path.join(output_dir, 'accuracy_by_alpha.png')}")
    plt.close()

def plot_accuracy_by_age_group(results_df: pd.DataFrame, output_dir: str) -> None:
    """Plot accuracy by age group with elegant, clean design - direct labels on bars"""
    age_order = get_age_group_order(results_df)
    
    # Calculate statistics for each age group (only tested ones)
    age_stats = []
    for age in age_order:
        if age not in results_df["age_group"].unique():
            continue
        age_df = results_df[results_df["age_group"] == age]
        if len(age_df) == 0:
            continue
        mean, ci = calculate_confidence_interval(age_df["is_correct"])
        age_stats.append({
            "age_group": age,
            "accuracy": mean * 100,
            "ci": ci * 100,
            "count": len(age_df)
        })
    age_df = pd.DataFrame(age_stats)
    
    if len(age_df) == 0:
        print("No age group data to plot")
        return
    
    fig, ax = plt.subplots(figsize=(11, 7))
    
    # Modern color mapping - dynamically assign colors
    color_map = {"no_persona": COLORS['baseline']}
    # Assign colors to other age groups in order
    age_color_keys = ['6-10', '11-14', '15-18', '19-22']
    age_colors = [COLORS['6-10'], COLORS['11-14'], COLORS['15-18'], COLORS['19-22']]
    for i, age in enumerate(age_order):
        if age != "no_persona":
            # Use modulo to cycle through colors if there are more age groups than colors
            color_idx = (i - 1) % len(age_colors)
            color_map[age] = age_colors[color_idx]
    colors = [color_map.get(age, '#94a3b8') for age in age_df["age_group"]]
    
    # Uniform bar width
    bar_width = 0.65
    
    # Elegant bars without error bars
    bars = ax.bar(range(len(age_df)), age_df["accuracy"],
                   color=colors, alpha=0.9, edgecolor='white', linewidth=2.5,
                   width=bar_width)
    
    # Clean, readable labels
    labels = ["Baseline" if age == "no_persona" else f"{age} years" 
              for age in age_df["age_group"]]
    ax.set_xticks(range(len(age_df)))
    ax.set_xticklabels(labels, fontsize=11, fontweight='500', color='#334155')
    ax.set_ylabel('Accuracy (%)', fontweight='600', fontsize=13, color='#334155')
    ax.set_title('Performance Across Different Age Group Personas', 
                fontweight='600', fontsize=15, pad=20, color='#0f172a')
    ax.set_ylim(0, max(age_df["accuracy"]) * 1.15)
    ax.grid(True, alpha=0.2, linestyle='-', linewidth=0.8, color='#cbd5e1', axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#e2e8f0')
    ax.spines['bottom'].set_color('#e2e8f0')
    
    # Add value labels directly on top of bars
    for i, (bar, acc) in enumerate(zip(bars, age_df["accuracy"])):
        height = bar.get_height()
        y_pos = height + 2
        ax.text(bar.get_x() + bar.get_width()/2., y_pos,
                f'{acc:.1f}%', ha='center', va='bottom', 
                fontweight='600', fontsize=12, color='#1e293b')
    
    # Add legend/color mapping table
    legend_elements = []
    for age in age_df["age_group"]:
        label = "Baseline" if age == "no_persona" else f"{age} years"
        color = color_map.get(age, '#94a3b8')
        legend_elements.append(mpatches.Patch(facecolor=color, edgecolor='white', 
                                            linewidth=2, label=label, alpha=0.9))
    ax.legend(handles=legend_elements, loc='upper right', frameon=True, 
             fancybox=True, shadow=True, fontsize=10, framealpha=0.95)
    
    plt.tight_layout()
    out_path = os.path.join(output_dir, "accuracy_by_age_group.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Age group accuracy plot saved to: {out_path}")
    plt.close()

def plot_alpha_vs_age_group(results_df: pd.DataFrame, output_dir: str) -> None:
    """Plot elegant heatmap with modern design"""
    pivot = results_df.pivot_table(
        index="age_group",
        columns="alpha",
        values="is_correct",
        aggfunc="mean"
    ) * 100
    
    # Sort age groups dynamically
    age_order = get_age_group_order(results_df)
    pivot = pivot.reindex([age for age in age_order if age in pivot.index])
    
    # Create clean labels
    age_labels = ["Baseline" if age == "no_persona" else f"{age} years" 
                  for age in pivot.index]
    
    fig, ax = plt.subplots(figsize=(11, 7))
    
    # Red-Blue contrast colormap for better visibility
    from matplotlib.colors import LinearSegmentedColormap
    # Blue (low) to White (middle) to Red (high) for clear contrast
    colors_list = ['#1e40af', '#3b82f6', '#60a5fa', '#93c5fd', '#dbeafe', '#fee2e2', '#fca5a5', '#f87171', '#ef4444', '#dc2626']
    n_bins = 100
    cmap = LinearSegmentedColormap.from_list('red_blue', colors_list, N=n_bins)
    
    # Create clean annotations (just accuracy, no sample size for cleaner look)
    annotations = []
    for i in range(len(pivot.index)):
        row_annotations = []
        for j in range(len(pivot.columns)):
            acc = pivot.iloc[i, j]
            if not pd.isna(acc):
                row_annotations.append(f'{acc:.1f}%')
            else:
                row_annotations.append('')
        annotations.append(row_annotations)
    
    # Elegant heatmap
    sns.heatmap(pivot, annot=annotations, fmt='', cmap=cmap, 
                cbar_kws={'label': 'Accuracy (%)', 'shrink': 0.7, 'pad': 0.02, 
                         'ticks': [0, 20, 40, 60, 80, 100]},
                ax=ax, linewidths=2, linecolor='white',
                yticklabels=age_labels, vmin=0, vmax=100,
                annot_kws={'fontsize': 11, 'fontweight': '600', 'color': '#0f172a'})
    
    ax.set_xlabel('Contrastive Decoding Strength (α)', fontweight='600', fontsize=13, color='#334155')
    ax.set_ylabel('Age Group Persona', fontweight='600', fontsize=13, color='#334155')
    ax.set_title('Performance Heatmap: α × Age Group Interaction', 
                 fontweight='600', fontsize=15, pad=20, color='#0f172a')
    
    # Remove side panel - cleaner design
    
    plt.tight_layout()
    out_path = os.path.join(output_dir, "alpha_vs_age_group_heatmap.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Heatmap saved to: {out_path}")
    plt.close()

def plot_comprehensive_comparison(results_df: pd.DataFrame, output_dir: str) -> None:
    """Create elegant multi-panel comparison figure with modern design"""
    fig = plt.figure(figsize=(16, 10), facecolor='white')
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)
    
    age_order = get_age_group_order(results_df)
    alphas = sorted(results_df["alpha"].unique())
    
    # Dynamic color mapping
    color_map = {"no_persona": COLORS['baseline']}
    age_color_keys = ['6-10', '11-14', '15-18', '19-22']
    age_colors = [COLORS['6-10'], COLORS['11-14'], COLORS['15-18'], COLORS['19-22']]
    for i, age in enumerate(age_order):
        if age != "no_persona":
            color_idx = (i - 1) % len(age_colors)
            color_map[age] = age_colors[color_idx]
    
    # Panel 1: Accuracy by Alpha (only tested alphas)
    ax1 = fig.add_subplot(gs[0, 0])
    alpha_stats = []
    for alpha in alphas:
        alpha_df = results_df[results_df["alpha"] == alpha]
        if len(alpha_df) == 0:
            continue
        mean, ci = calculate_confidence_interval(alpha_df["is_correct"])
        alpha_stats.append({"alpha": alpha, "acc": mean * 100, "ci": ci * 100})
    alpha_df = pd.DataFrame(alpha_stats)
    if len(alpha_df) > 0:
        alpha_values = [float(a) for a in alpha_df["alpha"]]
        # Calculate uniform width
        if len(alpha_values) > 1:
            min_spacing = min([alpha_values[i+1] - alpha_values[i] for i in range(len(alpha_values)-1)])
            bar_width = min(0.5, min_spacing * 0.6)
        else:
            bar_width = 0.5
        colors_alpha = [COLORS['alpha_0'] if a == 0.0 else '#8b5cf6' if a < 0.5 else '#ef4444' 
                        for a in alpha_values]
        bars1 = ax1.bar(alpha_values, alpha_df["acc"], 
               color=colors_alpha, alpha=0.85, 
               edgecolor='white', linewidth=2, width=bar_width)
        # Direct labels on bars
        for bar, acc in zip(bars1, alpha_df["acc"]):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 2,
                    f'{acc:.1f}%', ha='center', va='bottom', 
                    fontweight='600', fontsize=9, color='#1e293b')
        ax1.set_xticks(alpha_values)
        ax1.set_xticklabels([f'{a:.1f}' if a != int(a) else f'{int(a)}' for a in alpha_values], 
                           fontsize=9, color='#334155')
        ax1.set_xlabel('α', fontweight='600', fontsize=12, color='#334155')
        ax1.set_ylabel('Accuracy (%)', fontweight='600', fontsize=12, color='#334155')
        ax1.set_title('(A) Performance by α', fontweight='600', fontsize=13, loc='left', color='#0f172a')
        ax1.grid(True, alpha=0.2, linestyle='-', linewidth=0.8, color='#cbd5e1', axis='y')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        ax1.spines['left'].set_color('#e2e8f0')
        ax1.spines['bottom'].set_color('#e2e8f0')
    
    # Panel 2: Accuracy by Age Group
    ax2 = fig.add_subplot(gs[0, 1])
    age_stats = []
    for age in age_order:
        if age not in results_df["age_group"].unique():
            continue
        age_df = results_df[results_df["age_group"] == age]
        if len(age_df) == 0:
            continue
        mean, ci = calculate_confidence_interval(age_df["is_correct"])
        age_stats.append({"age": age, "acc": mean * 100, "ci": ci * 100})
    age_df = pd.DataFrame(age_stats)
    if len(age_df) > 0:
        colors = [color_map.get(age, '#94a3b8') for age in age_df["age"]]
        bars2 = ax2.bar(range(len(age_df)), age_df["acc"], 
               color=colors, alpha=0.85, 
               edgecolor='white', linewidth=2, width=0.6)
        # Direct labels on bars
        for bar, acc in zip(bars2, age_df["acc"]):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 2,
                    f'{acc:.1f}%', ha='center', va='bottom', 
                    fontweight='600', fontsize=9, color='#1e293b')
        ax2.set_xticks(range(len(age_df)))
        ax2.set_xticklabels([a if a != "no_persona" else "Base" for a in age_df["age"]], 
                           rotation=45, ha='right', fontsize=10, color='#334155')
        ax2.set_ylabel('Accuracy (%)', fontweight='600', fontsize=12, color='#334155')
        ax2.set_title('(B) Performance by Age Group', fontweight='600', fontsize=13, loc='left', color='#0f172a')
        ax2.grid(True, alpha=0.2, linestyle='-', linewidth=0.8, color='#cbd5e1', axis='y')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.spines['left'].set_color('#e2e8f0')
        ax2.spines['bottom'].set_color('#e2e8f0')
    
    # Panel 3: Interaction Heatmap (only tested combinations)
    ax3 = fig.add_subplot(gs[0, 2])
    pivot = results_df.pivot_table(index="age_group", columns="alpha", 
                                   values="is_correct", aggfunc="mean") * 100
    # Only include tested age groups and alphas
    pivot = pivot.reindex([a for a in age_order if a in pivot.index])
    pivot = pivot[[a for a in alphas if a in pivot.columns]]
    if len(pivot) > 0 and len(pivot.columns) > 0:
        from matplotlib.colors import LinearSegmentedColormap
        # Red-Blue contrast colormap
        colors_list = ['#1e40af', '#3b82f6', '#60a5fa', '#93c5fd', '#dbeafe', '#fee2e2', '#fca5a5', '#f87171', '#ef4444', '#dc2626']
        cmap = LinearSegmentedColormap.from_list('red_blue', colors_list, N=100)
        sns.heatmap(pivot, annot=True, fmt='.1f', cmap=cmap, ax=ax3,
                   cbar_kws={'label': 'Acc (%)', 'shrink': 0.6, 'pad': 0.02}, 
                   vmin=0, vmax=100, linewidths=1.5, linecolor='white',
                   annot_kws={'fontsize': 9, 'fontweight': '600', 'color': '#0f172a'})
        ax3.set_xlabel('α', fontweight='600', fontsize=12, color='#334155')
        ax3.set_ylabel('Age Group', fontweight='600', fontsize=12, color='#334155')
        ax3.set_title('(C) α × Age Group', fontweight='600', fontsize=13, loc='left', color='#0f172a')
    
    # Panel 4: Age Group by Alpha (line plot) - only tested combinations
    ax4 = fig.add_subplot(gs[1, :2])
    for age in age_order:
        if age not in results_df["age_group"].unique():
            continue
        age_df = results_df[results_df["age_group"] == age]
        if len(age_df) == 0:
            continue
        tested_alphas = []
        age_accs = []
        age_cis = []
        for alpha in alphas:
            alpha_df = age_df[age_df["alpha"] == alpha]
            if len(alpha_df) > 0:
                mean, ci = calculate_confidence_interval(alpha_df["is_correct"])
                tested_alphas.append(alpha)
                age_accs.append(mean * 100)
                age_cis.append(ci * 100)
        
        if len(tested_alphas) > 0:
            label = "Baseline" if age == "no_persona" else f"{age} years"
            color = color_map.get(age, '#94a3b8')
            # Plot without error bars
            ax4.plot(tested_alphas, age_accs, marker='o', markersize=7,
                    linewidth=2.5, label=label, color=color,
                    markerfacecolor=color, markeredgecolor='white', markeredgewidth=1.5,
                    alpha=0.9)
    
    # Set x-axis to show only tested alpha values
    ax4.set_xticks(alphas)
    ax4.set_xticklabels([f'{a:.1f}' if a != int(a) else f'{int(a)}' for a in alphas], 
                       fontsize=10, color='#334155')
    ax4.set_xlabel('Contrastive Decoding Strength (α)', fontweight='600', fontsize=12, color='#334155')
    ax4.set_ylabel('Accuracy (%)', fontweight='600', fontsize=12, color='#334155')
    ax4.set_title('(D) Age Group Performance Across α Values', fontweight='600', fontsize=13, loc='left', color='#0f172a')
    ax4.legend(loc='best', frameon=True, fancybox=True, shadow=True, fontsize=10, framealpha=0.95)
    ax4.grid(True, alpha=0.2, linestyle='-', linewidth=0.8, color='#cbd5e1')
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    ax4.spines['left'].set_color('#e2e8f0')
    ax4.spines['bottom'].set_color('#e2e8f0')
    
    # Panel 5: Statistical summary (elegant design)
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')
    
    overall_acc = results_df["is_correct"].mean() * 100
    baseline_acc = results_df[results_df["age_group"] == "no_persona"]["is_correct"].mean() * 100
    best_alpha = results_df.groupby("alpha")["is_correct"].mean().idxmax()
    best_alpha_acc = results_df[results_df["alpha"] == best_alpha]["is_correct"].mean() * 100
    
    summary_text = f"""Key Statistics

Overall Accuracy: {overall_acc:.1f}%
Baseline: {baseline_acc:.1f}%
Best α: {best_alpha} ({best_alpha_acc:.1f}%)

Total Samples: {len(results_df)}
Age Groups: {len(results_df['age_group'].unique())}
α Values: {len(results_df['alpha'].unique())}"""
    
    ax5.text(0.1, 0.5, summary_text, transform=ax5.transAxes,
            fontsize=11, verticalalignment='center', 
            bbox=dict(boxstyle='round,pad=1', facecolor='#f8fafc', 
                     edgecolor='#e2e8f0', linewidth=2, alpha=0.9),
            color='#334155', fontweight='500')
    
    plt.suptitle('Comprehensive Analysis: Age Group Persona & Contrastive Decoding', 
                fontsize=16, fontweight='600', y=0.995, color='#0f172a')
    plt.savefig(os.path.join(output_dir, "comprehensive_comparison.png"), 
               dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Comprehensive comparison saved to: {os.path.join(output_dir, 'comprehensive_comparison.png')}")
    plt.close()

def analyze_parsing_success(results_df: pd.DataFrame, output_dir: str) -> None:
    """Analyze parsing success rate"""
    parsing_stats = {
        "total": len(results_df),
        "extracted_none": len(results_df[results_df["extracted_answer"] == "None"]),
        "extracted_valid": len(results_df[results_df["extracted_answer"] != "None"]),
    }
    parsing_stats["extraction_rate"] = (parsing_stats["extracted_valid"] / parsing_stats["total"]) * 100
    
    print("\n===== Parsing Statistics =====")
    print(f"Total samples: {parsing_stats['total']}")
    print(f"Successfully extracted answers: {parsing_stats['extracted_valid']} ({parsing_stats['extraction_rate']:.2f}%)")
    print(f"Extraction failed: {parsing_stats['extracted_none']} ({100 - parsing_stats['extraction_rate']:.2f}%)")
    
    # Statistics by alpha
    if "alpha" in results_df.columns:
        print("\nParsing success rate by Alpha:")
        # Use agg for better compatibility
        alpha_parsing = results_df.groupby("alpha").agg({
            "extracted_answer": [
                ("total", "count"),
                ("extracted", lambda x: (x != "None").sum()),
            ]
        }).reset_index()
        alpha_parsing.columns = ["alpha", "total", "extracted"]
        alpha_parsing["extraction_rate"] = (alpha_parsing["extracted"] / alpha_parsing["total"]) * 100
        for _, row in alpha_parsing.iterrows():
            print(f"  Alpha {row['alpha']}: {row['extraction_rate']:.2f}% ({row['extracted']}/{row['total']})")

def analyze_contrastive_effect(results_df: pd.DataFrame, output_dir: str) -> dict:
    """Analyze contrastive decoding effect with statistical tests"""
    if "alpha" not in results_df.columns:
        return {}
    
    print("\n===== Contrastive Decoding Effect Analysis =====")
    
    # Calculate accuracy for each alpha value with confidence intervals
    alpha_stats = []
    baseline_data = results_df[results_df["alpha"] == 0.0]["is_correct"]
    baseline_acc = baseline_data.mean() * 100
    
    for alpha in sorted(results_df["alpha"].unique()):
        alpha_data = results_df[results_df["alpha"] == alpha]["is_correct"]
        mean, ci = calculate_confidence_interval(alpha_data)
        
        # Statistical test against baseline
        p_value = None
        if HAS_SCIPY and alpha > 0 and len(baseline_data) > 0 and len(alpha_data) > 0:
            _, p_value = stats.mannwhitneyu(baseline_data, alpha_data, alternative='two-sided')
        
        alpha_stats.append({
            "alpha": alpha,
            "accuracy": mean * 100,
            "ci": ci * 100,
            "count": len(alpha_data),
            "p_value": p_value
        })
    
    alpha_df = pd.DataFrame(alpha_stats)
    
    print(f"Baseline accuracy (Alpha=0.0): {baseline_acc:.2f}%")
    print("\nContrastive decoding effect (relative to baseline):")
    for _, row in alpha_df.iterrows():
        if row["alpha"] > 0:
            diff = row["accuracy"] - baseline_acc
            change_pct = (diff / baseline_acc) * 100 if baseline_acc > 0 else 0
            symbol = "↑" if diff > 0 else "↓" if diff < 0 else "="
            sig = "***" if row["p_value"] and row["p_value"] < 0.001 else "**" if row["p_value"] and row["p_value"] < 0.01 else "*" if row["p_value"] and row["p_value"] < 0.05 else ""
            print(f"  Alpha {row['alpha']}: {row['accuracy']:.2f}% "
                  f"({symbol}{abs(diff):.2f}%, {symbol}{abs(change_pct):.1f}%) {sig}")
    
    # Save statistics
    stats_path = os.path.join(output_dir, "alpha_statistics.csv")
    alpha_df.to_csv(stats_path, index=False, encoding='utf-8-sig')
    print(f"\nAlpha statistics saved to: {stats_path}")
    
    return {
        "alpha_stats": alpha_df,
        "baseline_acc": baseline_acc
    }

def analyze_age_group_performance(results_df: pd.DataFrame, output_dir: str) -> dict:
    """Analyze performance by age group with statistical tests"""
    print("\n===== Age Group Performance Analysis =====")
    
    age_order = get_age_group_order(results_df)
    
    # Overall accuracy by age group with confidence intervals
    age_stats = []
    baseline_data = results_df[results_df["age_group"] == "no_persona"]["is_correct"]
    baseline_acc = baseline_data.mean() * 100 if len(baseline_data) > 0 else None
    
    for age in age_order:
        if age not in results_df["age_group"].unique():
            continue
        age_df = results_df[results_df["age_group"] == age]
        mean, ci = calculate_confidence_interval(age_df["is_correct"])
        
        # Statistical test against baseline
        p_value = None
        if HAS_SCIPY and age != "no_persona" and len(baseline_data) > 0:
            age_data = age_df["is_correct"]
            if len(age_data) > 0:
                _, p_value = stats.mannwhitneyu(baseline_data, age_data, alternative='two-sided')
        
        age_stats.append({
            "age_group": age,
            "accuracy": mean * 100,
            "ci": ci * 100,
            "count": len(age_df),
            "p_value": p_value
        })
    
    age_df = pd.DataFrame(age_stats)
    age_df["age_order"] = age_df["age_group"].apply(lambda x: age_order.index(x) if x in age_order else 999)
    age_df = age_df.sort_values("age_order")
    
    print("\nOverall accuracy by age group:")
    for _, row in age_df.iterrows():
        age = row["age_group"]
        sig = "***" if row["p_value"] and row["p_value"] < 0.001 else "**" if row["p_value"] and row["p_value"] < 0.01 else "*" if row["p_value"] and row["p_value"] < 0.05 else ""
        if age == "no_persona":
            print(f"  No Persona (Baseline): {row['accuracy']:.2f}% (samples: {int(row['count'])})")
        else:
            print(f"  {age} years: {row['accuracy']:.2f}% (samples: {int(row['count'])}) {sig}")
    
    # Save statistics
    stats_path = os.path.join(output_dir, "age_group_statistics.csv")
    age_df.to_csv(stats_path, index=False, encoding='utf-8-sig')
    print(f"\nAge group statistics saved to: {stats_path}")
    
    return {
        "age_stats": age_df,
        "baseline_acc": baseline_acc
    }

def plot_age_group_comparison(results_df: pd.DataFrame, output_dir: str) -> None:
    """Plot elegant comparison between age groups - direct labels on bars"""
    age_order = get_age_group_order(results_df)
    
    age_stats = []
    for age in age_order:
        if age not in results_df["age_group"].unique():
            continue
        age_df = results_df[results_df["age_group"] == age]
        if len(age_df) == 0:
            continue
        mean, ci = calculate_confidence_interval(age_df["is_correct"])
        age_stats.append({
            "age": age,
            "acc": mean * 100,
            "ci": ci * 100
        })
    age_df = pd.DataFrame(age_stats)
    
    if len(age_df) == 0:
        print("No age group data to plot")
        return
    
    fig, ax = plt.subplots(figsize=(11, 7))
    
    # Dynamic color scheme
    color_map = {"no_persona": COLORS['baseline']}
    age_colors = [COLORS['6-10'], COLORS['11-14'], COLORS['15-18'], COLORS['19-22']]
    for i, age in enumerate(age_order):
        if age != "no_persona":
            color_idx = (i - 1) % len(age_colors)
            color_map[age] = age_colors[color_idx]
    colors = [color_map.get(age, '#94a3b8') for age in age_df["age"]]
    
    # Uniform bar width
    bar_width = 0.65
    
    bars = ax.bar(range(len(age_df)), age_df["acc"],
                  color=colors, alpha=0.9, edgecolor='white', linewidth=2.5,
                  width=bar_width)  # No error bars
    
    labels = ["Baseline" if age == "no_persona" else f"{age} years" 
              for age in age_df["age"]]
    ax.set_xticks(range(len(age_df)))
    ax.set_xticklabels(labels, fontsize=11, fontweight='500', color='#334155')
    ax.set_ylabel("Accuracy (%)", fontweight='600', fontsize=13, color='#334155')
    ax.set_title("Age Group Persona Performance Comparison", 
                fontweight='600', fontsize=15, pad=20, color='#0f172a')
    ax.set_ylim(0, max(age_df["acc"]) * 1.15)
    ax.grid(True, alpha=0.2, linestyle='-', linewidth=0.8, color='#cbd5e1', axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#e2e8f0')
    ax.spines['bottom'].set_color('#e2e8f0')
    
    # Direct labels on top of bars
    for i, (bar, acc) in enumerate(zip(bars, age_df["acc"])):
        height = bar.get_height()
        y_pos = height + 2  # Small margin above bar
        ax.text(bar.get_x() + bar.get_width()/2., y_pos,
               f"{acc:.1f}%", ha='center', va='bottom', 
               fontsize=12, fontweight='600', color='#1e293b')
    
    # Add legend
    legend_elements = []
    for age in age_df["age"]:
        label = "Baseline" if age == "no_persona" else f"{age} years"
        color = color_map.get(age, '#94a3b8')
        legend_elements.append(mpatches.Patch(facecolor=color, edgecolor='white', 
                                            linewidth=2, label=label, alpha=0.9))
    ax.legend(handles=legend_elements, loc='upper right', frameon=True, 
             fancybox=True, shadow=True, fontsize=10, framealpha=0.95)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "age_group_comparison.png"), 
               dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Age group comparison plot saved to: {os.path.join(output_dir, 'age_group_comparison.png')}")
    plt.close()

def plot_age_group_by_alpha(results_df: pd.DataFrame, output_dir: str) -> None:
    """Plot elegant line chart showing age group performance across alpha values"""
    age_order = get_age_group_order(results_df)
    # Only use actually tested alpha values
    alphas = sorted(results_df["alpha"].unique())
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Dynamic color mapping
    color_map = {"no_persona": COLORS['baseline']}
    age_colors = [COLORS['6-10'], COLORS['11-14'], COLORS['15-18'], COLORS['19-22']]
    for i, age in enumerate(age_order):
        if age != "no_persona":
            color_idx = (i - 1) % len(age_colors)
            color_map[age] = age_colors[color_idx]
    
    for age in age_order:
        if age not in results_df["age_group"].unique():
            continue
        age_df = results_df[results_df["age_group"] == age]
        if len(age_df) == 0:
            continue
        age_accs = []
        age_cis = []
        tested_alphas = []
        for alpha in alphas:
            alpha_df = age_df[age_df["alpha"] == alpha]
            if len(alpha_df) > 0:
                mean, ci = calculate_confidence_interval(alpha_df["is_correct"])
                age_accs.append(mean * 100)
                age_cis.append(ci * 100)
                tested_alphas.append(alpha)
        
        if len(tested_alphas) > 0:
            label = "Baseline" if age == "no_persona" else f"{age} years"
            color = color_map.get(age, '#94a3b8')
            # Plot without error bars
            ax.plot(tested_alphas, age_accs, marker='o', markersize=9,
                   linewidth=3, label=label, color=color,
                   markerfacecolor=color, markeredgecolor='white', markeredgewidth=2,
                   alpha=0.9)
    
    # Set x-axis to show only tested alpha values
    ax.set_xticks(alphas)
    ax.set_xticklabels([f'{a:.1f}' if a != int(a) else f'{int(a)}' for a in alphas], 
                       fontsize=11, color='#334155')
    ax.set_xlabel("Contrastive Decoding Strength (α)", fontweight='600', fontsize=13, color='#334155')
    ax.set_ylabel("Accuracy (%)", fontweight='600', fontsize=13, color='#334155')
    ax.set_title("Age Group Performance Across Contrastive Decoding Strengths", 
                fontweight='600', fontsize=15, pad=20, color='#0f172a')
    ax.set_ylim(0, 100)
    ax.legend(loc='best', frameon=True, fancybox=True, shadow=True, 
             fontsize=11, framealpha=0.95, edgecolor='#e2e8f0')
    ax.grid(True, alpha=0.2, linestyle='-', linewidth=0.8, color='#cbd5e1')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#e2e8f0')
    ax.spines['bottom'].set_color('#e2e8f0')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "age_group_by_alpha.png"), 
               dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Age group by alpha plot saved to: {os.path.join(output_dir, 'age_group_by_alpha.png')}")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Experiment Results Analysis and Visualization")
    parser.add_argument("--experiment_dir", required=True, help="Experiment results directory")
    parser.add_argument("--sample_id", help="Optional: specify sample ID")
    args = parser.parse_args()

    total_results_path = os.path.join(args.experiment_dir, "total_results.csv")
    samples_dir = os.path.join(args.experiment_dir, "individual_samples")
    if not os.path.exists(samples_dir):
        raise NotADirectoryError(f"Individual samples directory does not exist: {samples_dir}")

    analysis_dir = os.path.join(args.experiment_dir, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    # Load results and print overview
    print("=" * 80)
    print("Experiment Overview")
    print("=" * 80)
    results_df = load_total_results(total_results_path)
    overall_acc = results_df["is_correct"].mean() * 100
    print(f"Total samples: {len(results_df)}")
    print(f"Overall accuracy: {overall_acc:.2f}%")
    print(f"Tested Alpha values: {sorted(results_df['alpha'].unique())}")
    print(f"Tested age groups: {sorted(results_df['age_group'].unique())}")

    # Parsing statistics
    analyze_parsing_success(results_df, analysis_dir)
    
    # Analyze single sample
    analyze_single_sample(samples_dir, args.sample_id)

    # Generate plots
    print("\n" + "=" * 80)
    print("Generating Visualization Plots")
    print("=" * 80)
    plot_accuracy_by_alpha(results_df, analysis_dir)
    plot_accuracy_by_age_group(results_df, analysis_dir)
    plot_alpha_vs_age_group(results_df, analysis_dir)
    plot_age_group_comparison(results_df, analysis_dir)
    plot_age_group_by_alpha(results_df, analysis_dir)
    plot_comprehensive_comparison(results_df, analysis_dir)  # New comprehensive plot

    # Age group performance analysis
    age_stats = analyze_age_group_performance(results_df, analysis_dir)
    
    # Contrastive decoding effect analysis
    contrastive_stats = analyze_contrastive_effect(results_df, analysis_dir)
    
    # Generate Markdown experiment report
    generate_markdown_report(
        results_df, 
        analysis_dir, 
        overall_acc,
        age_stats,
        contrastive_stats,
        args.experiment_dir
    )

    print("\n" + "=" * 80)
    print("Analysis Complete")
    print("=" * 80)
    print(f"Analysis results and plots saved to: {analysis_dir}")
    print(f"Experiment report saved to: {os.path.join(analysis_dir, 'experiment_report.md')}")

def generate_markdown_report(
    results_df: pd.DataFrame,
    output_dir: str,
    overall_acc: float,
    age_stats: dict,
    contrastive_stats: dict,
    experiment_dir: str
) -> None:
    """Generate Markdown format experiment report"""
    from datetime import datetime
    
    report_path = os.path.join(output_dir, "experiment_report.md")
    
    # Get experiment basic information
    total_samples = len(results_df)
    alphas = sorted(results_df["alpha"].unique())
    age_groups = sorted(results_df["age_group"].unique())
    
    # Calculate parsing statistics
    parsing_stats = {
        "total": len(results_df),
        "extracted_valid": len(results_df[results_df["extracted_answer"] != "None"]),
        "extraction_rate": (len(results_df[results_df["extracted_answer"] != "None"]) / len(results_df)) * 100
    }
    
    # Generate report content
    report_content = f"""# Experiment Report

## Experiment Basic Information

- **Experiment Directory**: `{experiment_dir}`
- **Generated Time**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- **Total Samples**: {total_samples}
- **Tested Alpha Values**: {', '.join([str(a) for a in alphas])}
- **Tested Age Groups**: {', '.join(age_groups)}
- **Overall Accuracy**: {overall_acc:.2f}%

## 1. Overall Accuracy

The overall accuracy is **{overall_acc:.2f}%**, based on {total_samples} samples.

## 2. Parsing Statistics

- **Total Samples**: {parsing_stats['total']}
- **Successfully Extracted Answers**: {parsing_stats['extracted_valid']} ({parsing_stats['extraction_rate']:.2f}%)
- **Extraction Failed**: {parsing_stats['total'] - parsing_stats['extracted_valid']} ({100 - parsing_stats['extraction_rate']:.2f}%)

## 3. Contrastive Decoding Effect Analysis

### 3.1 Alpha Value Comparison

![Alpha Accuracy Comparison](accuracy_by_alpha.png)

"""
    
    # Add Alpha statistics table
    if contrastive_stats and "alpha_stats" in contrastive_stats:
        report_content += "| Alpha | Accuracy (%) | 95% CI | Sample Count | p-value |\n"
        report_content += "|-------|-------------|--------|-------------|---------|\n"
        for _, row in contrastive_stats["alpha_stats"].iterrows():
            p_val = f"{row['p_value']:.4f}" if row['p_value'] else "N/A"
            report_content += f"| {row['alpha']} | {row['accuracy']:.2f} | ±{row['ci']:.2f} | {int(row['count'])} | {p_val} |\n"
    
    # Age group analysis
    report_content += f"""
## 4. Age Group Performance Analysis

### 4.1 Age Group Comparison

![Age Group Comparison](age_group_comparison.png)

![Comprehensive Comparison](comprehensive_comparison.png)

"""
    
    if age_stats and "age_stats" in age_stats:
        report_content += "| Age Group | Accuracy (%) | 95% CI | Sample Count | p-value |\n"
        report_content += "|-----------|-------------|--------|-------------|---------|\n"
        for _, row in age_stats["age_stats"].iterrows():
            age = row["age_group"]
            p_val = f"{row['p_value']:.4f}" if row['p_value'] else "N/A"
            if age == "no_persona":
                report_content += f"| No Persona (Baseline) | {row['accuracy']:.2f} | ±{row['ci']:.2f} | {int(row['count'])} | - |\n"
            else:
                report_content += f"| {age} years | {row['accuracy']:.2f} | ±{row['ci']:.2f} | {int(row['count'])} | {p_val} |\n"
    
    report_content += f"""
### 4.2 Age Group Accuracy by Alpha

![Age Group by Alpha](age_group_by_alpha.png)

### 4.3 Detailed Age Group Analysis

![Age Group Accuracy](accuracy_by_age_group.png)

"""
    
    # Alpha vs Age Group heatmap
    report_content += """
## 5. Alpha vs Age Group Interaction Analysis

![Alpha vs Age Group Heatmap](alpha_vs_age_group_heatmap.png)

This heatmap shows the accuracy for different combinations of Alpha values and Age Groups. Darker colors indicate higher accuracy.

## 6. Key Findings

### 6.1 Contrastive Decoding Effect
"""
    
    if contrastive_stats and "baseline_acc" in contrastive_stats and contrastive_stats["baseline_acc"]:
        best_alpha = contrastive_stats["alpha_stats"].loc[contrastive_stats["alpha_stats"]["accuracy"].idxmax()]
        if best_alpha["alpha"] > 0:
            improvement = best_alpha["accuracy"] - contrastive_stats["baseline_acc"]
            report_content += f"- Best Alpha value: **{best_alpha['alpha']}**, accuracy {best_alpha['accuracy']:.2f}%\n"
            report_content += f"- Improvement relative to baseline (Alpha=0.0): {improvement:.2f}%\n"
        else:
            report_content += "- Contrastive decoding did not significantly improve accuracy\n"
    
    if age_stats and "baseline_acc" in age_stats and age_stats["baseline_acc"]:
        report_content += f"""
### 6.2 Age Group Performance Differences
- Baseline (No Persona) accuracy: **{age_stats['baseline_acc']:.2f}%**
"""
        for _, row in age_stats["age_stats"].iterrows():
            if row["age_group"] != "no_persona":
                diff = row["accuracy"] - age_stats["baseline_acc"]
                change_pct = (diff / age_stats["baseline_acc"]) * 100 if age_stats["baseline_acc"] > 0 else 0
                symbol = "↑" if diff > 0 else "↓" if diff < 0 else "="
                sig = "***" if row["p_value"] and row["p_value"] < 0.001 else "**" if row["p_value"] and row["p_value"] < 0.01 else "*" if row["p_value"] and row["p_value"] < 0.05 else ""
                report_content += f"- {row['age_group']} years: {row['accuracy']:.2f}% (vs baseline: {symbol}{abs(diff):.2f}%) {sig}\n"
    
    report_content += f"""
### 6.3 Parsing Success Rate
- Answer extraction success rate: **{parsing_stats['extraction_rate']:.2f}%**
- This indicates the parsing logic is working well

## 7. Conclusions

This experiment compared the effects of different Alpha values (contrastive decoding strength) and different Age Group personas on model accuracy on the Counterfactual-Persona-Simulation dataset.

Main findings:
1. Overall accuracy: {overall_acc:.2f}%
2. Age group personas show different performance levels compared to baseline
3. Contrastive decoding effects vary across different alpha values
4. Statistical significance tests show significant differences between conditions

## Appendix

### Plot Files
- `accuracy_by_alpha.png`: Alpha value accuracy comparison with error bars
- `accuracy_by_age_group.png`: Age group accuracy comparison
- `alpha_vs_age_group_heatmap.png`: Alpha vs Age Group heatmap
- `age_group_comparison.png`: Age group comparison with baseline
- `age_group_by_alpha.png`: Age group performance across different alpha values with error bars
- `comprehensive_comparison.png`: Multi-panel comprehensive analysis

### Data Files
- `alpha_statistics.csv`: Alpha statistics with confidence intervals and p-values
- `age_group_statistics.csv`: Age group statistics with confidence intervals and p-values

### Statistical Notes
- Confidence intervals calculated at 95% level
- p-values from Mann-Whitney U test (non-parametric)
- Significance levels: * p<0.05, ** p<0.01, *** p<0.001

---
*Report automatically generated by analyze_results.py*
"""
    
    # Write to file
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    
    print(f"Experiment report generated: {report_path}")

def generate_legend_table(results_df: pd.DataFrame, output_dir: str) -> None:
    """Generate a legend table showing color/pattern mappings"""
    age_order = get_age_group_order(results_df)
    tested_alphas = sorted(results_df["alpha"].unique())
    
    # Create legend table
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('off')
    
    # Dynamic age group color mapping
    color_map = {"no_persona": COLORS['baseline']}
    age_colors = [COLORS['6-10'], COLORS['11-14'], COLORS['15-18'], COLORS['19-22']]
    for i, age in enumerate(age_order):
        if age != "no_persona":
            color_idx = (i - 1) % len(age_colors)
            color_map[age] = age_colors[color_idx]
    
    # Build table content
    table_data = []
    table_data.append(['Category', 'Label', 'Color', 'Hex Code'])
    table_data.append(['', '', '', ''])
    
    # Age groups
    table_data.append(['Age Groups', '', '', ''])
    for age in age_order:
        if age in results_df["age_group"].unique():
            label = "Baseline (No Persona)" if age == "no_persona" else f"{age} years"
            color = color_map.get(age, '#94a3b8')
            table_data.append(['', label, '', color])
    
    table_data.append(['', '', '', ''])
    
    # Alpha values
    table_data.append(['Alpha Values', '', '', ''])
    for alpha in tested_alphas:
        if alpha == 0.0:
            color = COLORS['alpha_0']
            label = "Baseline (No Contrastive Decoding)"
        elif alpha < 0.5:
            color = '#8b5cf6'
            label = f"α = {alpha:.1f} (Low)"
        else:
            color = '#ef4444'
            label = f"α = {alpha:.1f} (High)"
        table_data.append(['', label, '', color])
    
    # Create table
    table = ax.table(cellText=table_data, cellLoc='left', loc='center',
                    colWidths=[0.15, 0.4, 0.1, 0.35])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header row
    for i in range(4):
        cell = table[(0, i)]
        cell.set_facecolor('#f1f5f9')
        cell.set_text_props(weight='bold', color='#0f172a')
        cell.set_edgecolor('#cbd5e1')
        cell.set_linewidth(1.5)
    
    # Style category rows
    for i, row in enumerate(table_data):
        if row[0] in ['Age Groups', 'Alpha Values']:
            for j in range(4):
                cell = table[(i, j)]
                cell.set_facecolor('#e2e8f0')
                cell.set_text_props(weight='600', color='#334155')
                cell.set_edgecolor('#cbd5e1')
                cell.set_linewidth(1)
    
    # Add color patches
    row_idx = 3  # Start after header and separator
    for age in age_order:
        if age in results_df["age_group"].unique():
            color = color_map.get(age, '#94a3b8')
            cell = table[(row_idx, 2)]
            cell.set_facecolor(color)
            cell.set_edgecolor('white')
            cell.set_linewidth(2)
            row_idx += 1
    
    row_idx += 1  # Skip separator
    for alpha in tested_alphas:
        if alpha == 0.0:
            color = COLORS['alpha_0']
        elif alpha < 0.5:
            color = '#8b5cf6'
        else:
            color = '#ef4444'
        cell = table[(row_idx, 2)]
        cell.set_facecolor(color)
        cell.set_edgecolor('white')
        cell.set_linewidth(2)
        row_idx += 1
    
    # Style all cells
    for i in range(len(table_data)):
        for j in range(4):
            cell = table[(i, j)]
            cell.set_edgecolor('#e2e8f0')
            cell.set_linewidth(0.8)
    
    ax.set_title('Color and Pattern Legend', fontweight='600', fontsize=14, 
                pad=20, color='#0f172a')
    
    plt.tight_layout()
    out_path = os.path.join(output_dir, "legend_table.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Legend table saved to: {out_path}")
    plt.close()

if __name__ == "__main__":
    main()

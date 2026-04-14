# src/visualize.py
# PURPOSE: Additional visualizations — EDA, sensor trends, failure timeline

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)

plt.rcParams.update({
    'figure.dpi': 150,
    'font.size': 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def plot_class_distribution(df: pd.DataFrame):
    """Bar chart showing failure vs no-failure counts."""
    print("[INFO] Plotting class distribution...")

    counts = df['target'].value_counts()
    labels = ['No Failure', 'Failure']
    colors = ['#2196F3', '#F44336']

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, [counts[0], counts[1]], color=colors, width=0.5, edgecolor='white')

    for bar, count in zip(bars, [counts[0], counts[1]]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 50,
                f'{count:,}\n({count/len(df):.1%})',
                ha='center', fontsize=11)

    ax.set_title('Class Distribution — Failure vs No Failure', fontsize=13)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_ylim(0, max(counts[0], counts[1]) * 1.15)
    plt.tight_layout()
    plt.savefig("outputs/class_distribution.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("[INFO] Saved → outputs/class_distribution.png\n")


def plot_correlation_heatmap(df: pd.DataFrame):
    """Correlation heatmap of all numeric features."""
    print("[INFO] Plotting correlation heatmap...")

    num_df = df.select_dtypes(include=[np.number])
    corr = num_df.corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt='.2f',
        cmap='coolwarm', center=0, vmin=-1, vmax=1,
        ax=ax, square=True, linewidths=0.5,
        annot_kws={'size': 9}
    )
    ax.set_title('Feature Correlation Matrix', fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig("outputs/correlation_heatmap.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("[INFO] Saved → outputs/correlation_heatmap.png\n")


def plot_sensor_boxplots(df: pd.DataFrame):
    """Boxplots comparing sensor values for failed vs normal machines."""
    print("[INFO] Plotting sensor boxplots by failure class...")

    sensor_cols = ['air_temp', 'process_temp', 'rot_speed', 'torque', 'tool_wear']
    sensor_cols = [c for c in sensor_cols if c in df.columns]

    fig, axes = plt.subplots(1, len(sensor_cols), figsize=(14, 5))
    fig.suptitle('Sensor Values: Failed vs Normal Machines', fontsize=13, y=1.02)

    for ax, col in zip(axes, sensor_cols):
        data_0 = df[df['target'] == 0][col].dropna()
        data_1 = df[df['target'] == 1][col].dropna()

        bp = ax.boxplot([data_0, data_1],
                        labels=['Normal', 'Failure'],
                        patch_artist=True,
                        medianprops={'color': 'black', 'linewidth': 2})
        bp['boxes'][0].set_facecolor('#90CAF9')
        bp['boxes'][1].set_facecolor('#EF9A9A')

        ax.set_title(col.replace('_', ' ').title(), fontsize=10)
        ax.set_ylabel('Value (normalized)' if ax == axes[0] else '')

    plt.tight_layout()
    plt.savefig("outputs/sensor_boxplots.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("[INFO] Saved → outputs/sensor_boxplots.png\n")


def plot_failure_timeline(result_df: pd.DataFrame, n_samples: int = 300):
    """
    Timeline plot showing failure predictions over the first N records.
    Red markers = predicted failure. Blue line = failure probability.
    """
    print("[INFO] Plotting failure prediction timeline...")

    sample = result_df.head(n_samples).copy()
    sample['idx'] = range(len(sample))

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(sample['idx'], sample['failure_probability'],
            color='steelblue', lw=1.5, alpha=0.8, label='Failure Probability')
    ax.axhline(y=0.5, color='orange', linestyle='--', lw=1.2, label='Threshold (0.5)')
    ax.axhline(y=0.7, color='red', linestyle=':', lw=1.2, label='High Risk (0.7)')

    failures = sample[sample['predicted_failure'] == 1]
    ax.scatter(failures['idx'], failures['failure_probability'],
               color='red', s=60, zorder=5, label='Predicted Failure', marker='v')

    ax.set_xlabel('Record Index (Machine Reading)', fontsize=11)
    ax.set_ylabel('Failure Probability', fontsize=11)
    ax.set_title(f'Failure Prediction Timeline (First {n_samples} Records)', fontsize=13)
    ax.legend(fontsize=10, loc='upper right')
    ax.set_ylim(-0.05, 1.1)
    plt.tight_layout()
    plt.savefig("outputs/failure_timeline.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("[INFO] Saved → outputs/failure_timeline.png\n")


def run_full_eda(df: pd.DataFrame):
    """Run all EDA plots in sequence."""
    print("\n[INFO] Running full Exploratory Data Analysis...\n")
    plot_class_distribution(df)
    plot_correlation_heatmap(df)
    plot_sensor_boxplots(df)
    print("[INFO] EDA complete. Outputs saved in outputs/\n")

"""Plotting utilities. Uses default matplotlib styling for portability."""
from pathlib import Path
import matplotlib.pyplot as plt


def save_barh(df, label_col: str, value_col: str, xlabel: str, output_path: str | Path, title: str | None = None, ascending=True):
    plot_df = df.sort_values(value_col, ascending=ascending)
    plt.figure(figsize=(9, 5))
    plt.barh(plot_df[label_col], plot_df[value_col])
    plt.xlabel(xlabel)
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()

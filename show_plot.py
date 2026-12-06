import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os
import sys

"""
        Usage:
            python show_reward_plot.py --log_file [log file] [--statistic {reward,accuracy}]
"""

# Maps each --statistic choice to (column name, y-axis label, title label)
STATISTICS = {
    "reward":   ("reward",         "Mean reward",         "reward"),
    "accuracy": ("exact_accuracy", "Mean exact accuracy", "exact accuracy"),
}


def main():
    # Set up the argument parser
    parser = argparse.ArgumentParser(description="Plot a GRPO training curve from a JSONL log file.")
    # Required --log_file flag (replaces the old positional argument)
    parser.add_argument("--log_file", required=True, help="Path to the .jsonl log file")
    # Which statistic to plot
    parser.add_argument(
        "--statistic",
        choices=list(STATISTICS.keys()),
        default="reward",
        help="Statistic to plot: 'reward' (default) or 'accuracy' (plots 'exact_accuracy')",
    )

    args = parser.parse_args()

    # Check if the file exists
    if not os.path.exists(args.log_file):
        print(f"Error: The file '{args.log_file}' was not found.")
        sys.exit(1)

    # Load the data
    df = pd.read_json(args.log_file, lines=True)

    column, ylabel, title_label = STATISTICS[args.statistic]

    # Check that the requested column exists in the log
    if column not in df.columns:
        print(f"Error: Column '{column}' not found in '{args.log_file}'. "
              f"Available columns: {list(df.columns)}")
        sys.exit(1)

    # Plotting logic
    plt.plot(df["step"], df[column], marker="o", markersize=3)
    plt.xlabel("Optimizer step")
    plt.ylabel(ylabel)
    plt.title(f"GRPO {title_label} over training\n({args.log_file})")
    plt.tight_layout()

    # Display the plot
    plt.show()


if __name__ == "__main__":
    main()

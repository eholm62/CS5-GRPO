"""
show_eval_dist.py: display reward or exact-match accuracy distribution from evaluation jsonl logs.

    python show_eval_dist.py --log_file base_eval.jsonl --statistic reward
    python show_eval_dist.py --log_file base_eval.jsonl trained_eval.jsonl --statistic accuracy
"""
import argparse, json
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--log_file", nargs="+", required=True, help="One or more .jsonl evaluation log files to plot")
p.add_argument("--statistic", choices=["reward", "accuracy"], required=True, help="Statistic to display: 'reward' or 'accuracy'")
args = p.parse_args()

label_name = "Reward" if args.statistic == "reward" else "Exact Match Accuracy"

plt.figure(figsize=(8, 5))
print(f"\n{'File':<30} | {'N':>5} | {'Mean Reward':>12} | {'Exact Acc':>10}")
print("-" * 66)

n_files = len(args.log_file)
bar_width = 0.6 / n_files

for idx, path in enumerate(args.log_file):
    with open(path, encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]
    rewards = [d["reward"] for d in data]
    exacts = [d["exact"] for d in data]
    n = len(data)
    mean_r = sum(rewards) / n if n else 0.0
    mean_e = sum(exacts) / n if n else 0.0
    print(f"{path:<30} | {n:>5d} | {mean_r:>12.3f} | {mean_e:>10.3f}")

    if args.statistic == "reward":
        plt.hist(rewards, bins=20, alpha=0.6, label=path, edgecolor="black")
    else:
        c0 = sum(1 for x in exacts if x < 0.5)
        c1 = sum(1 for x in exacts if x >= 0.5)
        offset = (idx - (n_files - 1) / 2) * bar_width
        plt.bar([0 + offset, 1 + offset], [c0, c1], width=bar_width, alpha=0.75,
                label=path, edgecolor="black")

if args.statistic == "accuracy":
    plt.xticks([0, 1], ["Incorrect", "Correct"])

plt.xlabel(label_name)
plt.ylabel("Count")
plt.title(f"{label_name} Distribution")
if n_files > 1:
    plt.legend()
plt.tight_layout()
plt.show()

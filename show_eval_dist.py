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

key = "reward" if args.statistic == "reward" else "exact"
label_name = "Reward" if args.statistic == "reward" else "Exact Match Accuracy"
bins = 20 if args.statistic == "reward" else 10

plt.figure(figsize=(8, 5))
print(f"\n{'File':<30} | {'N':>5} | {'Mean Reward':>12} | {'Exact Acc':>10}")
print("-" * 66)

for path in args.log_file:
    with open(path, encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]
    rewards = [d["reward"] for d in data]
    exacts = [d["exact"] for d in data]
    vals = rewards if key == "reward" else exacts
    n = len(data)
    mean_r = sum(rewards) / n if n else 0.0
    mean_e = sum(exacts) / n if n else 0.0
    mean_val = mean_r if key == "reward" else mean_e
    print(f"{path:<30} | {n:>5d} | {mean_r:>12.3f} | {mean_e:>10.3f}")
    plt.hist(vals, bins=bins, alpha=0.6, label=f"{path} (mean={mean_val:.3f})", edgecolor="black")

plt.xlabel(label_name)
plt.ylabel("Count")
plt.title(f"{label_name} Distribution")
plt.legend()
plt.tight_layout()
plt.show()
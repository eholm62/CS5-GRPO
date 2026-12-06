"""
analyze_run.py: short, paste-able summary of a GRPO run.

    python analyze_run.py                      # reads reward_log.jsonl + samples_log.jsonl
    python analyze_run.py --last 500           # sample stats from the last 500 steps only
    python analyze_run.py --prefix trl_        # for logs written with --log_prefix trl_
"""
import argparse, json, re
from collections import defaultdict
from train_grpo import expected_words, count_char, _PUNCT_CLASS

p = argparse.ArgumentParser()
p.add_argument("--prefix", default="")
p.add_argument("--last", type=int, default=500, help="steps at the end used for sample stats")
p.add_argument("--first", type=int, default=300, help="steps at the start used for comparison")
a = p.parse_args()

def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")

# ---------- 1. curves from reward_log.jsonl (10-step averages) ----------
log = load(a.prefix + "reward_log.jsonl")
max_step = max(r["step"] for r in log)
n_win = 8
w = max_step / n_win
print(f"== reward_log: {len(log)} entries, last step {max_step} ==")
keys = ["reward", "exact_accuracy", "entropy", "kl", "frac_reward_zero_std", "clipped_ratio", "mean_length", "grad_norm"]
print("steps        " + " ".join(f"{k[:10]:>10}" for k in keys))
for i in range(n_win):
    rows = [r for r in log if i * w < r["step"] <= (i + 1) * w]
    print(f"{int(i*w):>5}-{int((i+1)*w):<6} " + " ".join(f"{mean([r.get(k) for r in rows]):10.3f}" for k in keys))

# ---------- 2. per-completion stats from samples_log.jsonl ----------
try:
    samples = load(a.prefix + "samples_log.jsonl")
except FileNotFoundError:
    print("\n(no samples_log.jsonl, skipping per-sample stats)")
    raise SystemExit
last_step = max(s["step"] for s in samples)

def section(name, ss):
    print(f"\n== {name}: {len(ss)} completions ==")
    print(f"exact acc {mean([s['exact'] for s in ss]):.3f} | reward {mean([s['reward'] for s in ss]):.3f} | "
          f"no/bad tag (<=0.01) {mean([s['reward'] <= 0.011 for s in ss]):.3f}")

    # how wrong are the wrong final answers?
    wrong = [s for s in ss if s["answer"] is not None and s["answer"] != s["expected"]]
    if wrong:
        d = [s["answer"] - s["expected"] for s in wrong]
        print(f"wrong answers: {len(wrong)} | off by 1: {mean([abs(x)==1 for x in d]):.2f} | "
              f"too high: {mean([x>0 for x in d]):.2f} | too low: {mean([x<0 for x in d]):.2f}")

    # accuracy by sentence length and by true total
    for label, keyf, buckets in [
        ("words", lambda s: s["n_words"], [(1,1),(2,3),(4,6),(7,9),(10,99)]),
        ("true total", lambda s: s["expected"], [(0,0),(1,1),(2,3),(4,6),(7,99)]),
    ]:
        parts = []
        for lo, hi in buckets:
            b = [s for s in ss if keyf(s) is not None and lo <= keyf(s) <= hi]
            if b:
                parts.append(f"{lo}-{hi}: {mean([s['exact'] for s in b]):.2f} (n={len(b)})")
        print(f"exact acc by {label:<10} " + " | ".join(parts))

    # per-word counting accuracy, split by the TRUE count in that word
    per = defaultdict(lambda: [0, 0, 0, 0])  # true_count -> [n, correct, over, under]
    missing = 0
    for s in ss:
        text = s["completion"]
        pos = 0
        for wd in expected_words(s["text_used"]):
            m = re.compile(r"(?<![\w-])" + re.escape(wd) + _PUNCT_CLASS + r"\s*=\s*(\d+)", re.I).search(text, pos)
            if not m:
                missing += 1
                continue
            pos = m.end()
            t = min(count_char(wd, s["letter_used"]), 3)
            v = int(m.group(1))
            c = per[t]
            c[0] += 1; c[1] += v == count_char(wd, s["letter_used"])
            c[2] += v > count_char(wd, s["letter_used"]); c[3] += v < count_char(wd, s["letter_used"])
    print("per-word accuracy by true count in the word:")
    for t in sorted(per):
        n, ok, over, under = per[t]
        print(f"   true={'3+' if t==3 else t}: acc {ok/n:.3f}  over {over/n:.3f}  under {under/n:.3f}  (n={n})")
    print(f"   words missing from scratchpad: {missing}")

section(f"first {a.first} steps", [s for s in samples if s["step"] <= a.first])
section(f"last {a.last} steps", [s for s in samples if s["step"] > last_step - a.last])

# a few typical failures from the end of training
fails = [s for s in samples if s["step"] > last_step - a.last and s["exact"] == 0][-6:]
print("\n== example failures (end of training) ==")
for s in fails:
    print(f"[{s['letter_used']}] '{s['text_used']}' (true {s['expected']}) -> {s['completion'].strip()[:160]!r}")

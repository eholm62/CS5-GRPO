"""
analyze_run.py: short, paste-able summary of a GRPO run.

    python analyze_run.py                               # reward_log.jsonl + samples_log.jsonl
    python analyze_run.py --prefix smoke_ --first 20 --last 20
"""
import argparse, json
from collections import defaultdict
import train_grpo as T

p = argparse.ArgumentParser()
p.add_argument("--prefix", default="")
p.add_argument("--first", type=int, default=300, help="first N steps for the 'before' sample stats")
p.add_argument("--last", type=int, default=500, help="last N steps for the 'after' sample stats")
p.add_argument("--hours", type=float, default=8.0, help="target run length for the step estimate")
a = p.parse_args()


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


# ---------- 1. curves ----------
log = load(a.prefix + "reward_log.jsonl")
max_step = max(r["step"] for r in log)
n_win = min(8, len(log))
w = max_step / n_win
keys = ["reward", "exact_accuracy", "entropy", "kl", "frac_reward_zero_std",
        "clipped_ratio", "mean_length", "grad_norm", "extra_rounds"]
print(f"== reward_log: {len(log)} entries, last step {max_step} ==")
print("steps        " + " ".join(f"{k[:10]:>10}" for k in keys))
for i in range(n_win):
    rows = [r for r in log if i * w < r["step"] <= (i + 1) * w]
    print(f"{int(i*w):>5}-{int((i+1)*w):<6} " + " ".join(f"{mean([r.get(k) for r in rows]):10.3f}" for k in keys))

timed = [r for r in log if r.get("elapsed_s")]
if len(timed) >= 2:
    tail = timed[len(timed) // 2:] if len(timed) >= 4 else timed   # skip warm-up
    sps = (tail[-1]["elapsed_s"] - tail[0]["elapsed_s"]) / max(tail[-1]["step"] - tail[0]["step"], 1)
    print(f"\nspeed: {sps:.2f} s/optimizer step  ->  steps for {a.hours:g} h: {int(a.hours * 3600 / sps)}"
          f"  (later steps can be slower if completions get longer or extra_rounds rises)")

# ---------- 2. per-completion stats (first rollout round only) ----------
try:
    samples = [s for s in load(a.prefix + "samples_log.jsonl") if s.get("round", 0) == 0]
except FileNotFoundError:
    raise SystemExit("\n(no samples_log.jsonl)")
last_step = max(s["step"] for s in samples)


def section(name, ss):
    print(f"\n== {name}: {len(ss)} completions ==")
    print(f"exact acc {mean([s['exact'] for s in ss]):.3f} | reward {mean([s['reward'] for s in ss]):.3f} | "
          f"no/bad tag (<=0.01) {mean([s['reward'] <= 0.011 for s in ss]):.3f}")
    wrong = [s for s in ss if s["answer"] is not None and s["answer"] != s["expected"]]
    if wrong:
        d = [s["answer"] - s["expected"] for s in wrong]
        print(f"wrong answers: {len(wrong)} | off by 1: {mean([abs(x) == 1 for x in d]):.2f} | "
              f"too high: {mean([x > 0 for x in d]):.2f} | too low: {mean([x < 0 for x in d]):.2f}")
    for label, keyf, buckets in [
        ("words", lambda s: s["n_words"], [(1, 1), (2, 3), (4, 6), (7, 9), (10, 99)]),
        ("true total", lambda s: s["expected"], [(0, 0), (1, 1), (2, 3), (4, 6), (7, 99)]),
    ]:
        parts = []
        for lo, hi in buckets:
            b = [s for s in ss if keyf(s) is not None and lo <= keyf(s) <= hi]
            if b:
                parts.append(f"{lo}-{hi}: {mean([s['exact'] for s in b]):.2f} (n={len(b)})")
        print(f"exact acc by {label:<10} " + " | ".join(parts))

    per = defaultdict(lambda: [0, 0, 0, 0])            # true -> n, correct, over, under
    spell = defaultdict(lambda: [0, 0])                 # status -> n, correct (letter-containing words)
    missing = 0
    for s in ss:
        scratch = T.TAG_RE.sub("", s["completion"])
        for r in T.parse_scratchpad(scratch, s["text_used"], s["letter_used"]):
            if not r["found"]:
                missing += 1
                continue
            t = min(r["true"], 3)
            c = per[t]
            c[0] += 1; c[1] += r["said"] == r["true"]; c[2] += r["said"] > r["true"]; c[3] += r["said"] < r["true"]
            if r["true"] >= 1:
                spell[r["spell"]][0] += 1
                spell[r["spell"]][1] += r["said"] == r["true"]
    print("per-word accuracy by true count in the word:")
    for t in sorted(per):
        n, ok, over, under = per[t]
        print(f"   true={'3+' if t == 3 else t}: acc {ok/n:.3f}  over {over/n:.3f}  under {under/n:.3f}  (n={n})")
    tot = sum(v[0] for v in spell.values())
    if tot:
        print("letter-containing words, by spelling: " + " | ".join(
            f"{k}: {v[0]/tot:.0%} of words, acc {v[1]/v[0]:.2f}" for k, v in sorted(spell.items()) if v[0]))
    print(f"   words missing from scratchpad: {missing}")


section(f"first {a.first} steps", [s for s in samples if s["step"] <= a.first])
section(f"last {a.last} steps", [s for s in samples if s["step"] > last_step - a.last])

fails = [s for s in samples if s["step"] > last_step - a.last and s["exact"] == 0][-6:]
print("\n== example failures (end of run) ==")
for s in fails:
    print(f"[{s['letter_used']}] '{s['text_used']}' (true {s['expected']}) -> {s['completion'].strip()[:200]!r}")

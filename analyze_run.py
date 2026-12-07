"""
analyze_run.py: short, paste-able summary of a GRPO run.

    python analyze_run.py                      # reads reward_log.jsonl (or .json) + samples_log.jsonl
    python analyze_run.py --last 100           # sample stats from the last 100 steps only
    python analyze_run.py --prefix trl_        # for logs written with --log_prefix trl_
"""
import argparse, json, os
from collections import defaultdict
from train_grpo import expected_words, count_char, parse_scratchpad, spelling_ok, TAG_RE

p = argparse.ArgumentParser()
p.add_argument("--prefix", default="")
p.add_argument("--log", default=None, help="reward log path (default: <prefix>reward_log.jsonl, falls back to .json)")
p.add_argument("--samples", default=None, help="samples log path (default: <prefix>samples_log.jsonl)")
p.add_argument("--last", type=int, default=100, help="steps at the end used for sample stats")
p.add_argument("--first", type=int, default=50, help="steps at the start used for comparison")
a = p.parse_args()


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def resolve(path, default):
    if path:
        return path
    if not os.path.exists(default) and os.path.exists(default[:-1]):   # .jsonl -> .json
        return default[:-1]
    return default


# ---------- 1. curves from the reward log ----------
log = load(resolve(a.log, a.prefix + "reward_log.jsonl"))
max_step = max(r["step"] for r in log)
n_win = 8
w = max_step / n_win
print(f"== reward_log: {len(log)} entries, last step {max_step} ==")
keys = ["reward", "exact_accuracy", "entropy", "kl", "frac_reward_zero_std", "kept_groups_frac",
        "mean_length", "clipped_ratio", "grad_norm", "learning_rate", "sec_per_step"]
short = ["reward", "exact_acc", "entropy", "kl", "zero_std", "kept", "length", "truncated",
         "grad_norm", "lr", "s/step"]
print("steps        " + " ".join(f"{k:>10}" for k in short))
for i in range(n_win):
    rows = [r for r in log if i * w < r["step"] <= (i + 1) * w]
    cells = []
    for k in keys:
        v = mean([r.get(k) for r in rows])
        cells.append(f"{v:10.2e}" if k == "learning_rate" and v == v else f"{v:10.3f}")
    print(f"{int(i*w):>5}-{int((i+1)*w):<6} " + " ".join(cells))
dead = mean([(r.get("grad_norm") or 0) < 0.03 for r in log if r.get("grad_norm") is not None])
print(f"logged steps with grad_norm < 0.03 (no learning signal): {dead:.1%}")

# ---------- 2. per-completion stats from samples_log.jsonl ----------
try:
    samples = load(resolve(a.samples, a.prefix + "samples_log.jsonl"))
except FileNotFoundError:
    print("\n(no samples_log.jsonl, skipping per-sample stats)")
    raise SystemExit
last_step = max(s["step"] for s in samples)


def section(name, ss):
    if not ss:
        return
    print(f"\n== {name}: {len(ss)} completions ==")
    print(f"exact acc {mean([s['exact'] for s in ss]):.3f} | reward {mean([s['reward'] for s in ss]):.3f} | "
          f"no/bad tag (<=0.01) {mean([s['reward'] <= 0.011 for s in ss]):.3f}")

    # how wrong are the wrong final answers, and where does the error come from?
    wrong = [s for s in ss if s["answer"] is not None and s["answer"] != s["expected"]]
    if wrong:
        d = [s["answer"] - s["expected"] for s in wrong]
        carried = 0
        for s in wrong:
            vals = [e["value"] for e in parse_scratchpad(TAG_RE.sub("", s["completion"]), expected_words(s["text_used"]))]
            carried += all(v is not None for v in vals) and sum(vals) == s["answer"]
        print(f"wrong answers: {len(wrong)} | off by 1: {mean([abs(x)==1 for x in d]):.2f} | "
              f"too high: {mean([x>0 for x in d]):.2f} | too low: {mean([x<0 for x in d]):.2f} | "
              f"answer == sum of (wrong) word counts: {carried/len(wrong):.2f}")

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
    missing = n_spell = n_spell_ok = n_consistent = 0
    acc_by_spell = {True: [0, 0], False: [0, 0]}
    for s in ss:
        lu = s["letter_used"]
        for e in parse_scratchpad(TAG_RE.sub("", s["completion"]), expected_words(s["text_used"])):
            if e["value"] is None:
                missing += 1
                continue
            true = count_char(e["word"], lu)
            v = e["value"]
            c = per[min(true, 3)]
            c[0] += 1; c[1] += v == true; c[2] += v > true; c[3] += v < true
            if e["spelling"] is not None:
                n_spell += 1
                ok = spelling_ok(e["word"], e["spelling"])
                n_spell_ok += ok
                n_consistent += v == count_char(e["spelling"], lu)   # matches its OWN spelling
                acc_by_spell[ok][0] += 1; acc_by_spell[ok][1] += v == true
    print("per-word accuracy by true count in the word:")
    for t in sorted(per):
        n, ok, over, under = per[t]
        print(f"   true={'3+' if t==3 else t}: acc {ok/n:.3f}  over {over/n:.3f}  under {under/n:.3f}  (n={n})")
    print(f"   words missing from scratchpad: {missing}")
    if n_spell:
        print(f"spelled words: {n_spell} | spelling correct {n_spell_ok/n_spell:.3f} | "
              f"count matches own spelling {n_consistent/n_spell:.3f}")
        for k in (True, False):
            if acc_by_spell[k][0]:
                print(f"   count acc when spelling {'correct' if k else 'wrong  '}: "
                      f"{acc_by_spell[k][1]/acc_by_spell[k][0]:.3f} (n={acc_by_spell[k][0]})")


section(f"first {a.first} steps", [s for s in samples if s["step"] <= a.first])
section(f"last {a.last} steps", [s for s in samples if s["step"] > last_step - a.last])

# a few typical failures from the end of training
fails = [s for s in samples if s["step"] > last_step - a.last and s["exact"] == 0][-6:]
print("\n== example failures (end of training) ==")
for s in fails:
    print(f"[{s['letter_used']}] '{s['text_used']}' (true {s['expected']}) -> {s['completion'].strip()[:200]!r}")

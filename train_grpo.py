"""
Train Qwen2.5 to count letters with GRPO, using the custom grpo.py (default) or TRL.

Smoke test first (prints sec/step so you can size the overnight run):
    python train_grpo.py --csv letter_counting_dataset.csv --max_steps 20 --log_prompts
Overnight run:
    python train_grpo.py --csv letter_counting_dataset.csv --log_prompts
Reproduce the previous setup (plain "word=N" scratchpad, 2 prompts/step, KL 0.01):
    python train_grpo.py --csv letter_counting_dataset.csv --scratchpad plain --grad_accum 2 \
        --beta 0.01 --learning_rate 1.5e-5 --top_p 0.95 --dynamic_sampling false --max_steps 3400
Same run on TRL instead (for A/B comparisons; no dynamic sampling there):
    python train_grpo.py --csv letter_counting_dataset.csv --trainer trl
"""
import os

# ROCm: enable the AOTriton flash / mem-efficient SDPA kernels. Without this, SDPA falls
# back to the math kernel, which stores the full attention matrix in every layer.
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
# (expandable_segments isn't supported on ROCm. On NVIDIA, export PYTORCH_ALLOC_CONF yourself.)

import argparse
import csv
import dataclasses
import json
import random
import re
import time
import traceback
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import datasets
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback


# --------------------------------------------------------------------------- #
# Prompt format (module level so eval scripts import exactly the same prompt)
# --------------------------------------------------------------------------- #
SCRATCHPAD_MODES = ("spell", "plain")

SYSTEM_INSTRUCTIONS = {
    # Original format: the model must count letters inside a token it cannot see into.
    "plain": (
        "Count how many times the target letter appears (case-insensitive) by checking "
        "each word one by one, writing the count for each word, and then summing them "
        "inside <answer=N>. Do not write code. Example: Count 'a' in 'banana cat dog'. "
        "banana=3, cat=1, dog=0. <answer=4>\n"
    ),
    # Spelled format: writing the letters out turns each word into single-letter tokens,
    # so counting becomes reading the model's own output instead of guessing.
    "spell": (
        "Count how many times the target letter appears (case-insensitive). Go through "
        "the words one by one: write the word, spell it letter by letter in parentheses, "
        "then write how many times the target letter appears in it. Finally write the sum "
        "inside <answer=N>. Do not write code. Example: Count 'a' in 'banana cat dog'. "
        "banana (b-a-n-a-n-a) = 3, cat (c-a-t) = 1, dog (d-o-g) = 0. <answer=4>\n"
    ),
}
# No trailing space: Qwen's tokenizer attaches the space to the NEXT word (" heard"),
# so a prompt ending in a space forces unusual space-less first tokens.
PROMPT_SUFFIX = "\nWord counts:"
DEFAULT_MAX_COMPLETION = {"plain": 96, "spell": 256}


def format_prompt(raw_prompt: str, scratchpad: str = "spell") -> str:
    return SYSTEM_INSTRUCTIONS[scratchpad] + raw_prompt + PROMPT_SUFFIX


# --------------------------------------------------------------------------- #
# Reward
# --------------------------------------------------------------------------- #
PUNCT = ".,;:!?'\"()[]{}"
_PUNCT_CLASS = r"[.,;:!?'\"()\[\]{}]*"
_SPELL_GROUP = r"(?:\s*\(([^()=\n]{1,300})\))?"          # optional "(b-a-n-a-n-a)"
TAG_RE = re.compile(r"<answer=(\d+)>")
ANY_PAIR_RE = re.compile(r"[\w'-]+" + _PUNCT_CLASS + r"\s*=\s*\d+")
_SPELLING_RE = re.compile(r"[^\W_](?:[\s,'\u2019-]+[^\W_])*")  # letters separated by - , ' or spaces


def count_char(text: str, char: str) -> int:
    """Case-insensitive count of *char* in *text*."""
    return text.lower().count(char.lower())


def completion_text(completion) -> str:
    if isinstance(completion, list):
        return "".join(m.get("content", "") if isinstance(m, dict) else str(m)
                       for m in completion)
    return str(completion)


def expected_words(text_used: str) -> List[str]:
    """Words the scratchpad must list: edge punctuation stripped, punctuation-only tokens skipped."""
    words = []
    for tok in text_used.split():
        w = tok.strip(PUNCT)
        if any(ch.isalnum() for ch in w):
            words.append(w)
    return words


@lru_cache(maxsize=65536)
def _word_pair_re(word: str):
    # (?<![\w-]): not inside a longer word (also blocks "machine-independent" for "independent")
    return re.compile(r"(?<![\w-])" + re.escape(word) + _PUNCT_CLASS + _SPELL_GROUP
                      + r"\s*=\s*(\d+)", re.IGNORECASE)


def _alnum(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def spelling_ok(word: str, spelling: Optional[str]) -> bool:
    """True if *spelling* is the word's letters, one at a time, separated (b-a-n-a-n-a)."""
    if spelling is None:
        return False
    s = spelling.strip()
    return bool(_SPELLING_RE.fullmatch(s)) and _alnum(s) == _alnum(word)


def parse_scratchpad(text: str, words: List[str]) -> List[Dict[str, Any]]:
    """In-order 'word [(spelling)] = N' entries. value/spelling are None if not found."""
    out, pos = [], 0
    for w in words:
        m = _word_pair_re(w).search(text, pos)
        if m is None:
            out.append({"word": w, "value": None, "spelling": None})
            continue
        pos = m.end()
        out.append({"word": w, "value": int(m.group(2)), "spelling": m.group(1)})
    return out


def score_completion(text: str, text_used: str, letter: str,
                     scratchpad: str = "spell") -> Tuple[float, Dict[str, Any]]:
    """
    Gated-jackpot reward (max 1.00):
      0.00  no / multiple <answer=N> tags          [return]
      0.01  tag before any word=N work             [return]
      0.05  format: one tag, after scratchpad work
      0.05  completeness: every word listed in order, no extra word=N pairs
      0.30  scratchpad, per word (n words):
              plain: 0.30/n for the correct count
              spell: 0.20/n for the correct count + 0.10/n for a correct spelling
      0.10  addition: complete AND sum(word counts) == answer
      0.50  jackpot: answer correct AND addition holds
      0.02  lucky guess: answer correct without addition
     -0.20  tail penalty: more than 3 characters after the tag
    "exact" = answer correct AND addition holds (same definition in both modes).
    The parser accepts both formats, so plain-mode scores are identical to before.
    """
    info: Dict[str, Any] = {"exact": 0.0, "answer": None, "expected": None, "spelled": None}
    try:
        expected = count_char(text_used, letter)
    except Exception:
        return 0.0, info
    info["expected"] = expected

    matches = list(TAG_RE.finditer(text))
    if len(matches) != 1:
        return 0.0, info
    tag = matches[0]
    answer = int(tag.group(1))
    info["answer"] = answer

    first_eq = text.find("=")
    if first_eq == -1 or tag.start() <= first_eq:
        return 0.01, info

    format_score = 0.05
    words = expected_words(text_used)
    n = len(words)
    scratch = TAG_RE.sub("", text)
    total_pairs = len(ANY_PAIR_RE.findall(scratch))
    found = [p for p in parse_scratchpad(scratch, words) if p["value"] is not None]

    w_count, w_spell = (0.20, 0.10) if scratchpad == "spell" else (0.30, 0.0)
    scratch_score, n_spelled = 0.0, 0
    for p in found:
        if p["value"] == count_char(p["word"], letter):
            scratch_score += w_count / n
        if spelling_ok(p["word"], p["spelling"]):
            n_spelled += 1
            scratch_score += w_spell / n
    scratch_score = min(scratch_score, 0.30)
    info["spelled"] = n_spelled / n if n else None

    complete = n > 0 and len(found) == n and total_pairs == n
    adds_up = complete and sum(p["value"] for p in found) == answer
    completeness = 0.05 if complete else 0.0
    addition = 0.10 if adds_up else 0.0
    accuracy = 0.0
    if answer == expected:
        accuracy = 0.50 if adds_up else 0.02

    total = format_score + completeness + scratch_score + addition + accuracy
    if len(text[tag.end():].strip()) > 3:
        total = max(total - 0.20, 0.0)

    info["exact"] = 1.0 if (answer == expected and adds_up) else 0.0
    return min(total, 1.0), info


def make_exact_accuracy(scratchpad: str):
    def exact_accuracy(completions, text_used, letter_used, **_: Any) -> List[float]:
        """Logging-only metric (reward weight 0): 1.0 if answer correct and the scratchpad adds up."""
        return [score_completion(completion_text(c), tu, lu, scratchpad)[1]["exact"]
                for c, tu, lu in zip(completions, text_used, letter_used)]
    return exact_accuracy  # __name__ stays "exact_accuracy" -> log key rewards/exact_accuracy/mean


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def _first(logs, *keys):
    for k in keys:
        if k in logs and logs[k] is not None:
            return _num(logs[k])
    return None


class RewardLoggerCallback(TrainerCallback):
    """One JSON line per logging step (averages since the last log) for plotting curves."""

    def __init__(self, log_path: str):
        self._fh = open(log_path, "w", encoding="utf-8")
        self._t0 = None
        self._step0 = 0

    def on_train_begin(self, args, state, control, **kwargs):
        self._t0, self._step0 = time.time(), state.global_step

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "reward" not in logs:
            return
        now = time.time()
        sps = None
        if self._t0 is not None and state.global_step > self._step0:
            sps = (now - self._t0) / (state.global_step - self._step0)
        self._t0, self._step0 = now, state.global_step
        entry = {
            "step": state.global_step,
            "epoch": round(state.epoch, 4) if state.epoch is not None else None,
            "reward": _first(logs, "reward"),
            "reward_std": _first(logs, "reward_std"),
            "exact_accuracy": _first(logs, "rewards/exact_accuracy/mean"),
            "loss": _first(logs, "loss"),
            "grad_norm": _first(logs, "grad_norm"),
            "learning_rate": _first(logs, "learning_rate"),
            "kl": _first(logs, "kl"),
            "entropy": _first(logs, "entropy"),
            "frac_reward_zero_std": _first(logs, "frac_reward_zero_std"),
            "kept_groups_frac": _first(logs, "dyn/kept_groups_frac"),
            "sampling_rounds": _first(logs, "dyn/sampling_rounds"),
            "mean_length": _first(logs, "completions/mean_length", "completion_length"),
            "clipped_ratio": _first(logs, "completions/clipped_ratio"),
            "sec_per_step": round(sps, 2) if sps is not None else None,
            "max_mem_gb": (round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None),
        }
        self._fh.write(json.dumps(entry) + "\n")
        self._fh.flush()
        if sps is not None:
            print(f"[timing] {sps:.1f} s/optimizer step at step {state.global_step} | "
                  f"peak VRAM {entry['max_mem_gb']} GB")


    def on_train_end(self, args, state, control, **kwargs):
        self._fh.close()


class TimeLimitCallback(TrainerCallback):
    """Stop cleanly (and still save) after max_hours of training."""

    def __init__(self, max_hours: float):
        self.max_s = max_hours * 3600.0
        self.t0 = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.t0 = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if self.t0 is not None and time.time() - self.t0 > self.max_s:
            print(f"\nTime limit reached at step {state.global_step}; stopping.")
            control.should_training_stop = True


class SampleLogger(TrainerCallback):
    """One JSON line per completion, for per-prompt analysis and scatter plots."""

    def __init__(self, path: str):
        self._fh = open(path, "w", encoding="utf-8")
        self.step = 0

    def on_step_begin(self, args, state, control, **kwargs):
        self.step = state.global_step + 1

    def log_batch(self, text_used, letter_used, texts, rewards, infos):
        for i, (tu, lu, t, r, info) in enumerate(zip(text_used, letter_used, texts, rewards, infos)):
            self._fh.write(json.dumps({
                "step": self.step, "idx": i, "text_used": tu, "letter_used": lu,
                "expected": info.get("expected"), "answer": info.get("answer"),
                "n_words": len(expected_words(tu)), "reward": round(float(r), 4),
                "exact": info.get("exact", 0.0), "spelled": info.get("spelled"),
                "completion": t,
            }) + "\n")
        self._fh.flush()

    def on_train_end(self, args, state, control, **kwargs):
        self._fh.close()


class ObservationBuffer:
    """Most recent batch, printed by PromptCompletionLoggerCallback at log time."""

    def __init__(self):
        self._batch = None

    def record(self, prompts, completions, rewards, exact):
        self._batch = (prompts, completions, rewards, exact)

    def take(self):
        b, self._batch = self._batch, None
        return b


class PromptCompletionLoggerCallback(TrainerCallback):
    def __init__(self, buffer: ObservationBuffer, num_generations: int):
        self.buffer = buffer
        self.g = num_generations

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "reward" not in logs:
            return
        batch = self.buffer.take()
        if batch is None:
            return
        prompts, completions, rewards, exact = batch
        sep = "=" * 70
        acc = sum(exact) / max(len(exact), 1)
        print(f"\n{sep}\n  OBSERVATION @ step {state.global_step} | this group's exact acc: {acc:.1%}"
              f" (use rewards/exact_accuracy/mean for trends)\n{sep}")
        for i in range(0, len(completions), self.g):
            prompt = prompts[i] if prompts is not None and i < len(prompts) else "<unknown>"
            print(f"\n  --- Prompt {i // self.g + 1}: {prompt}")
            for j in range(self.g):
                idx = i + j
                if idx >= len(completions):
                    break
                mark = "✓" if exact[idx] > 0.5 else "✗"
                print(f"      [gen {j + 1}] {mark} reward={rewards[idx]:.3f} | "
                      f"{completion_text(completions[idx])}")
        print(f"{sep}\n")


def make_reward_wrapper(sample_logger: SampleLogger, buffer: ObservationBuffer = None,
                        scratchpad: str = "spell"):
    """Main training reward. Scores every completion once, logs it, and feeds the console observer."""

    def wrapper(completions, text_used, letter_used, prompts=None, **_: Any) -> List[float]:
        texts = [completion_text(c) for c in completions]
        rewards, infos = [], []
        for t, tu, lu in zip(texts, text_used, letter_used):
            r, info = score_completion(t, tu, lu, scratchpad)
            rewards.append(r)
            infos.append(info)
        sample_logger.log_batch(text_used, letter_used, texts, rewards, infos)
        if buffer is not None:
            buffer.record(prompts, completions, rewards, [i["exact"] for i in infos])
        return rewards

    wrapper.__name__ = "wrapper"  # keeps the log key "rewards/wrapper/mean"
    return wrapper


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_csv(path: str) -> List[Dict[str, str]]:
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for n, line in enumerate(reader):
            if n == 0 and line and line[0].strip().lower() == "prompt":
                continue  # header
            if not line or len(line) < 3:
                continue
            prompt, text_used, letter_used = (c.strip() for c in line[:3])
            if not prompt or not text_used or not letter_used:
                continue
            rows.append({"prompt": prompt, "text_used": text_used, "letter_used": letter_used})
    return rows


def write_csv(path: str, rows: List[Dict[str, str]]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "text_used", "letter_used"])
        for r in rows:
            w.writerow([r["prompt"], r["text_used"], r["letter_used"]])


def check_rows(rows: List[Dict[str, str]]):
    bad = [r for r in rows if len(r["letter_used"]) != 1 or not r["letter_used"].isalpha()]
    if bad:
        print(f"WARNING: {len(bad)} rows have letter_used that is not a single letter, "
              f"e.g. {bad[0]['letter_used']!r}. Those rewards will be wrong.")
    n_words = [len(expected_words(r["text_used"])) for r in rows]
    n_chars = [sum(len(w) for w in expected_words(r["text_used"])) for r in rows]
    totals = [count_char(r["text_used"], r["letter_used"]) for r in rows]
    print(f"Rows: {len(rows)} | words/row avg {sum(n_words) / len(n_words):.1f} "
          f"(max {max(n_words)}) | letters/row avg {sum(n_chars) / len(n_chars):.0f} "
          f"(max {max(n_chars)}) | answer avg {sum(totals) / len(totals):.2f} "
          f"(max {max(totals)}) | answer==0: {sum(t == 0 for t in totals) / len(totals):.0%}")
    return max(n_chars)


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #
def save_final_checkpoint(trainer, tokenizer, args, status: str) -> str:
    final_dir = os.path.join(args.output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    model = trainer.model
    is_peft = getattr(model, "peft_config", None) is not None
    if is_peft and args.save_merged:
        model.merge_and_unload().save_pretrained(final_dir, safe_serialization=True)
        print(f"Saved MERGED model to {final_dir} ({status})")
    else:
        trainer.save_model(final_dir)
        print(f"Saved {'LoRA adapter' if is_peft else 'model'} to {final_dir} ({status})")
    tokenizer.save_pretrained(final_dir)
    # eval_heldout.py reads scratchpad / max_completion_length from here
    with open(os.path.join(final_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(args), "status": status}, f, indent=2)
    for name in sorted(os.listdir(final_dir)):
        size_mb = os.path.getsize(os.path.join(final_dir, name)) / (1024 * 1024)
        print(f"  - {name:<40s} {size_mb:10.2f} MB")
    return final_dir


# --------------------------------------------------------------------------- #
# Args
# --------------------------------------------------------------------------- #
def str2bool(x: str) -> bool:
    if x.lower() in ("true", "1", "yes"):
        return True
    if x.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("Use true/false")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--trainer", choices=["custom", "trl"], default="custom",
                   help="custom = grpo.py (default), trl = trl.GRPOTrainer")
    p.add_argument("--output_dir", default="./grpo_checkpoints")
    p.add_argument("--log_prefix", default="", help="Prefix for reward_log.jsonl / samples_log.jsonl")

    p.add_argument("--scratchpad", choices=SCRATCHPAD_MODES, default="spell",
                   help="spell = 'banana (b-a-n-a-n-a) = 3' (default); plain = 'banana=3' (old format)")
    p.add_argument("--max_steps", type=int, default=600,
                   help="Optimizer steps. Run --max_steps 20 first and size this from the "
                        "printed s/step (e.g. 8 h * 3600 / s_per_step).")
    p.add_argument("--max_hours", type=float, default=0.0, help="Stop after this many hours (0 = off).")
    p.add_argument("--num_epochs", type=int, default=1, help="Used only if --max_steps -1.")

    p.add_argument("--batch_size", type=int, default=8,
                   help="COMPLETIONS per micro-step (multiple of num_generations). 8 = 1 prompt.")
    p.add_argument("--grad_accum", type=int, default=4,
                   help="Micro-steps per optimizer step = prompts per update (was 2).")
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--max_completion_length", type=int, default=None,
                   help="Default: 96 for plain, 256 for spell.")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=1.0,
                   help="1.0 = sample from exactly the distribution the loss uses.")
    p.add_argument("--top_k", type=int, default=0, help="0 = off (TRL default).")

    p.add_argument("--learning_rate", type=float, default=3e-5)
    p.add_argument("--min_lr_rate", type=float, default=0.1,
                   help="Cosine decays to this fraction of the LR instead of 0.")
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--beta", type=float, default=0.0,
                   help="KL coefficient. 0 skips the reference forward pass entirely.")
    p.add_argument("--scale_rewards", choices=["group", "batch", "none"], default="group")
    p.add_argument("--dynamic_sampling", type=str2bool, default=True,
                   help="Replace groups with identical rewards (no gradient) by fresh prompts.")
    p.add_argument("--max_resample_rounds", type=int, default=3)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.0,
                   help="0: dropout makes the trained log-probs differ from the sampling policy.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--logging_steps", type=int, default=5)

    p.add_argument("--holdout", type=int, default=300,
                   help="Rows held out of training and written to --holdout_csv for before/after eval.")
    p.add_argument("--holdout_csv", default="heldout_eval.csv")

    p.add_argument("--save_steps", type=int, default=100)
    p.add_argument("--save_total_limit", type=int, default=2)
    p.add_argument("--save_merged", action="store_true")
    p.add_argument("--use_lora", type=str2bool, default=True)
    p.add_argument("--log_prompts", action="store_true")

    p.add_argument("--gradient_checkpointing", type=str2bool, default=True,
                   help="Recompute activations in backward: far less VRAM for ~30%% more time.")
    p.add_argument("--logit_chunk", type=int, default=64,
                   help="Completion positions per lm_head chunk (custom trainer). Lower = less VRAM.")

    return p.parse_args()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    if args.batch_size % args.num_generations != 0:
        raise SystemExit("--batch_size must be a multiple of --num_generations (it counts completions).")
    if args.max_completion_length is None:
        args.max_completion_length = DEFAULT_MAX_COMPLETION[args.scratchpad]

    if args.trainer == "custom":
        from grpo import GRPOConfig, GRPOTrainer
    else:
        from trl import GRPOConfig, GRPOTrainer
    print(f"Trainer: {args.trainer} | scratchpad: {args.scratchpad} | "
          f"prompts/update: {args.batch_size // args.num_generations * args.grad_accum}")

    # --- Data --------------------------------------------------------------- #
    rows = load_csv(args.csv)
    if not rows:
        raise SystemExit("No rows found in CSV.")
    if args.holdout > 0:
        if args.holdout >= len(rows):
            raise SystemExit("--holdout is larger than the dataset.")
        idx = list(range(len(rows)))
        random.Random(args.seed).shuffle(idx)        # same seed -> same held-out rows as before
        held = [rows[i] for i in idx[:args.holdout]]
        rows = [rows[i] for i in idx[args.holdout:]]
        write_csv(args.holdout_csv, held)
        print(f"Held out {len(held)} rows -> {args.holdout_csv} (never trained on)")
    max_letters = check_rows(rows)
    if args.scratchpad == "spell" and max_letters * 2.5 > args.max_completion_length:
        print(f"Note: the longest row has {max_letters} letters; spelled scratchpads may need "
              f"more than --max_completion_length {args.max_completion_length}. "
              f"Watch completions/clipped_ratio.")
    for r in rows:
        r["prompt"] = format_prompt(r["prompt"], args.scratchpad)
    dataset = datasets.Dataset.from_list(rows)

    # --- Model & tokenizer ---------------------------------------------------- #
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=None,
    ).to(device)

    # Qwen's generation_config.json ships temperature 0.7, top_p 0.8, top_k 20 and a
    # repetition penalty above 1. Pin our values so both trainers sample exactly what
    # they compute log-probs for.
    gc = model.generation_config
    gc.do_sample = True
    gc.temperature = args.temperature
    gc.top_p = args.top_p
    gc.top_k = args.top_k
    gc.repetition_penalty = 1.0
    print(f"Sampling: temperature={gc.temperature} top_p={gc.top_p} "
          f"top_k={gc.top_k or 'off'} repetition_penalty={gc.repetition_penalty}")

    peft_config = None
    if args.use_lora:
        from peft import LoraConfig
        peft_config = LoraConfig(
            r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )

    # --- Config --------------------------------------------------------------- #
    warmup_steps = max(int(round(args.warmup_ratio * args.max_steps)), 0) if args.max_steps > 0 else 0
    cfg = dict(
        output_dir=args.output_dir,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": args.min_lr_rate},
        warmup_steps=warmup_steps,
        max_grad_norm=1.0,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        beta=args.beta,
        seed=args.seed,
        report_to=[],
        bf16=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=None if args.save_total_limit < 0 else args.save_total_limit,
        logging_steps=args.logging_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    fields = {f.name for f in dataclasses.fields(GRPOConfig)}
    if "reward_weights" not in fields:
        raise SystemExit("This GRPOConfig has no reward_weights; exact_accuracy would leak into the reward.")
    cfg["reward_weights"] = [1.0, 0.0]    # exact_accuracy is logged only
    optional = {"top_k": args.top_k, "repetition_penalty": 1.0, "mask_truncated_completions": False}
    if args.trainer == "custom":          # TRL's versions of these differ in type/meaning
        optional.update(scale_rewards=args.scale_rewards,
                        dynamic_sampling=args.dynamic_sampling,
                        max_resample_rounds=args.max_resample_rounds,
                        logit_chunk=args.logit_chunk)
    elif args.dynamic_sampling:
        print("Note: dynamic sampling is only implemented in the custom trainer.")
    for k, v in optional.items():
        if k in fields:
            cfg[k] = v
        else:
            print(f"Note: {args.trainer} GRPOConfig has no '{k}'; skipping it.")
    grpo_config = GRPOConfig(**cfg)

    # --- Logging / reward ------------------------------------------------------ #
    reward_logger = RewardLoggerCallback(f"{args.log_prefix}reward_log.jsonl")
    sample_logger = SampleLogger(f"{args.log_prefix}samples_log.jsonl")
    callbacks = [reward_logger, sample_logger]
    if args.max_hours > 0:
        callbacks.append(TimeLimitCallback(args.max_hours))
    obs_buffer = None
    if args.log_prompts:
        obs_buffer = ObservationBuffer()
        callbacks.append(PromptCompletionLoggerCallback(obs_buffer, args.num_generations))
    reward_func = make_reward_wrapper(sample_logger, obs_buffer, args.scratchpad)

    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=dataset,
        reward_funcs=[reward_func, make_exact_accuracy(args.scratchpad)],
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=callbacks,
    )

    # --- Train ------------------------------------------------------------------ #
    status = "completed"
    try:
        trainer.train()
    except KeyboardInterrupt:
        status = "interrupted"
        print("\nInterrupted. Saving current weights...")
    except Exception:
        status = "crashed"
        traceback.print_exc()
        print("\nTraining crashed. Trying to save current weights...")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    try:
        save_final_checkpoint(trainer, tokenizer, args, status)
    except Exception:
        traceback.print_exc()
        print(f"Final save failed. Latest periodic checkpoint is under {args.output_dir}/checkpoint-*")
    print(f"\nLogs: {args.log_prefix}reward_log.jsonl, {args.log_prefix}samples_log.jsonl | status: {status}")
    if status == "crashed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

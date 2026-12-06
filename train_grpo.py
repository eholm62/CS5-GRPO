"""
Train Qwen2.5 to count letters with GRPO, using the custom grpo.py (default) or TRL.

Two scratchpad formats (--format):
  spell  (default)  banana(b a n a n a)=3, cat(c a t)=1, dog=0. <answer=4>
                    Words that contain the letter are spelled out, so the model can see
                    doubled letters that the tokenizer hides inside one token.
  plain             banana=3, cat=1, dog=0. <answer=4>   (last night's format)

Smoke test (~10 min):
    python train_grpo.py --csv letter_counting_dataset.csv --max_steps 60 --logging_steps 5 \
        --log_prefix smoke_ --output_dir ./smoke_ckpt --save_steps 100000 --log_prompts
    python analyze_run.py --prefix smoke_ --first 20 --last 20
Overnight: set --max_steps from the "steps for 8 h" line that analyze_run.py prints.
"""
import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import argparse
import csv
import dataclasses
import json
import random
import re
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import datasets
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback


# --------------------------------------------------------------------------- #
# Prompt format (module level so the eval/analysis scripts use exactly the same thing)
# --------------------------------------------------------------------------- #
PLAIN_INSTRUCTION = (
    "Count how many times the target letter appears (case-insensitive) by checking "
    "each word one by one, writing the count for each word, and then summing them "
    "inside <answer=N>. Do not write code. Example: Count 'a' in 'banana cat dog'. "
    "banana=3, cat=1, dog=0. <answer=4>\n"
)
SPELL_INSTRUCTION = (
    "Count how many times the target letter appears (case-insensitive). Check each word "
    "one by one: if a word contains the target letter, spell it out letter by letter in "
    "parentheses before its count; otherwise just write its count. Then write the total "
    "inside <answer=N>. Do not write code. Example: Count 'a' in 'banana cat dog'. "
    "banana(b a n a n a)=3, cat(c a t)=1, dog=0. <answer=4>\n"
)
PROMPT_SUFFIX = "\nWord counts:"   # no trailing space (Qwen attaches spaces to the next word)

FORMAT = "spell"                   # set from --format in main(); eval scripts set it too


def format_prompt(raw_prompt: str, fmt: Optional[str] = None) -> str:
    fmt = fmt or FORMAT
    instr = SPELL_INSTRUCTION if fmt == "spell" else PLAIN_INSTRUCTION
    return instr + raw_prompt + PROMPT_SUFFIX


# --------------------------------------------------------------------------- #
# Reward
# --------------------------------------------------------------------------- #
# Per-word weights: a correct count on a word with 2+ copies of the letter is worth this
# much more than a correct count on a word with 0 or 1 (those were 45% of all word errors).
HARD_WEIGHT = 2.0
# Spell format only: share of a word's credit kept when a word that contains the letter
# has the right count but no spelling ("none"), or a spelling that doesn't match ("bad").
SPELL_FACTOR = {"ok": 1.0, "none": 0.6, "bad": 0.3}

PUNCT = ".,;:!?'\"()[]{}"
_SEP_PUNCT = r"[.,;:!?'\"]*"                       # allowed between a word and "=" ("jump!=0")
_SPELL_GROUP = r"(?:\s*\(([^()=<>\n]*)\))?"         # optional "(j a z z)"
TAG_RE = re.compile(r"<answer=(\d+)>")
ANY_PAIR_RE = re.compile(r"[\w'-]+" + _SEP_PUNCT + r"(?:\s*\([^()=<>\n]*\))?\s*=\s*\d+")


def count_char(text: str, char: str) -> int:
    return text.lower().count(char.lower())


def completion_text(completion) -> str:
    if isinstance(completion, list):
        return "".join(m.get("content", "") if isinstance(m, dict) else str(m) for m in completion)
    return str(completion)


def expected_words(text_used: str) -> List[str]:
    """Words the scratchpad must list: edge punctuation stripped, punctuation-only tokens skipped."""
    out = []
    for tok in text_used.split():
        w = tok.strip(PUNCT)
        if any(ch.isalnum() for ch in w):
            out.append(w)
    return out


def _alnum(s: str) -> str:
    return "".join(ch for ch in s if ch.isalnum()).lower()


def spelling_status(inner: Optional[str], word: str) -> str:
    """'ok' = one character per item, matching the word exactly. 'jazz(jazz)' is NOT ok."""
    if inner is None:
        return "none"
    parts = [p for p in re.split(r"[\s\-,.'’]+", inner.strip()) if p]
    if parts and all(len(p) == 1 for p in parts) and "".join(parts).lower() == _alnum(word):
        return "ok"
    return "bad"


def parse_scratchpad(scratch: str, text_used: str, letter: str) -> List[Dict[str, Any]]:
    """Find each expected word (in order) in the scratchpad. Used by the reward AND analyze_run.py."""
    rows, pos = [], 0
    for w in expected_words(text_used):
        row = {"word": w, "true": count_char(w, letter), "said": None, "spell": "none", "found": False}
        m = re.compile(r"(?<![\w-])" + re.escape(w) + _SEP_PUNCT + _SPELL_GROUP + r"\s*=\s*(\d+)",
                       re.IGNORECASE).search(scratch, pos)
        if m:
            row.update(found=True, said=int(m.group(2)), spell=spelling_status(m.group(1), w))
            pos = m.end()
        rows.append(row)
    return rows


def word_weight(true_count: int) -> float:
    return HARD_WEIGHT if true_count >= 2 else 1.0


def score_completion(text: str, text_used: str, letter: str,
                     fmt: Optional[str] = None) -> Tuple[float, Dict[str, Any]]:
    """
    Gated-jackpot reward (max 1.00):
      0.00  no / multiple <answer=N> tags            [return]
      0.01  tag before any word=N work               [return]
      0.05  format: one tag, after the scratchpad
      0.05  completeness: every word listed in order, no extra word=N pairs
      0.30  scratchpad: weighted share of words with the correct count
            (2+-copy words weigh HARD_WEIGHT; in spell format, letter-containing words
             also need a correct spelling for full credit, see SPELL_FACTOR)
      0.10  addition: complete AND sum(word counts) == answer
      0.50  jackpot: answer correct AND addition holds
      0.02  lucky guess: answer correct without addition
     -0.20  tail penalty: more than 3 characters after the tag
    info["exact"] = answer correct AND addition holds.
    """
    fmt = fmt or FORMAT
    info: Dict[str, Any] = {"exact": 0.0, "answer": None, "expected": None}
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

    scratch = TAG_RE.sub("", text)
    rows = parse_scratchpad(scratch, text_used, letter)
    n = len(rows)
    found = [r for r in rows if r["found"]]
    total_pairs = len(ANY_PAIR_RE.findall(scratch))

    wsum = sum(word_weight(r["true"]) for r in rows)
    credit = 0.0
    for r in found:
        if r["said"] == r["true"]:
            f = 1.0
            if fmt == "spell" and r["true"] >= 1:
                f = SPELL_FACTOR[r["spell"]]
            credit += word_weight(r["true"]) * f
    scratch_score = 0.30 * credit / wsum if wsum else 0.0

    complete = n > 0 and len(found) == n and total_pairs == n
    adds_up = complete and sum(r["said"] for r in found) == answer
    accuracy = (0.50 if adds_up else 0.02) if answer == expected else 0.0
    total = 0.05 + (0.05 if complete else 0.0) + scratch_score + (0.10 if adds_up else 0.0) + accuracy
    if len(text[tag.end():].strip()) > 3:
        total = max(total - 0.20, 0.0)

    info["exact"] = 1.0 if (answer == expected and adds_up) else 0.0
    return min(total, 1.0), info


def reward_accuracy(completions, text_used, letter_used, **_: Any) -> List[float]:
    return [score_completion(completion_text(c), tu, lu)[0]
            for c, tu, lu in zip(completions, text_used, letter_used)]


def exact_accuracy(completions, text_used, letter_used, **_: Any) -> List[float]:
    """Logging-only metric (reward weight 0)."""
    return [score_completion(completion_text(c), tu, lu)[1]["exact"]
            for c, tu, lu in zip(completions, text_used, letter_used)]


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
    """One JSON line per logging step for plotting curves."""

    def __init__(self, log_path: str):
        self._fh = open(log_path, "w", encoding="utf-8")
        self._t0 = None

    def on_train_begin(self, args, state, control, **kwargs):
        self._t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "reward" not in logs:
            return
        entry = {
            "step": state.global_step,
            "elapsed_s": round(time.time() - self._t0, 1) if self._t0 else None,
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
            "mean_length": _first(logs, "completions/mean_length", "completion_length"),
            "clipped_ratio": _first(logs, "completions/clipped_ratio"),
            "extra_rounds": _first(logs, "dynamic/extra_rounds"),
            "informative_groups": _first(logs, "dynamic/informative_groups"),
        }
        self._fh.write(json.dumps(entry) + "\n")
        self._fh.flush()

    def on_train_end(self, args, state, control, **kwargs):
        self._fh.close()


class SampleLogger(TrainerCallback):
    """One JSON line per completion, for per-prompt analysis and scatter plots."""

    def __init__(self, path: str):
        self._fh = open(path, "w", encoding="utf-8")
        self.step = 0

    def on_step_begin(self, args, state, control, **kwargs):
        self.step = state.global_step + 1

    def log_batch(self, text_used, letter_used, texts, rewards, infos, rollout_round=0):
        for i, (tu, lu, t, r, info) in enumerate(zip(text_used, letter_used, texts, rewards, infos)):
            self._fh.write(json.dumps({
                "step": self.step, "round": rollout_round, "idx": i,
                "text_used": tu, "letter_used": lu,
                "expected": info.get("expected"), "answer": info.get("answer"),
                "n_words": len(expected_words(tu)), "reward": round(float(r), 4),
                "exact": info.get("exact", 0.0), "completion": t,
            }) + "\n")
        self._fh.flush()

    def on_train_end(self, args, state, control, **kwargs):
        self._fh.close()


class ObservationBuffer:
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


def make_reward_wrapper(sample_logger: SampleLogger, buffer: Optional[ObservationBuffer] = None):
    """Main training reward. Scores each completion once, logs it, feeds the console observer.
    rollout_round > 0 means a dynamic-sampling refill round (grpo.py only)."""

    def wrapper(completions, text_used, letter_used, prompts=None, rollout_round=0, **_: Any):
        texts = [completion_text(c) for c in completions]
        rewards, infos = [], []
        for t, tu, lu in zip(texts, text_used, letter_used):
            r, info = score_completion(t, tu, lu)
            rewards.append(r)
            infos.append(info)
        sample_logger.log_batch(text_used, letter_used, texts, rewards, infos, rollout_round)
        if buffer is not None and rollout_round == 0:
            buffer.record(prompts, completions, rewards, [i["exact"] for i in infos])
        return rewards

    wrapper.__name__ = "wrapper"
    return wrapper


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_csv(path: str) -> List[Dict[str, str]]:
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for n, line in enumerate(csv.reader(f)):
            if n == 0 and line and line[0].strip().lower() == "prompt":
                continue
            if not line or len(line) < 3:
                continue
            prompt, text_used, letter_used = (c.strip() for c in line[:3])
            if prompt and text_used and letter_used:
                rows.append({"prompt": prompt, "text_used": text_used, "letter_used": letter_used})
    return rows


def write_csv(path: str, rows: List[Dict[str, str]]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "text_used", "letter_used"])
        for r in rows:
            w.writerow([r["prompt"], r["text_used"], r["letter_used"]])


def is_hard(row: Dict[str, str]) -> bool:
    """True if some word contains the target letter 2+ times."""
    return any(count_char(w, row["letter_used"]) >= 2 for w in expected_words(row["text_used"]))


def check_rows(rows: List[Dict[str, str]]):
    bad = [r for r in rows if len(r["letter_used"]) != 1 or not r["letter_used"].isalpha()]
    if bad:
        print(f"WARNING: {len(bad)} rows have letter_used that is not a single letter, "
              f"e.g. {bad[0]['letter_used']!r}. Those rewards will be wrong.")
    n_words = [len(expected_words(r["text_used"])) for r in rows]
    totals = [count_char(r["text_used"], r["letter_used"]) for r in rows]
    print(f"Rows: {len(rows)} | words/row avg {sum(n_words) / len(n_words):.1f} (max {max(n_words)}) | "
          f"answer avg {sum(totals) / len(totals):.2f} (max {max(totals)}) | "
          f"answer==0: {sum(t == 0 for t in totals) / len(totals):.0%} | "
          f"rows with a 2+-copy word: {sum(map(is_hard, rows)) / len(rows):.0%}")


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
    p.add_argument("--trainer", choices=["custom", "trl"], default="custom")
    p.add_argument("--format", choices=["spell", "plain"], default="spell")
    p.add_argument("--init_adapter", default=None,
                   help="Continue training an existing LoRA adapter (e.g. ./grpo_checkpoints/final).")
    p.add_argument("--output_dir", default="./grpo_checkpoints")
    p.add_argument("--log_prefix", default="")

    p.add_argument("--max_steps", type=int, default=2400,
                   help="Optimizer steps. Re-derive from analyze_run.py's 'steps for 8 h' after the smoke test.")
    p.add_argument("--num_epochs", type=int, default=1, help="Used only if --max_steps -1.")

    p.add_argument("--batch_size", type=int, default=8, help="COMPLETIONS per micro-step. 8 = 1 prompt.")
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--max_completion_length", type=int, default=None,
                   help="Token CAP (not a target). Default 128 for spell, 96 for plain.")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--dynamic_sampling_rounds", type=int, default=2,
                   help="custom trainer only: extra generation rounds per micro-step to replace groups "
                        "where all 8 answers scored the same (they give no gradient). 0 = off.")

    p.add_argument("--learning_rate", type=float, default=1.5e-5)
    p.add_argument("--min_lr_ratio", type=float, default=0.1,
                   help="Cosine decays to this fraction of the peak LR instead of 0. 0 = plain cosine.")
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--logging_steps", type=int, default=10)

    p.add_argument("--holdout", type=int, default=300)
    p.add_argument("--holdout_csv", default="heldout_eval.csv")
    p.add_argument("--hard_oversample", type=int, default=1,
                   help="Extra copies of training rows that contain a 2+-copy word. 0 = off.")

    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--save_total_limit", type=int, default=2)
    p.add_argument("--save_merged", action="store_true")
    p.add_argument("--use_lora", type=str2bool, default=True)
    p.add_argument("--log_prompts", action="store_true")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    global FORMAT
    args = parse_args()
    FORMAT = args.format
    if args.max_completion_length is None:
        args.max_completion_length = 128 if args.format == "spell" else 96
    if args.batch_size % args.num_generations != 0:
        raise SystemExit("--batch_size must be a multiple of --num_generations (it counts completions).")

    if args.trainer == "custom":
        from grpo import GRPOConfig, GRPOTrainer
    else:
        from trl import GRPOConfig, GRPOTrainer
    print(f"Trainer: {args.trainer} | format: {args.format} | max_completion_length: {args.max_completion_length}")

    # --- Data --------------------------------------------------------------- #
    rows = load_csv(args.csv)
    if not rows:
        raise SystemExit("No rows found in CSV.")
    if args.holdout > 0:
        if args.holdout >= len(rows):
            raise SystemExit("--holdout is larger than the dataset.")
        idx = list(range(len(rows)))
        random.Random(args.seed).shuffle(idx)      # same CSV + seed -> same held-out rows as before
        held = [rows[i] for i in idx[:args.holdout]]
        rows = [rows[i] for i in idx[args.holdout:]]
        write_csv(args.holdout_csv, held)
        print(f"Held out {len(held)} rows -> {args.holdout_csv} (never trained on)")
    check_rows(rows)
    if args.hard_oversample > 0:
        hard = [r for r in rows if is_hard(r)]
        rows = rows + [dict(r) for r in hard for _ in range(args.hard_oversample)]
        print(f"Oversampled {len(hard)} rows with a 2+-copy word x{args.hard_oversample} -> {len(rows)} training rows")
    for r in rows:
        r["prompt"] = format_prompt(r["prompt"])
    dataset = datasets.Dataset.from_list(rows)

    # --- Model & tokenizer ---------------------------------------------------- #
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=None,
    ).to(device)

    # Pin sampling settings (Qwen's generation_config.json ships temp 0.7 / top_p 0.8 / top_k 20 / rep. penalty).
    gc = model.generation_config
    gc.do_sample = True
    gc.temperature = args.temperature
    gc.top_p = args.top_p
    gc.top_k = args.top_k
    gc.repetition_penalty = 1.0
    print(f"Sampling: temperature={gc.temperature} top_p={gc.top_p} top_k={gc.top_k or 'off'} "
          f"repetition_penalty={gc.repetition_penalty}")

    peft_config = None
    if args.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        print(f"Continuing from adapter {args.init_adapter} (KL reference = base model)")
    elif args.use_lora:
        from peft import LoraConfig
        peft_config = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )

    # --- Config --------------------------------------------------------------- #
    cfg = dict(
        output_dir=args.output_dir,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        learning_rate=args.learning_rate,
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
    )
    if args.min_lr_ratio > 0:
        cfg["lr_scheduler_type"] = "cosine_with_min_lr"
        cfg["lr_scheduler_kwargs"] = {"min_lr_rate": args.min_lr_ratio}
    else:
        cfg["lr_scheduler_type"] = "cosine"

    fields = {f.name for f in dataclasses.fields(GRPOConfig)}
    if "reward_weights" not in fields:
        raise SystemExit("This GRPOConfig has no reward_weights; exact_accuracy would leak into the reward.")
    cfg["reward_weights"] = [1.0, 0.0]
    optional = {"top_k": args.top_k, "repetition_penalty": 1.0,
                "dynamic_sampling_rounds": args.dynamic_sampling_rounds}
    for k, v in optional.items():
        if k in fields:
            cfg[k] = v
        elif k == "dynamic_sampling_rounds" and v:
            print("Note: this trainer has no dynamic sampling; zero-variance groups will be wasted.")
    grpo_config = GRPOConfig(**cfg)

    # --- Logging / reward ------------------------------------------------------ #
    reward_logger = RewardLoggerCallback(f"{args.log_prefix}reward_log.jsonl")
    sample_logger = SampleLogger(f"{args.log_prefix}samples_log.jsonl")
    callbacks = [reward_logger, sample_logger]
    obs_buffer = None
    if args.log_prompts:
        obs_buffer = ObservationBuffer()
        callbacks.append(PromptCompletionLoggerCallback(obs_buffer, args.num_generations))
    reward_func = make_reward_wrapper(sample_logger, obs_buffer)

    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=dataset,
        reward_funcs=[reward_func, exact_accuracy],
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

"""
Train a small model with GRPO (from-scratch grpo.py, TRL-compatible interface) to answer
character-count questions.

Usage:
    CUDA_VISIBLE_DEVICES=0 python train_grpo.py --csv letter_counting_dataset.csv
    CUDA_VISIBLE_DEVICES=0 python train_grpo.py --csv data.csv --max_steps 4000 --temperature 1.2
"""

import argparse
import csv
import functools
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import datasets
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from grpo import GRPOConfig, GRPOTrainer


# --------------------------------------------------------------------------- #
# Prompt formatting (shared with eval_heldout.py so train/eval prompts match)
# --------------------------------------------------------------------------- #
SYSTEM_INSTRUCTION = (
    "Count how many times the target letter appears (case-insensitive) by checking each word "
    "one by one, writing word=count for each word, and then writing the total inside <answer=N>. "
    "Separate entries with a single space. Do not use commas, newlines, or spaces around '='. "
    "Do not write code. Example: Count 'a' in 'banana cat dog'. banana=3 cat=1 dog=0 <answer=4>\n"
)


def format_prompt(prompt: str) -> str:
    """Exact prompt string used for training (and imported by eval_heldout.py)."""
    return SYSTEM_INSTRUCTION + prompt + "\nWord counts: "


# --------------------------------------------------------------------------- #
# Reward logging callback
# --------------------------------------------------------------------------- #
class RewardLoggerCallback(TrainerCallback):
    """Appends a JSON line per logging step for later plotting / analyze_run.py."""

    def __init__(self, log_path: str):
        self.log_path = log_path
        self._fh = open(log_path, "w", encoding="utf-8")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        entry = {
            "step": state.global_step,
            "epoch": round(state.epoch, 4) if state.epoch is not None else None,
            "reward": logs.get("reward"),
            "exact_accuracy": logs.get("rewards/exact_accuracy/mean"),
            "loss": logs.get("loss"),
            "learning_rate": logs.get("learning_rate"),
            "kl": logs.get("kl"),
            "clip_ratio": logs.get("clip_ratio"),                      # PPO ratio-clip fraction
            "entropy": logs.get("entropy"),
            "grad_norm": logs.get("grad_norm"),
            "frac_reward_zero_std": logs.get("frac_reward_zero_std"),
            "clipped_ratio": logs.get("completions/clipped_ratio"),    # truncated at max length
            "mean_length": logs.get("completions/mean_length"),
        }
        if entry["reward"] is not None:
            self._fh.write(json.dumps(entry) + "\n")
            self._fh.flush()

    def on_train_end(self, args, state, control, **kwargs):
        self._fh.close()


# --------------------------------------------------------------------------- #
# Per-completion sample log (samples_log.jsonl, read by analyze_run.py)
# --------------------------------------------------------------------------- #
class SampleLogger:
    """Writes one JSON line per sampled completion, tagged with the optimizer step."""

    def __init__(self, path: str):
        self._fh = open(path, "w", encoding="utf-8")
        self.step = 0

    def write(self, texts, text_used, letter_used, scored):
        for text, tu, lu, (rew, info) in zip(texts, text_used, letter_used, scored):
            self._fh.write(json.dumps({
                "step": self.step, "text_used": tu, "letter_used": lu,
                "expected": info["expected"], "answer": info["answer"], "n_words": info["n_words"],
                "reward": rew, "exact": info["exact"], "completion": text,
            }) + "\n")
        self._fh.flush()

    def close(self):
        if not self._fh.closed:
            self._fh.close()


class SampleStepCallback(TrainerCallback):
    """Keeps SampleLogger.step in sync with the optimizer step being computed."""

    def __init__(self, sample_logger: SampleLogger):
        self.sample_logger = sample_logger

    def on_step_begin(self, args, state, control, **kwargs):
        self.sample_logger.step = state.global_step + 1

    def on_train_end(self, args, state, control, **kwargs):
        self.sample_logger.close()


# --------------------------------------------------------------------------- #
# Optional prompt/completion observation
# --------------------------------------------------------------------------- #
class ObservationBuffer:
    """Holds the most recent (prompts, completions, rewards, exact_matches) batch so a
    TrainerCallback can print it at logging time."""
    def __init__(self):
        self._batch = None
    def record(self, prompts, completions, rewards, exact_matches=None):
        self._batch = (prompts, completions, rewards, exact_matches)
    def take(self):
        batch = self._batch
        self._batch = None
        return batch


class PromptCompletionLoggerCallback(TrainerCallback):
    """Prints the input prompts and all sampled completions at each logging step."""
    def __init__(self, buffer: "ObservationBuffer", num_generations: int):
        self.buffer = buffer
        self.num_generations = num_generations

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "reward" not in logs:
            return
        batch = self.buffer.take()
        if batch is None:
            return
        prompts, completions, rewards, exact_matches = batch
        self._print(state.global_step, prompts, completions, rewards, exact_matches)

    @staticmethod
    def _completion_text(completion) -> str:
        return _completion_text(completion)

    def _print(self, step, prompts, completions, rewards, exact_matches=None):
        n = len(completions)
        g = self.num_generations
        sep = "=" * 70
        acc_str = ""
        if exact_matches:
            acc = sum(exact_matches) / len(exact_matches)
            acc_str = f" | Batch Exact Acc: {acc:.1%}"
        print(f"\n{sep}\n  OBSERVATION @ step {step}{acc_str}\n{sep}")
        for i in range(0, n, g):
            prompt = prompts[i] if (prompts is not None and i < len(prompts)) else "<unknown>"
            print(f"\n  --- Prompt {i // g + 1}: {prompt}")
            for j in range(g):
                idx = i + j
                if idx >= n:
                    break
                text = self._completion_text(completions[idx])
                rw = rewards[idx] if (rewards is not None and idx < len(rewards)) else "?"
                mark = "✓" if (exact_matches and idx < len(exact_matches) and exact_matches[idx] > 0.5) else "✗"
                print(f"      [gen {j + 1}] {mark} reward={rw} | {text}")
        print(f"{sep}\n")


def make_observing_reward(reward_fn, buffer: "ObservationBuffer"):
    """Wrap a reward fn so the (prompt, completion, reward) batch is captured
    for observation before delegating to the original reward fn."""
    @functools.wraps(reward_fn)
    def wrapper(**kwargs):
        rewards = reward_fn(**kwargs)
        exact_matches = exact_accuracy(**kwargs)   # explicit flag, no reward threshold
        buffer.record(kwargs.get("prompts"), kwargs.get("completions"), rewards, exact_matches)
        return rewards
    return wrapper


def make_sample_logging_reward(sample_logger: SampleLogger):
    """reward_accuracy that also writes every completion to samples_log.jsonl."""
    @functools.wraps(reward_accuracy)
    def wrapper(completions, text_used, letter_used, **_: Any):
        texts = [_completion_text(c) for c in completions]
        scored = [score_completion(t, tu, lu) for t, tu, lu in zip(texts, text_used, letter_used)]
        sample_logger.write(texts, text_used, letter_used, scored)
        return [s[0] for s in scored]
    return wrapper


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_csv(path: str) -> List[Dict[str, str]]:
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        reader = csv.reader(sample)
        first_line = next(reader, None)
        has_header = first_line and first_line[0].strip().lower() == "prompt"

        f.seek(0)
        reader = csv.reader(f)
        if has_header:
            next(reader, None)
        for line in reader:
            if not line or len(line) < 3:
                continue
            prompt, text_used, letter_used = (c.strip() for c in line[:3])
            if not prompt or not text_used or not letter_used:
                continue
            rows.append({
                "prompt": prompt,
                "text_used": text_used,
                "letter_used": letter_used,
            })
    return rows


# --------------------------------------------------------------------------- #
# Reward function
# --------------------------------------------------------------------------- #
# Punctuation allowed around a word (stripped from input tokens, allowed between word and "=").
_PUNCT_CHARS = ".,;:!?'\"()[]{}\u201c\u201d\u2018\u2019\u00ab\u00bb\u2026\u2014\u2013-"
_PUNCT_CLASS = r"[.,;:!?'\"()\[\]{}\u201c\u201d\u2018\u2019\u00ab\u00bb\u2026\u2014\u2013-]*"

_TAG_RE = re.compile(r"<answer=(\d+)>")
# Generic word=N pair (used for the "no extra pairs" completeness check).
_ANY_PAIR_RE = re.compile(r"[\w'-]+" + _PUNCT_CLASS + r"\s*=\s*\d+")
# Target format, checked on the stripped completion: "w1=N w2=N ... <answer=N>"
_STRICT_RE = re.compile(r"[^\s=,<>]+=\d+(?: [^\s=,<>]+=\d+)* <answer=\d+>")
# Disallowed whitespace in the scratchpad: runs of spaces, newlines/tabs, spaces around '='.
_BAD_WS_RE = re.compile(r"\s{2,}|[\t\r\n\f\v]|\s=|=\s")

# Share of the scratchpad credit for words that actually contain the letter. The rest goes
# to words with count 0, so writing "=0" for every word earns at most 30% of it.
POS_SHARE = 0.70
COMMA_PENALTY = 0.02
WHITESPACE_PENALTY = 0.02


def count_char(text: str, char: str) -> int:
    """Count occurrences of *char* in *text* (case-insensitive)."""
    return text.lower().count(char.lower())


def expected_words(text_used: str) -> List[str]:
    """Words the scratchpad must contain, in order: whitespace tokens with surrounding
    punctuation stripped; pure-punctuation tokens (e.g. a lone dash) are dropped since
    they cannot contain a letter and the model would never write them."""
    out = []
    for tok in text_used.split():
        w = tok.strip(_PUNCT_CHARS)
        if w and any(ch.isalnum() for ch in w):
            out.append(w)
    return out


def _word_pair_re(word: str):
    return re.compile(r"(?<![\w-])" + re.escape(word) + _PUNCT_CLASS + r"\s*=\s*(\d+)", re.IGNORECASE)


def _completion_text(completion) -> str:
    if isinstance(completion, list):
        parts = []
        for msg in completion:
            parts.append(msg.get("content", "") if isinstance(msg, dict) else str(msg))
        return "".join(parts)
    return str(completion)


def score_completion(text: str, text_used: str, letter_used: str) -> Tuple[float, Dict[str, Any]]:
    """
    Score one completion. Returns (reward, info) where info has
    expected / answer / exact / n_words. Used by training, eval_heldout.py and the sample log.

    The jackpot requires EVERY per-word count to be correct (not just a sum that matches the
    answer), so wrong counts that happen to add up to the right total earn nothing extra.
    Per-word credit is split between words that contain the letter and words that do not,
    so "word=0" spam cannot earn most of the scratchpad reward.

      0.00  no / multiple / malformed tag            [immediate return]
      0.01  no word=N pairs before the tag           [immediate return]
      0.05  format: exactly "w=N w=N ... <answer=N>" (single spaces, no commas, no tail)
      0.05  completeness: every expected word found in order AND no extra word=N pairs
      0.30  scratchpad: 0.30 * word_acc
            word_acc = 0.7 * (letter-weighted accuracy on words containing the letter)
                     + 0.3 * (accuracy on words with count 0), scaled down by extra pairs
      0.10  addition: complete scratchpad sums to the answer (scaled by word_acc)
      0.50  jackpot: answer correct AND every word count correct AND addition holds (exact = 1)
     -0.02  any comma in the scratchpad
     -0.02  extra / missing whitespace (double spaces, newlines, spaces around '=')
     -0.20  tail penalty: substantial text after <answer=N>
    Total is floored at 0. Max = 1.00.
    """
    expected_total = count_char(text_used, letter_used)
    words = expected_words(text_used)
    n = len(words)
    info: Dict[str, Any] = {"expected": expected_total, "answer": None, "exact": 0.0, "n_words": n}

    # 1. Tag format
    matches = list(_TAG_RE.finditer(text))
    if len(matches) != 1:
        return 0.0, info
    tag = matches[0]
    answer_val = int(tag.group(1))
    info["answer"] = answer_val

    # Only text BEFORE the tag counts as scratchpad.
    scratchpad_text = text[:tag.start()]
    total_pairs = len(_ANY_PAIR_RE.findall(scratchpad_text))
    if total_pairs == 0:
        return 0.01, info  # tag without any word=N work

    format_score = 0.05 if _STRICT_RE.fullmatch(text.strip()) else 0.0

    # 2. Scratchpad: find each expected word in order (first match after the previous one)
    true_counts = [count_char(w, letter_used) for w in words]
    counts: List[Optional[int]] = [None] * n
    pos = 0
    for i, w in enumerate(words):
        m = _word_pair_re(w).search(scratchpad_text, pos)
        if m is None:
            continue
        counts[i] = int(m.group(1))
        pos = m.end()
    correct = [c is not None and c == t for c, t in zip(counts, true_counts)]

    # Balanced per-word accuracy
    pos_idx = [i for i in range(n) if true_counts[i] > 0]
    zero_idx = [i for i in range(n) if true_counts[i] == 0]
    pos_acc = (sum(true_counts[i] for i in pos_idx if correct[i]) /
               sum(true_counts[i] for i in pos_idx)) if pos_idx else None
    zero_acc = (sum(correct[i] for i in zero_idx) / len(zero_idx)) if zero_idx else None
    if pos_acc is None and zero_acc is None:
        word_acc = 0.0
    elif pos_acc is None:
        word_acc = zero_acc
    elif zero_acc is None:
        word_acc = pos_acc
    else:
        word_acc = POS_SHARE * pos_acc + (1.0 - POS_SHARE) * zero_acc
    if total_pairs > n > 0:  # extra / duplicated pairs dilute the credit
        word_acc *= n / total_pairs
    scratchpad_score = 0.30 * word_acc

    # 3. Completeness
    complete = n > 0 and all(c is not None for c in counts) and total_pairs == n
    completeness_score = 0.05 if complete else 0.0

    # 4. Addition (scaled so all-zero scratchpads summing to 0 earn little)
    addition_ok = complete and sum(counts) == answer_val
    addition_score = 0.10 * word_acc if addition_ok else 0.0

    # 5. Jackpot: every word correct, sums to the answer, answer correct
    exact = addition_ok and all(correct) and answer_val == expected_total
    accuracy_score = 0.50 if exact else 0.0
    info["exact"] = 1.0 if exact else 0.0

    total = (format_score + completeness_score + scratchpad_score
             + addition_score + accuracy_score)

    # 6. Penalties: commas, bad whitespace, tail after the tag
    core = scratchpad_text.lstrip()
    if "," in core:
        total -= COMMA_PENALTY
    if (_BAD_WS_RE.search(core) or not core.endswith(" ")
            or len(scratchpad_text) - len(core) > 1):   # allow at most one leading space
        total -= WHITESPACE_PENALTY
    tail = text[tag.end():].strip()
    if len(tail) > 3:
        total -= 0.20

    return max(total, 0.0), info


def reward_accuracy(
    completions: List[List[Dict[str, str]]],
    text_used: List[str],
    letter_used: List[str],
    **_: Any,
) -> List[float]:
    """GRPO reward for letter counting (see score_completion)."""
    return [score_completion(_completion_text(c), tu, lu)[0]
            for c, tu, lu in zip(completions, text_used, letter_used)]


def exact_accuracy(
    completions: List[List[Dict[str, str]]],
    text_used: List[str],
    letter_used: List[str],
    **_: Any,
) -> List[float]:
    """Zero-weight logging metric: 1.0 if the final answer AND every per-word count are correct."""
    return [score_completion(_completion_text(c), tu, lu)[1]["exact"]
            for c, tu, lu in zip(completions, text_used, letter_used)]


# --------------------------------------------------------------------------- #
# Final checkpoint saving
# --------------------------------------------------------------------------- #
def is_peft_model(model) -> bool:
    return hasattr(model, "peft_config") and model.peft_config is not None


def save_final_checkpoint(trainer, tokenizer, args, interrupted: bool = False) -> str:
    """Save the final trained weights to <output_dir>/final/ on this machine."""
    final_dir = os.path.join(args.output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)

    model = trainer.model
    tag = " (partial - training interrupted)" if interrupted else ""

    if is_peft_model(model):
        if args.save_merged:
            print(f"Merging LoRA adapter into base model{tag}...")
            merged = model.merge_and_unload()
            merged.save_pretrained(final_dir, safe_serialization=True)
            print(f"Saved MERGED full model (LoRA folded in) to {final_dir}")
        else:
            trainer.save_model(final_dir)
            print(f"Saved LoRA adapter to {final_dir} "
                  f"(use --save_merged for a full standalone model)")
    else:
        trainer.save_model(final_dir)
        print(f"Saved full model weights to {final_dir}{tag}")

    tokenizer.save_pretrained(final_dir)

    with open(os.path.join(final_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    print(f"Files in {final_dir}:")
    for name in sorted(os.listdir(final_dir)):
        size_mb = os.path.getsize(os.path.join(final_dir, name)) / (1024 * 1024)
        print(f"  - {name:<40s} {size_mb:10.2f} MB")
    return final_dir


# --------------------------------------------------------------------------- #
# Args
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="Path to the CSV data file.")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--output_dir", default="./grpo_checkpoints")

    # Training duration
    p.add_argument("--num_epochs", type=int, default=1,
                   help="Number of full passes over the dataset (ignored if --max_steps > 0).")
    p.add_argument("--max_steps", type=int, default=8000,
                   help="Stop after this many optimizer steps (-1 = use --num_epochs). "
                        "The cosine schedule is laid out over this length, so set it to the "
                        "length you actually intend to run.")

    # Batch / sampling
    p.add_argument("--batch_size", type=int, default=8,
                   help="TOTAL completions per micro-batch (TRL semantics). Prompts per "
                        "micro-batch = batch_size // num_generations.")
    p.add_argument("--grad_accum", type=int, default=1,
                   help="Gradient accumulation steps (more prompts per optimizer step, "
                        "same memory, proportionally slower per step).")
    p.add_argument("--num_generations", type=int, default=8,
                   help="Completions sampled per prompt (GRPO group size).")
    p.add_argument("--max_completion_length", type=int, default=96,
                   help="Max tokens in a generated completion.")
    p.add_argument("--temperature", type=float, default=1.1,
                   help="Sampling temperature. Try 1.0-1.3.")
    p.add_argument("--top_p", type=float, default=0.95,
                   help="Nucleus sampling cutoff. 0.9-1.0 typical for GRPO.")

    # Optimization
    p.add_argument("--learning_rate", type=float, default=1.5e-5,
                   help="Peak LR.")
    p.add_argument("--min_lr_ratio", type=float, default=0.1,
                   help="Cosine schedule floor as a fraction of peak LR (0.1 = decay to 10%%).")
    p.add_argument("--logging_steps", type=int, default=10,
                   help="Log reward every N optimizer steps.")

    # Saving
    p.add_argument("--save_total_limit", type=int, default=2,
                   help="Number of per-epoch checkpoints to keep under output_dir "
                        "(final model is always saved separately). -1 keeps all.")
    p.add_argument("--save_merged", action="store_true",
                   help="With --use_lora: merge the adapter into the base model "
                        "and save a full standalone checkpoint (no PEFT needed at inference).")

    # Misc
    p.add_argument("--use_lora", type=lambda x: x.lower() in ("true", "1") if x.lower() in ("true", "false", "1", "0") else (_ for _ in ()).throw(argparse.ArgumentTypeError("Use true/false/1/0")), default=True)
    p.add_argument("--log_prompts", action="store_true",
                   help="Print each input prompt and its sampled completions at "
                        "every logging step (default: off).")
    p.add_argument("--log_prefix", default="",
                   help="Prefix for reward_log.jsonl / samples_log.jsonl (matches analyze_run.py --prefix).")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()

    # --- Data ----------------------------------------------------------------- #
    rows = load_csv(args.csv)
    if not rows:
        raise SystemExit("No rows found in CSV.")
    for row in rows:
        row["prompt"] = format_prompt(row["prompt"])

    print(f"Loaded {len(rows)} rows from {args.csv}")
    dataset = datasets.Dataset.from_list(rows)

    # --- Model & tokenizer ------------------------------------------------------ #
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on device: {device}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=None,
    ).to(device)

    peft_config = None
    if args.use_lora:
        from peft import LoraConfig
        peft_config = LoraConfig(
            # dropout 0: the training forward pass then scores exactly the policy that
            # sampled the completions (sampling runs in eval mode with no dropout).
            r=16, lora_alpha=32, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )

    # --- GRPO config ------------------------------------------------------------ #
    grpo_config = GRPOConfig(
            output_dir=args.output_dir,
            num_generations=args.num_generations,
            max_completion_length=args.max_completion_length,
            temperature=args.temperature,
            top_p=args.top_p,
            learning_rate=args.learning_rate,
            lr_scheduler_type="cosine_with_min_lr",               # cosine to a floor, not 0
            lr_scheduler_kwargs={"min_lr_rate": args.min_lr_ratio},
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.num_epochs,
            max_steps=args.max_steps,
            beta=0.01,
            reward_weights=[1.0, 0.0],         # 1.0 for reward, 0.0 for exact_accuracy (logging only)
            report_to=[],
            bf16=True,
            remove_unused_columns=False,
            dataloader_num_workers=0,
            save_strategy="epoch",
            save_total_limit=args.save_total_limit,
            logging_steps=args.logging_steps,
        )

    # --- Logging ---------------------------------------------------------------- #
    reward_log_path = args.log_prefix + "reward_log.jsonl"
    samples_log_path = args.log_prefix + "samples_log.jsonl"
    sample_logger = SampleLogger(samples_log_path)
    callbacks = [RewardLoggerCallback(reward_log_path), SampleStepCallback(sample_logger)]

    reward_func = make_sample_logging_reward(sample_logger)
    if args.log_prompts:
        obs_buffer = ObservationBuffer()
        reward_func = make_observing_reward(reward_func, obs_buffer)
        callbacks.append(PromptCompletionLoggerCallback(obs_buffer, args.num_generations))

    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=dataset,
        eval_dataset=None,
        reward_funcs=[reward_func, exact_accuracy],
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=callbacks,
    )

    # --- Train (with best-effort save on interrupt) -------------------------------- #
    interrupted = False
    try:
        trainer.train()
    except KeyboardInterrupt:
        interrupted = True
        print("\nTraining interrupted — saving final weights before exiting...")
    finally:
        sample_logger.close()

    save_final_checkpoint(trainer, tokenizer, args, interrupted=interrupted)
    print(f"\nReward log:   {reward_log_path}\nSamples log:  {samples_log_path}")


if __name__ == "__main__":
    main()

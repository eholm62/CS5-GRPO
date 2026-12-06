"""
Train a small model with TRL's GRPOTrainer to answer character-count questions.

Usage:
    CUDA_VISIBLE_DEVICES=0 python train_grpo.py --csv letter_counting_dataset.csv
    CUDA_VISIBLE_DEVICES=0 python train_grpo.py --csv data.csv --max_steps 2000 --temperature 1.2
"""

import argparse
import csv
import json
import os
import re
from typing import Any, Dict, List

import datasets
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from grpo import GRPOConfig, GRPOTrainer


# --------------------------------------------------------------------------- #
# Reward logging callback
# --------------------------------------------------------------------------- #
class RewardLoggerCallback(TrainerCallback):
    """Appends a JSON line per logging step for later plotting."""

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
            "exact_accuracy": logs.get("rewards/exact_accuracy/mean"),  # <--- Logged to reward_log.jsonl!
            "loss": logs.get("loss"),
            "learning_rate": logs.get("learning_rate"),
            "kl": logs.get("kl"),
            "clip_ratio": logs.get("clip_ratio"),
            "entropy": logs.get("entropy"),
        }
        if entry["reward"] is not None:
            self._fh.write(json.dumps(entry) + "\n")
            self._fh.flush()

    def on_train_end(self, args, state, control, **kwargs):
        self._fh.close()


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
        if isinstance(completion, list):
            parts = []
            for msg in completion:
                if isinstance(msg, dict):
                    parts.append(msg.get("content", ""))
                else:
                    parts.append(str(msg))
            return "".join(parts)
        return str(completion)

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
    def wrapper(**kwargs):
        rewards = reward_fn(**kwargs)
        exact_matches = [1.0 if r > 0.55 else 0.0 for r in rewards]
        buffer.record(kwargs.get("prompts"), kwargs.get("completions"), rewards, exact_matches)
        return rewards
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
# Reward function (strictly binary)
# --------------------------------------------------------------------------- #
def count_char(text: str, char: str) -> int:
    """Count occurrences of *char* in *text* (case-insensitive)."""
    return text.lower().count(char.lower())


def reward_accuracy(
    completions: List[List[Dict[str, str]]],
    text_used: List[str],
    letter_used: List[str],
    **_: Any,
) -> List[float]:
    """
    GRPO reward for letter-counting tasks.

    Gated jackpot design: a truly correct final answer is only worth the full
    0.50 if the scratchpad counts actually sum to that answer. This prevents
    cheating by spamming word=0 pairs and guessing <answer=N>.

    Score components (max 1.00):
      0.05  format: exactly one <answer=N> tag, not early
      0.01  early tag (starts before char index 8)  [immediate return]
      0.00  no / multiple / malformed tag            [immediate return]

      0.05  completeness: exactly n_tokens word=N pairs AND all input tokens
            found in order
      0.30  scratchpad: 0.30/n per input token found in order with correct count
      0.10  addition: sum of all scratchpad counts == answer_val (all present)

      0.50  jackpot: answer_val == expected_total AND addition held
      0.02  lucky guess: answer_val == expected_total but addition did not hold

    Overall reward capped at 1.0.
    """
    tag_pattern = re.compile(r"<answer=(\d+)>")
    # Generic pattern to count ALL word=N pairs in the scratchpad (allows optional trailing punctuation before =)
    any_word_n_pattern = re.compile(r"[A-Za-z0-9'-]+[.,;:!?'\"()\[\]{}]*\s*=\s*\d+")


    rewards: List[float] = []

    for completion, tu, lu in zip(completions, text_used, letter_used):
        text = (
            completion[0]["content"]
            if isinstance(completion, list)
            else str(completion)
        )

        try:
            expected_total = count_char(tu, lu)
        except Exception:
            rewards.append(0.0)
            continue

        # ── 1. Tag format check ──────────────────────────────────────────
        matches = list(tag_pattern.finditer(text))
        if len(matches) != 1:
            # no / multiple / malformed tag
            rewards.append(0.0)
            continue

        answer_val = int(matches[0].group(1))

        first_eq = text.find("=")
        if first_eq == -1 or matches[0].start() <= first_eq:
            rewards.append(0.01) # Tag came before any word=N scratchpad work!
            continue


        format_score = 0.05

        # ── 2. Scratchpad work ───────────────────────────────────────────
        input_tokens = tu.split()
        n_tokens = len(input_tokens)

        scratchpad_text = tag_pattern.sub("", text)

        # Count ALL word=N pairs for the completeness check
        total_word_n_pairs = len(any_word_n_pattern.findall(scratchpad_text))

        scratchpad_score = 0.0
        scratchpad_counts: list[int] = []

        if n_tokens > 0:
            prev_end = 0
            per_token = 0.30 / n_tokens

            for token in input_tokens:
                clean_token = token.strip(".,;:!?'\"()[]{}")
                token_re = re.compile(
                    r"\b" + re.escape(clean_token) + r"[.,;:!?'\"()\[\]{}]*\s*=\s*(\d+)",
                    re.IGNORECASE,
                )
                m = token_re.search(scratchpad_text, prev_end)
                if m is None:
                    continue

                counted_val = int(m.group(1))
                scratchpad_counts.append(counted_val)
                prev_end = m.end()

                if counted_val == count_char(clean_token, lu):
                    scratchpad_score += per_token

            scratchpad_score = min(scratchpad_score, 0.30)

        # ── 3. Completeness bonus (max 0.05) ─────────────────────────────
        # Only if every input token was found in order AND no extra pairs.
        completeness_score = 0.05 if (
            len(scratchpad_counts) == n_tokens
            and total_word_n_pairs == n_tokens
        ) else 0.0

        # ── 4. Addition bonus (max 0.10) ─────────────────────────────────
        # Scratchpad counts must be complete AND sum to the claimed answer.
        addition_score = 0.10 if (
            completeness_score > 0
            and sum(scratchpad_counts) == answer_val
        ) else 0.0

        # ── 5. Gated final-answer jackpot (max 0.50) ─────────────────────
        accuracy_score = 0.0
        if answer_val == expected_total:
            if addition_score > 0:
                # genuine: the scratchpad actually sums to the right answer
                accuracy_score = 0.50
            else:
                # lucky guess where scratchpad does not sum to answer_val
                accuracy_score = 0.02

        # ── 6. Combine ───────────────────────────────────────────────────
        total = (
            format_score
            + completeness_score
            + scratchpad_score
            + addition_score
            + accuracy_score
        )

        # ── 7. Tail penalty: anything substantial after <answer=N> ──────
        tail = text[matches[0].end():].strip()
        if len(tail) > 3:  # allows a trailing "." or similar
            total = max(total - 0.20, 0.0)

        rewards.append(min(total, 1.0))

    return rewards

def exact_accuracy(
    completions: List[List[Dict[str, str]]],
    text_used: List[str],
    letter_used: List[str],
    **kwargs: Any,
) -> List[float]:
    """Zero-weight logging metric: 1.0 if final answer & scratchpad addition are both valid, else 0.0."""
    rewards = reward_accuracy(completions, text_used, letter_used, **kwargs)
    return [1.0 if r > 0.55 else 0.0 for r in rewards]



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

    # Always save the tokenizer so the checkpoint is loadable on its own
    tokenizer.save_pretrained(final_dir)

    # Record the training arguments for reproducibility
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
                   help="Stop after this many optimizer steps (-1 = use --num_epochs).")

    # Batch / sampling
    p.add_argument("--batch_size", type=int, default=8,
                   help="Prompts per training step.")
    p.add_argument("--num_generations", type=int, default=8,
                   help="Completions sampled per prompt (GRPO group size).")
    p.add_argument("--max_completion_length", type=int, default=96,
                   help="Max tokens in a generated completion.")
    p.add_argument("--temperature", type=float, default=1.1,
                   help="Sampling temperature. Higher = more diverse generations "
                        "(GRPO needs diversity to compute meaningful advantages). "
                        "Try 1.0-1.3.")
    p.add_argument("--top_p", type=float, default=0.95,
                   help="Nucleus sampling cutoff. 0.9-1.0 typical for GRPO.")

    # Optimization
    p.add_argument("--learning_rate", type=float, default=1.5e-5,
                   help="Peak LR. 5e-6 to 1e-5 typical for GRPO on small models.")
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
    
    # Add extra instruction to each prompt
    system_instruction = "Count how many times the target letter appears (case-insensitive) by checking each word one by one, writing the count for each word, and then summing them inside <answer=N>. Do not write code. Example: Count 'a' in 'banana cat dog'. banana=3, cat=1, dog=0. <answer=4>\n"
    for row in rows:
        row["prompt"] = system_instruction + row["prompt"] + "\nWord counts: "

        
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
            r=16, lora_alpha=32, lora_dropout=0.05,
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
            lr_scheduler_type="cosine",
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=1,
            num_train_epochs=args.num_epochs,
            max_steps=args.max_steps,          # -1 → use epochs
            beta=0.01,
            reward_weights=[1.0, 0.0],         # <--- 1.0 for reward, 0.0 for exact_accuracy (logging only!)
            report_to=[],
            bf16=True,
            remove_unused_columns=False,
            dataloader_num_workers=0,
            save_strategy="epoch",
            save_total_limit=args.save_total_limit,
            logging_steps=args.logging_steps,
        )
    # --- Trainer ------------------------------------------------------------------ #
    reward_log_path = "reward_log.jsonl"
    reward_logger = RewardLoggerCallback(reward_log_path)

    # --- Optional prompt/completion observation --------------------------------- #
    reward_func = reward_accuracy
    callbacks = [reward_logger]
    if args.log_prompts:
        obs_buffer = ObservationBuffer()
        reward_func = make_observing_reward(reward_accuracy, obs_buffer)
        callbacks.append(PromptCompletionLoggerCallback(obs_buffer, args.num_generations))

    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=dataset,
        eval_dataset=None,
        reward_funcs=[reward_func, exact_accuracy],  # <--- Pass both here!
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

    # --- Save final weights to <output_dir>/final --------------------------------- #
    save_final_checkpoint(trainer, tokenizer, args, interrupted=interrupted)
    print(f"\nReward log:   {reward_log_path}")


if __name__ == "__main__":
    main()
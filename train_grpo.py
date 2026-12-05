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
from trl import GRPOConfig, GRPOTrainer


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
    """Holds the most recent (prompts, completions, rewards) batch so a
    TrainerCallback can print it at logging time."""
    def __init__(self):
        self._batch = None
    def record(self, prompts, completions, rewards):
        self._batch = (prompts, completions, rewards)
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
        prompts, completions, rewards = batch
        self._print(state.global_step, prompts, completions, rewards)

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

    def _print(self, step, prompts, completions, rewards):
        n = len(completions)
        g = self.num_generations
        sep = "=" * 70
        print(f"\n{sep}\n  OBSERVATION @ step {step}\n{sep}")
        for i in range(0, n, g):
            prompt = prompts[i] if (prompts is not None and i < len(prompts)) else "<unknown>"
            print(f"\n  --- Prompt {i // g + 1}: {prompt}")
            for j in range(g):
                idx = i + j
                if idx >= n:
                    break
                text = self._completion_text(completions[idx])
                rw = rewards[idx] if (rewards is not None and idx < len(rewards)) else "?"
                print(f"      [gen {j + 1}] reward={rw} | {text}")
        print(f"{sep}\n")


def make_observing_reward(reward_fn, buffer: "ObservationBuffer"):
    """Wrap a reward fn so the (prompt, completion, reward) batch is captured
    for observation before delegating to the original reward fn."""
    def wrapper(**kwargs):
        rewards = reward_fn(**kwargs)
        buffer.record(kwargs.get("prompts"), kwargs.get("completions"), rewards)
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
def reward_accuracy(
    completions: List[List[Dict[str, str]]],
    text_used: List[str],
    letter_used: List[str],
    **_: Any,
) -> List[float]:
    """
    1.0 if the completion contains exactly one strictly formatted <answer=N> tag
      and N matches count_char(text_used, letter_used).
    0.1 if exactly one properly formatted <answer=N> tag is present but the answer is wrong.
    0.01 if the tag appears before the 6th character.
    0.0 otherwise (no tag, multiple tags, malformed tag, or missing inputs).
    """
    tag_pattern = re.compile(r"<answer=(\d+)>")
    rewards = []
    for completion, tu, lu in zip(completions, text_used, letter_used):
        text = completion[0]["content"] if isinstance(completion, list) else str(completion)

        try:
            expected_int = count_char(tu, lu)
        except Exception:
            rewards.append(0.0)
            continue

        matches = tag_pattern.finditer(text)
        match_list = list(matches)
        if len(match_list) == 1:
            # If the tag appears before the 9th character, only 0.01 reward.
            if match_list[0].start() < 8:
                rewards.append(0.01)
                continue
            answer_int = int(match_list[0].group(1))
            if answer_int == expected_int:
                rewards.append(1.0)
            else:
                rewards.append(0.1)
        else:
            rewards.append(0.0)
    return rewards

def count_char(text_used: str, char_used: str) -> int:
    count = 0
    for char in text_used:
        if (char.upper() == char_used.upper()):
            count += 1
    return count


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
    p.add_argument("--num_epochs", type=int, default=2,
                   help="Number of full passes over the dataset (ignored if --max_steps > 0).")
    p.add_argument("--max_steps", type=int, default=-1,
                   help="Stop after this many optimizer steps (-1 = use --num_epochs).")

    # Batch / sampling
    p.add_argument("--batch_size", type=int, default=8,
                   help="Prompts per training step.")
    p.add_argument("--num_generations", type=int, default=8,
                   help="Completions sampled per prompt (GRPO group size).")
    p.add_argument("--max_completion_length", type=int, default=96,
                   help="Max tokens in a generated completion.")
    p.add_argument("--temperature", type=float, default=0.9,
                   help="Sampling temperature. Higher = more diverse generations "
                        "(GRPO needs diversity to compute meaningful advantages). "
                        "Try 1.0-1.3.")
    p.add_argument("--top_p", type=float, default=0.95,
                   help="Nucleus sampling cutoff. 0.9-1.0 typical for GRPO.")

    # Optimization
    p.add_argument("--learning_rate", type=float, default=3e-5,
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
    p.add_argument("--use_lora", action="store_true")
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
        row["prompt"] = system_instruction + row["prompt"]
        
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
        beta=0.0,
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
        reward_funcs=reward_func,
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
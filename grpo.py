# grpo.py
"""
From-scratch GRPO (Group Relative Policy Optimization) implementation.
Implements GRPO as described in the DeepSeekMath paper (Section 4),
with an interface matching TRL's GRPOTrainer.

L = -|T|^{-1} sum min(rho*A, clip(rho,1-eps,1+eps)*A)
    + beta * |T|^{-1} sum (log pi - log pi_ref)

over completion-token positions t, with group-normalised advantages.
"""
import copy
import inspect
import logging
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import Trainer, GenerationConfig
from transformers.utils import is_peft_available

from dataclasses import dataclass

from transformers import TrainingArguments


@dataclass
class GRPOConfig(TrainingArguments):
    num_generations: int = 8
    max_prompt_length: int = 512
    max_completion_length: int = 256
    beta: float = 0.0
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: Optional[int] = 20
    epsilon: float = 0.2
    reward_weights: Optional[list[float]] = None


logger = logging.getLogger(__name__)


def _first_attr(obj, names, default=None):
    for name in names:
        v = getattr(obj, name, None)
        if v is not None:
            return v
    return default


class GRPOTrainer(Trainer):
    """GRPO trainer matching TRL's GRPOTrainer calling interface."""

    def __init__(
        self,
        model,
        reward_funcs,
        args,
        train_dataset=None,
        eval_dataset=None,
        processing_class=None,
        tokenizer=None,
        reward_processing_classes=None,
        train_collate_fn=None,
        eval_collate_fn=None,
        peft_config=None,
        compute_metrics=None,
        callbacks=None,
        optimizers=None,
        preprocess_logits_for_metrics=None,
        **kwargs,
    ):
        self.reward_funcs = (
            reward_funcs if isinstance(reward_funcs, (list, tuple))
            else [reward_funcs]
        )
        self.reward_processing_classes = reward_processing_classes
        self.train_collate_fn = train_collate_fn
        self.eval_collate_fn = eval_collate_fn
        self.peft_config = peft_config
        self.preprocess_logits_for_metrics = preprocess_logits_for_metrics
        self._pending_metrics: dict = {"sums": {}, "count": 0}
        self._last_reward_std = torch.tensor(0.0)
        self._last_clipped_ratio = 0.0

        if args is not None:
            args.remove_unused_columns = False

        # PEFT
        self._is_peft = peft_config is not None
        if self._is_peft:
            if not is_peft_available():
                raise ImportError("peft must be installed for peft_config.")
            from peft import get_peft_model
            model = get_peft_model(model, peft_config)

        # Processing class
        if processing_class is not None:
            self.processing_class = processing_class
        elif tokenizer is not None:
            self.processing_class = tokenizer
        else:
            self.processing_class = self._infer_processing_class(model)

        pad = getattr(self.processing_class, "pad_token_id", None)
        self._pad_token_id = pad if pad is not None else (
            getattr(self.processing_class, "eos_token_id", 0) or 0
        )

        # Reference model
        self.ref_model = None
        beta = float(getattr(args, "beta", 0.0) or 0.0)
        if beta > 0.0 and not self._is_peft:
            self.ref_model = copy.deepcopy(model)
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)

        # Warn early if PEFT + beta > 0 but no disable_adapter available
        if beta > 0.0 and self._is_peft:
            if not hasattr(model, "disable_adapter"):
                logger.warning(
                    "GRPOTrainer: beta=%.4f is set with PEFT but the model has "
                    "no 'disable_adapter' method. The KL penalty will be "
                    "silently zeroed out. Consider using a PEFT model that "
                    "supports disable_adapter or setting beta=0.",
                    beta,
                )

        if optimizers is None:
            optimizers = (None, None)

        trainer_kwargs: dict = dict(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
        )
        t_params = inspect.signature(Trainer.__init__).parameters
        if "processing_class" in t_params:
            trainer_kwargs["processing_class"] = self.processing_class
        elif "tokenizer" in t_params:
            trainer_kwargs["tokenizer"] = self.processing_class
        if "preprocess_logits_for_metrics" in t_params:
            trainer_kwargs["preprocess_logits_for_metrics"] = (
                preprocess_logits_for_metrics
            )

        super().__init__(**trainer_kwargs)

        if self.ref_model is not None:
            self.ref_model = self.ref_model.to(self.model.device)

    # ------------------------------------------------------------------
    # Processing class inference
    # ------------------------------------------------------------------

    def _infer_processing_class(self, model):
        model_name = None
        if hasattr(model, "config") and hasattr(model.config, "_name_or_path"):
            model_name = model.config._name_or_path
        elif hasattr(model, "name_or_path"):
            model_name = model.name_or_path
        if model_name is None:
            raise ValueError("Cannot infer a processing_class from the model.")
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(model_name)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    @staticmethod
    def _prompt_collate(examples):
        batch = {"prompts": [ex["prompt"] for ex in examples]}
        for key in examples[0]:
            if key != "prompt":
                batch[key] = [ex[key] for ex in examples]
        return batch

    def _prompts_per_batch(self):
        # TRL 1.18.x semantics: per_device_train_batch_size counts TOTAL GENERATIONS
        # (completions) per batch, not prompts.  num_generations completions are
        # produced per prompt, so the effective number of prompts per batch is
        # per_device_train_batch_size // num_generations.
        # Example: per_device_train_batch_size=4, num_generations=2 → 2 prompts × 2 gens = 4 completions.
        per_device = int(self.args.per_device_train_batch_size)
        num_gen = max(int(getattr(self.args, "num_generations", 1)), 1)
        return max(per_device // num_gen, 1)

    def get_train_dataloader(self):
        if self.train_dataset is None:
            return None
        seed = _first_attr(self.args, ("data_seed", "seed"), 42)
        shuffle = getattr(self.args, "shuffle", True)
        return DataLoader(
            self.train_dataset,
            batch_size=self._prompts_per_batch(),
            shuffle=shuffle,
            collate_fn=self._prompt_collate,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            drop_last=self.args.dataloader_drop_last,
            generator=torch.Generator().manual_seed(int(seed)),
        )

    # ------------------------------------------------------------------
    # Loss / metrics hooks
    # ------------------------------------------------------------------

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        extra_kwargs = {k: v for k, v in inputs.items() if k != "prompts"}
        result = self._grpo_forward(model, inputs["prompts"], **extra_kwargs)
        if return_outputs:
            return result["loss"], result
        return result["loss"]

    def compute_loss_and_metrics(self, model, inputs, num_items_in_batch=None):
        """Return (loss, metrics_dict) where metrics_dict is a flat dict[str, float]."""
        loss, result = self.compute_loss(
            model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
        )
        metrics = {
            k: (float(v.item()) if hasattr(v, "item") else float(v))
            for k, v in result["metrics"].items()
            if k != "loss"  # Trainer logs its own loss
        }
        return loss, metrics

    def log(self, logs, start_time=None, **kwargs):
        """
        Inject GRPO-specific metrics averaged over all steps since the
        last log() call, then clear the accumulator. Do NOT overwrite
        "loss" — the Trainer's logged loss is authoritative.
        """
        pm = self._pending_metrics
        if pm["count"] > 0:
            for k, s in pm["sums"].items():
                if k == "loss":
                    continue
                logs.setdefault(k, s / pm["count"])
            self._pending_metrics = {"sums": {}, "count": 0}
        return super().log(logs, start_time, **kwargs)

    # ------------------------------------------------------------------
    # Length helpers
    # ------------------------------------------------------------------

    def _max_prompt_length(self):
        v = _first_attr(self.args, ("max_prompt_length",))
        if v is not None:
            return int(v)
        total = _first_attr(self.args, ("max_length",))
        mcl = _first_attr(self.args, ("max_completion_length",))
        if total is not None and mcl is not None:
            return max(int(total) - int(mcl), 1)
        return 128

    def _max_completion_length(self):
        v = _first_attr(self.args, ("max_completion_length",))
        if v is not None:
            return int(v)
        total = _first_attr(self.args, ("max_length",))
        if total is not None:
            return max(int(total) - self._max_prompt_length(), 1)
        return 32

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _sample_completions(self, model, prompts):
        tok = self.processing_class
        G = int(self.args.num_generations)
        temperature = float(getattr(self.args, "temperature", 1.0) or 1.0)
        top_p = float(getattr(self.args, "top_p", 1.0) or 1.0)
        do_sample = temperature > 0.0

        # Inherit model's default top_k (e.g. 20 for Qwen2.5) if args.top_k is None or <= 0
        raw_top_k = getattr(self.args, "top_k", None)
        if raw_top_k is None or int(raw_top_k) <= 0:
            model_top_k = getattr(
                getattr(model, "generation_config", None), "top_k", None
            )
            top_k = (
                int(model_top_k)
                if (model_top_k is not None and int(model_top_k) > 0)
                else 50
            )
        else:
            top_k = int(raw_top_k)

        # Collect ALL valid EOS token IDs (e.g. <|im_end|> and <|endoftext|>)
        eos_ids_set = set()
        for src in (
            getattr(tok, "eos_token_id", None),
            getattr(
                getattr(model, "generation_config", None), "eos_token_id", None
            ),
            getattr(getattr(model, "config", None), "eos_token_id", None),
        ):
            if isinstance(src, (list, tuple, set)):
                eos_ids_set.update(int(x) for x in src if x is not None)
            elif src is not None:
                eos_ids_set.add(int(src))
        if not eos_ids_set and self._pad_token_id is not None:
            eos_ids_set.add(int(self._pad_token_id))
        eos_ids_list = sorted(eos_ids_set)

        # Encode all prompts in the batch (original, unpadded).
        encs, prompt_lens = [], []
        for p in prompts:
            enc = tok(
                p,
                truncation=True,
                max_length=self._max_prompt_length(),
                return_tensors="pt",
            )
            encs.append(enc)
            prompt_lens.append(enc["input_ids"].shape[1])

        # Left-pad prompts to the batch's max prompt length
        L_pad = max(prompt_lens)
        padded_ids, padded_am = [], []
        for enc, pl in zip(encs, prompt_lens):
            ids = enc["input_ids"][0]
            am = enc["attention_mask"][0]
            pad_len = L_pad - pl
            if pad_len > 0:
                ids = torch.cat(
                    [
                        torch.full(
                            (pad_len,), self._pad_token_id, dtype=ids.dtype
                        ),
                        ids,
                    ],
                    dim=0,
                )
                am = torch.cat(
                    [
                        torch.zeros(pad_len, dtype=am.dtype),
                        am,
                    ],
                    dim=0,
                )
            padded_ids.append(ids)
            padded_am.append(am)

        base_ids = torch.stack(padded_ids, dim=0)  # [P, L_pad]
        base_am = torch.stack(padded_am, dim=0)  # [P, L_pad]

        # Batch all G copies: rows in [p0 x G, p1 x G, ...] order.
        input_ids = base_ids.repeat_interleave(G, dim=0).to(model.device)
        attention_mask = base_am.repeat_interleave(G, dim=0).to(model.device)

        # Pass eos_ids_list and top_k into GenerationConfig
        generation_config = GenerationConfig(
            max_new_tokens=self._max_completion_length(),
            do_sample=do_sample,
            pad_token_id=self._pad_token_id,
            eos_token_id=eos_ids_list if eos_ids_list else None,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

        was_training = model.training
        model.eval()
        try:
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=generation_config,
            )
        finally:
            if was_training:
                model.train()

        # Split the output back into per-sample completions.
        flat_prompts, pids_list, cids_list = [], [], []
        eos_tensor = (
            torch.tensor(eos_ids_list, device=out.device, dtype=out.dtype)
            if eos_ids_list
            else None
        )
        n_truncated = 0
        row = 0
        for i, p in enumerate(prompts):
            for _ in range(G):
                flat_prompts.append(p)
                pids_list.append(encs[i]["input_ids"][0].cpu())

                completion = out[row, L_pad:]
                # Trim at the first occurrence of ANY valid EOS token ID
                truncated = True
                if eos_tensor is not None:
                    eos_positions = torch.isin(completion, eos_tensor).nonzero(
                        as_tuple=True
                    )[0]
                    if len(eos_positions) > 0:
                        completion = completion[: eos_positions[0].item() + 1]
                        truncated = False
                n_truncated += int(truncated)
                cids_list.append(completion.cpu())
                row += 1

        # Fraction of completions that hit max_completion_length without EOS
        self._last_clipped_ratio = n_truncated / max(len(cids_list), 1)
        return flat_prompts, pids_list, cids_list


    # ------------------------------------------------------------------
    # Batch construction
    # ------------------------------------------------------------------

    def _build_training_batch(self, pids_list, cids_list):
        """
        Completions are EOS-trimmed (no post-EOS padding), so the mask is
        naturally correct: all completion positions are real tokens, and
        any inter-sample padding added here is masked as 0 in both
        attn and cmask.
        """
        pad = self._pad_token_id
        seqs, cms = [], []
        for p, c in zip(pids_list, cids_list):
            seqs.append(torch.cat([p, c]))
            cms.append(
                torch.cat(
                    [
                        torch.zeros(len(p), dtype=torch.long),
                        torch.ones(len(c), dtype=torch.long),
                    ]
                )
            )
        L = max(s.shape[0] for s in seqs)
        B = len(seqs)
        input_ids = torch.full((B, L), pad, dtype=torch.long)
        attn = torch.zeros((B, L), dtype=torch.long)
        cmask = torch.zeros((B, L), dtype=torch.long)
        for i, (s, m) in enumerate(zip(seqs, cms)):
            sl = s.shape[0]
            input_ids[i, :sl] = s
            attn[i, :sl] = 1
            cmask[i, :sl] = m
        return input_ids, attn, cmask

    # ------------------------------------------------------------------
    # Token-level helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _token_logps(logits, input_ids, temperature: float = 1.0):
        """Memory-efficient log-prob of input_ids[1:] given logits[:-1] / temperature.
        Avoids materializing multiple full [B, L-1, V] fp32 tensors simultaneously.
        Shape: [B, L-1].
        """
        shift_logits = logits[:, :-1, :]  # view, no copy yet
        shift_labels = input_ids[:, 1:]
        # Compute per-row to keep peak [L-1, V] fp32 memory tiny (~100 MB instead of ~2.6 GB)
        row_logps = []
        for i in range(shift_logits.shape[0]):
            scaled = shift_logits[i].float() / temperature
            lse = torch.logsumexp(scaled, dim=-1)  # [L-1]
            target_logits = scaled.gather(-1, shift_labels[i].unsqueeze(-1)).squeeze(-1)  # [L-1]
            row_logps.append(target_logits - lse)
        return torch.stack(row_logps, dim=0)

    @staticmethod
    @torch.no_grad()
    def _token_entropy(logits, temperature: float = 1.0):
        """Memory-efficient token entropy computed row-by-row. Shape: [B, L-1]."""
        shift_logits = logits[:, :-1, :]
        row_ent = []
        for i in range(shift_logits.shape[0]):
            scaled = shift_logits[i].float() / temperature
            log_probs = F.log_softmax(scaled, dim=-1)
            ent = -(log_probs.exp() * log_probs).sum(-1)
            row_ent.append(ent)
        return torch.stack(row_ent, dim=0)

    # ------------------------------------------------------------------
    # Rewards and advantages
    # ------------------------------------------------------------------
    def _compute_rewards(self, flat_prompts, cids_list, **kwargs):
        """Compute weighted rewards and per-reward-function metrics matching TRL."""
        proc = self.processing_class
        completions = [proc.decode(c, skip_special_tokens=True) for c in cids_list]
        cids = [c.tolist() for c in cids_list]

        all_scores = [
            rf(prompts=flat_prompts, completions=completions, completion_ids=cids, **kwargs)
            for rf in self.reward_funcs
        ]

        weights = getattr(self.args, "reward_weights", None)
        if weights is None:
            weights = [1.0] * len(self.reward_funcs)

        # Record per-function mean & std (e.g. rewards/exact_accuracy/mean) just like TRL
        self._last_func_metrics = {}
        for rf, scores in zip(self.reward_funcs, all_scores):
            fn_name = getattr(rf, "__name__", "reward_fn")
            t_scores = torch.tensor(scores, dtype=torch.float32)
            self._last_func_metrics[f"rewards/{fn_name}/mean"] = t_scores.mean().detach()
            self._last_func_metrics[f"rewards/{fn_name}/std"] = (
                t_scores.std().detach() if t_scores.numel() > 1 else torch.tensor(0.0)
            )

        # Combine using reward_weights (so weight 0.0 is logged but doesn't affect advantages!)
        combined = [
            float(sum(w * float(s) for w, s in zip(weights, row_scores)))
            for row_scores in zip(*all_scores)
        ]
        return combined


    def _group_advantages(self, rewards):
        G = int(self.args.num_generations)
        if len(rewards) % G != 0:
            raise ValueError(
                f"Number of rewards ({len(rewards)}) is not divisible by "
                f"num_generations ({G}). Cannot form complete groups."
            )
        P = len(rewards) // G
        r = torch.tensor(rewards, dtype=torch.float32).view(P, G)
        mean = r.mean(1, keepdim=True)
        std = r.std(1, keepdim=True)  # TRL uses unbiased=True (PyTorch default) across G
        self._last_reward_std = std.mean()
        self._last_frac_zero_std = (std.squeeze(-1) < 1e-6).float().mean()
        # Zero out advantages cleanly when std is 0, and use + 1e-4 to match TRL
        return ((r - mean) / (std + 1e-4)).view(-1)


    # ------------------------------------------------------------------
    # Core GRPO forward
    # ------------------------------------------------------------------

    def _grpo_forward(self, model, prompts, **extra_kwargs):
        args = self.args
        G = int(getattr(args, "num_generations", 1))
        temp = float(getattr(args, "temperature", 1.0) or 1.0)
        device = model.device

        # --- Sample completions ---
        flat_prompts, pids, cids = self._sample_completions(model, prompts)
        input_ids, attn, cmask = self._build_training_batch(pids, cids)
        input_ids = input_ids.to(device)
        attn = attn.to(device)
        cmask = cmask.to(device)

        # Expand extra columns to match flat prompt ordering [p0 x G, p1 x G, ...]
        flat_extra = {
            key: [v for v in vals for _ in range(G)]
            for key, vals in extra_kwargs.items()
        }

        # Mask for completion-token log-probs (shifted by 1 for alignment)
        shift_mask = cmask[:, 1:].float()
        denom = shift_mask.sum().clamp(min=1.0)

        # --- Single forward pass: derive old/current log-probs AND raw entropy ---
        out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
        cur_logps = self._token_logps(out.logits, input_ids, temperature=temp)
        old_logps = cur_logps.detach()  # Same values, no gradient
        entropy = (
            self._token_entropy(out.logits, temperature=1.0) * shift_mask
        ).sum() / denom
        del out  # Free [B, L, V] policy logits BEFORE running reference pass!

        # --- Reference log-probs ---
        if self.ref_model is not None:
            with torch.no_grad():
                ref_out = self.ref_model(
                    input_ids=input_ids, attention_mask=attn, use_cache=False
                )
                ref_logps = self._token_logps(
                    ref_out.logits, input_ids, temperature=temp
                )
                del ref_out
        elif self._is_peft and hasattr(model, "disable_adapter"):
            with model.disable_adapter(), torch.no_grad():
                ref_out = model(
                    input_ids=input_ids, attention_mask=attn, use_cache=False
                )
                ref_logps = self._token_logps(
                    ref_out.logits, input_ids, temperature=temp
                )
                del ref_out
        else:
            ref_logps = None
            if float(getattr(args, "beta", 0.0) or 0.0) > 0.0:
                logger.warning(
                    "GRPOTrainer: ref_logps unavailable (no ref_model and no "
                    "disable_adapter). KL penalty will be zero."
                )

        # --- Ratio and KL ---
        ratio = torch.exp(cur_logps - old_logps)
        if ref_logps is not None:
            kl_tok = (
                torch.exp(ref_logps - cur_logps) - (ref_logps - cur_logps) - 1.0
            )
        else:
            kl_tok = torch.zeros_like(cur_logps)

        # --- Rewards and advantages ---
        rewards = self._compute_rewards(flat_prompts, cids, **flat_extra)
        adv = self._group_advantages(rewards).to(device)
        adv_tok = adv.unsqueeze(1)  # [B, 1] broadcast over tokens

        # --- PPO surrogate loss (normalized by total completion tokens `denom`) ---
        eps = float(_first_attr(args, ("epsilon", "epsilon_low"), 0.2) or 0.2)
        surr1 = ratio * adv_tok
        surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv_tok
        pg_loss = -torch.min(surr1, surr2).mul(shift_mask).sum() / denom

        # --- KL penalty ---
        kl_loss = (kl_tok * shift_mask).sum() / denom

        # --- Total loss ---
        beta = float(getattr(args, "beta", 0.0) or 0.0)
        loss = pg_loss + beta * kl_loss

        # --- Metrics (flat dict of detached tensors) ---
        clip_frac = (
            ((ratio - 1.0).abs() > eps).float().mul(shift_mask).sum() / denom
        )
        comp_len = cmask.sum(1).float().mean()

        metrics = {
            "loss": loss.detach(),
            "reward": torch.tensor(rewards, dtype=torch.float32).mean().detach(),
            "reward_std": self._last_reward_std.detach(),
            "frac_reward_zero_std": getattr(
                self, "_last_frac_zero_std", torch.tensor(0.0)
            ).detach(),
            "kl": kl_loss.detach(),
            "entropy": entropy.detach(),
            "clip_ratio": clip_frac.detach(),
            "completion_length": comp_len.detach(),
            # TRL-style names (read by train_grpo.RewardLoggerCallback / analyze_run.py)
            "completions/mean_length": comp_len.detach(),
            "completions/clipped_ratio": torch.tensor(float(self._last_clipped_ratio)),
            **getattr(self, "_last_func_metrics", {}),
        }

        # Accumulate for log() — averaged over all steps since the last log()
        pm = self._pending_metrics
        for k, v in metrics.items():
            val = float(v.item()) if hasattr(v, "item") else float(v)
            pm["sums"][k] = pm["sums"].get(k, 0.0) + val
        pm["count"] += 1

        return {"loss": loss, "metrics": metrics}

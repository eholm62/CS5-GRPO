# grpo.py
"""
From-scratch GRPO (Group Relative Policy Optimization), interface-compatible
with the parts of TRL's GRPOTrainer that train_grpo.py uses.

Per micro-step (TRL's num_iterations=1):
  1. sample G completions per prompt, score them, combine with reward_weights
  2. dynamic sampling (DAPO, optional): groups whose G rewards are all equal give zero
     advantage, i.e. no learning signal. Up to `dynamic_sampling_rounds` extra rounds draw
     fresh prompts from the training set to replace them. Logged reward/accuracy metrics
     always come from the FIRST round only, so curves stay comparable to plain GRPO.
  3. A_i = (r_i - mean_group) / (std_group + 1e-4)
  4. loss = sum_t [ -min(rho*A, clip(rho)*A) + beta * KL_t ] / (#completion tokens)
     rho == 1 on-policy (old = cur.detach()); KL_t = exp(ref-cur) - (ref-cur) - 1 (k3, as TRL)
Log-probs use logits / temperature, matching the distribution that was sampled.
"""
import copy
import inspect
import logging
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import GenerationConfig, Trainer, TrainingArguments
from transformers.utils import is_peft_available

logger = logging.getLogger(__name__)

_ZERO_STD = 1e-6


@dataclass
class GRPOConfig(TrainingArguments):
    num_generations: int = 8
    max_prompt_length: int = 512
    max_completion_length: int = 256
    beta: float = 0.0
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: Optional[int] = None          # None or 0 = off (TRL default)
    repetition_penalty: float = 1.0      # 1.0 = off; anything else makes sampling off-policy
    epsilon: float = 0.2
    reward_weights: Optional[list[float]] = None
    dynamic_sampling_rounds: int = 0     # extra rounds to replace zero-variance groups (0 = off)


def _first_attr(obj, names, default=None):
    for name in names:
        v = getattr(obj, name, None)
        if v is not None:
            return v
    return default


class GRPOTrainer(Trainer):
    """GRPO trainer with TRL's GRPOTrainer calling interface."""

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
        peft_config=None,
        compute_metrics=None,
        callbacks=None,
        optimizers=None,
        preprocess_logits_for_metrics=None,
        **kwargs,
    ):
        if args is None:
            raise ValueError("GRPOTrainer requires a GRPOConfig.")
        self.reward_funcs = list(reward_funcs) if isinstance(reward_funcs, (list, tuple)) else [reward_funcs]

        G = int(args.num_generations)
        if G < 2:
            raise ValueError("num_generations must be >= 2.")
        if int(args.per_device_train_batch_size) % G != 0:
            raise ValueError(
                f"per_device_train_batch_size ({args.per_device_train_batch_size}) must be a multiple "
                f"of num_generations ({G}); it counts COMPLETIONS, like TRL."
            )
        weights = getattr(args, "reward_weights", None)
        if weights is not None and len(weights) != len(self.reward_funcs):
            raise ValueError(f"reward_weights has {len(weights)} entries for {len(self.reward_funcs)} reward functions.")

        self.reward_processing_classes = reward_processing_classes
        self.peft_config = peft_config
        self._pending_metrics: dict = {"sums": {}, "count": 0}
        self._printed_gen_config = False
        self._refill_order, self._refill_pos, self._refill_epoch = None, 0, 0
        args.remove_unused_columns = False

        # ---- PEFT: new adapter from peft_config, or an already-wrapped PeftModel ----
        already_peft = getattr(model, "peft_config", None) is not None and hasattr(model, "disable_adapter")
        if peft_config is not None and not already_peft:
            if not is_peft_available():
                raise ImportError("peft must be installed for peft_config.")
            from peft import get_peft_model
            model = get_peft_model(model, peft_config)
        self._is_peft = peft_config is not None or already_peft

        # ---- processing class ----
        if processing_class is not None:
            self.processing_class = processing_class
        elif tokenizer is not None:
            self.processing_class = tokenizer
        else:
            self.processing_class = self._infer_processing_class(model)
        pad = getattr(self.processing_class, "pad_token_id", None)
        self._pad_token_id = pad if pad is not None else (getattr(self.processing_class, "eos_token_id", 0) or 0)

        # ---- reference model (PEFT uses disable_adapter() instead of a copy) ----
        self.ref_model = None
        beta = float(getattr(args, "beta", 0.0) or 0.0)
        if beta > 0.0 and not self._is_peft:
            self.ref_model = copy.deepcopy(model)
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)

        if optimizers is None:
            optimizers = (None, None)
        trainer_kwargs: dict = dict(model=model, args=args, train_dataset=train_dataset,
                                    eval_dataset=eval_dataset, compute_metrics=compute_metrics,
                                    callbacks=callbacks, optimizers=optimizers)
        t_params = inspect.signature(Trainer.__init__).parameters
        if "processing_class" in t_params:
            trainer_kwargs["processing_class"] = self.processing_class
        elif "tokenizer" in t_params:
            trainer_kwargs["tokenizer"] = self.processing_class
        if "preprocess_logits_for_metrics" in t_params:
            trainer_kwargs["preprocess_logits_for_metrics"] = preprocess_logits_for_metrics
        super().__init__(**trainer_kwargs)

        if self.ref_model is not None:
            self.ref_model = self.ref_model.to(self.model.device)

    # ------------------------------------------------------------------
    def _infer_processing_class(self, model):
        name = getattr(getattr(model, "config", None), "_name_or_path", None) or getattr(model, "name_or_path", None)
        if name is None:
            raise ValueError("Cannot infer a processing_class from the model.")
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(name)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    @staticmethod
    def _prompt_collate(examples):
        batch = {"prompts": [ex["prompt"] for ex in examples]}
        for key in examples[0]:
            if key != "prompt":
                batch[key] = [ex[key] for ex in examples]
        return batch

    def _prompts_per_batch(self):
        return int(self.args.per_device_train_batch_size) // int(self.args.num_generations)

    def _seed(self):
        return int(_first_attr(self.args, ("data_seed", "seed"), 42))

    def get_train_dataloader(self):
        if self.train_dataset is None:
            return None
        return DataLoader(
            self.train_dataset,
            batch_size=self._prompts_per_batch(),
            shuffle=True,
            collate_fn=self._prompt_collate,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            drop_last=self.args.dataloader_drop_last,
            generator=torch.Generator().manual_seed(self._seed()),
        )

    def _refill_prompts(self, n):
        """n fresh prompts for dynamic sampling, from an independent shuffled pass over the data."""
        ds = self.train_dataset
        if self._refill_order is None or self._refill_pos + n > len(self._refill_order):
            g = torch.Generator().manual_seed(self._seed() + 1000 + self._refill_epoch)
            self._refill_order = torch.randperm(len(ds), generator=g).tolist()
            self._refill_pos = 0
            self._refill_epoch += 1
        idx = self._refill_order[self._refill_pos:self._refill_pos + n]
        self._refill_pos += n
        batch = self._prompt_collate([ds[int(i)] for i in idx])
        prompts = batch.pop("prompts")
        return prompts, batch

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
        loss, result = self.compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
        metrics = {k: (float(v.item()) if hasattr(v, "item") else float(v))
                   for k, v in result["metrics"].items() if k != "loss"}
        return loss, metrics

    def log(self, logs, start_time=None, **kwargs):
        pm = self._pending_metrics
        if pm["count"] > 0:
            for k, s in pm["sums"].items():
                if k != "loss":
                    logs.setdefault(k, s / pm["count"])
            self._pending_metrics = {"sums": {}, "count": 0}
        return super().log(logs, start_time, **kwargs)

    # ------------------------------------------------------------------
    # Sampling helpers
    # ------------------------------------------------------------------
    def _max_prompt_length(self):
        v = _first_attr(self.args, ("max_prompt_length",))
        return int(v) if v is not None else 512

    def _max_completion_length(self):
        v = _first_attr(self.args, ("max_completion_length",))
        return int(v) if v is not None else 256

    def _top_k(self):
        k = getattr(self.args, "top_k", None)
        return 0 if (k is None or int(k) <= 0) else int(k)

    def _eos_token_ids(self, model):
        tok = self.processing_class
        ids = set()
        for src in (getattr(tok, "eos_token_id", None),
                    getattr(getattr(model, "generation_config", None), "eos_token_id", None),
                    getattr(getattr(model, "config", None), "eos_token_id", None)):
            if isinstance(src, (list, tuple, set)):
                ids.update(int(x) for x in src if x is not None)
            elif src is not None:
                ids.add(int(src))
        if not ids:
            ids.add(int(self._pad_token_id))
        return sorted(ids)

    @torch.no_grad()
    def _sample_completions(self, model, prompts):
        """One generate() per call, rows [p0 x G, p1 x G, ...]. Completions keep their stop token."""
        tok = self.processing_class
        G = int(self.args.num_generations)
        temperature = float(self.args.temperature)
        if temperature <= 0.0:
            raise ValueError("GRPO needs sampling: temperature must be > 0.")
        top_p = float(getattr(self.args, "top_p", 1.0) or 1.0)
        top_k = self._top_k()
        rep = float(getattr(self.args, "repetition_penalty", 1.0) or 1.0)
        eos_ids = self._eos_token_ids(model)
        max_pl = self._max_prompt_length()

        prompt_ids = []
        for p in prompts:
            ids = tok(p, return_tensors="pt")["input_ids"][0].long()
            if ids.shape[0] > max_pl:
                ids = ids[-max_pl:]
            prompt_ids.append(ids)

        L_pad = max(int(x.shape[0]) for x in prompt_ids)
        P = len(prompt_ids)
        base_ids = torch.full((P, L_pad), int(self._pad_token_id), dtype=torch.long)
        base_am = torch.zeros((P, L_pad), dtype=torch.long)
        for i, ids in enumerate(prompt_ids):
            base_ids[i, L_pad - ids.shape[0]:] = ids
            base_am[i, L_pad - ids.shape[0]:] = 1
        input_ids = base_ids.repeat_interleave(G, dim=0).to(model.device)
        attention_mask = base_am.repeat_interleave(G, dim=0).to(model.device)

        generation_config = GenerationConfig(
            max_new_tokens=self._max_completion_length(), do_sample=True,
            temperature=temperature, top_p=top_p, top_k=top_k, repetition_penalty=rep,
            pad_token_id=int(self._pad_token_id), eos_token_id=eos_ids,
        )
        if not self._printed_gen_config:
            print(f"[grpo] sampling: temperature={temperature} top_p={top_p} top_k={top_k or 'off'} "
                  f"repetition_penalty={rep} max_new_tokens={self._max_completion_length()} "
                  f"stop_ids={eos_ids} dynamic_sampling_rounds={getattr(self.args, 'dynamic_sampling_rounds', 0)}")
            self._printed_gen_config = True

        was_training = model.training
        model.eval()
        try:
            out = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                 generation_config=generation_config)
        finally:
            if was_training:
                model.train()

        eos_tensor = torch.tensor(eos_ids, device=out.device, dtype=out.dtype)
        flat_prompts, pids_list, cids_list, truncated = [], [], [], []
        row = 0
        for i, p in enumerate(prompts):
            for _ in range(G):
                flat_prompts.append(p)
                pids_list.append(prompt_ids[i])
                completion = out[row, L_pad:]
                stop = torch.isin(completion, eos_tensor).nonzero(as_tuple=True)[0]
                if len(stop) > 0:
                    completion = completion[: stop[0].item() + 1]
                    truncated.append(False)
                else:
                    truncated.append(True)
                cids_list.append(completion.cpu())
                row += 1
        return flat_prompts, pids_list, cids_list, truncated

    # ------------------------------------------------------------------
    # Rewards / rollouts
    # ------------------------------------------------------------------
    def _compute_rewards(self, flat_prompts, cids_list, rollout_round=0, **kwargs):
        """Returns (combined rewards, list of per-function score lists)."""
        proc = self.processing_class
        completions = [proc.decode(c, skip_special_tokens=True) for c in cids_list]
        cids = [c.tolist() for c in cids_list]
        n = len(completions)
        all_scores = []
        for rf in self.reward_funcs:
            scores = rf(prompts=flat_prompts, completions=completions, completion_ids=cids,
                        rollout_round=rollout_round, **kwargs)
            scores = [0.0 if s is None else float(s) for s in scores]
            if len(scores) != n:
                raise ValueError(f"Reward function {getattr(rf, '__name__', rf)} returned "
                                 f"{len(scores)} scores for {n} completions.")
            all_scores.append(scores)
        weights = getattr(self.args, "reward_weights", None) or [1.0] * len(self.reward_funcs)
        combined = [float(sum(w * s for w, s in zip(weights, row))) for row in zip(*all_scores)]
        return combined, all_scores

    def _rollout(self, model, prompts, extra, rollout_round):
        """Sample + score. Returns (groups, combined rewards, per-function scores, truncated flags)."""
        G = int(self.args.num_generations)
        flat_prompts, pids, cids, truncated = self._sample_completions(model, prompts)
        flat_extra = {k: [v for v in vals for _ in range(G)] for k, vals in extra.items()}
        combined, all_scores = self._compute_rewards(flat_prompts, cids, rollout_round=rollout_round, **flat_extra)
        groups = []
        for i in range(len(prompts)):
            sl = slice(i * G, (i + 1) * G)
            r = combined[sl]
            groups.append({"pids": pids[sl], "cids": cids[sl], "rewards": r,
                           "std": float(torch.tensor(r).std())})
        return groups, combined, all_scores, truncated

    # ------------------------------------------------------------------
    # Batch construction / token helpers
    # ------------------------------------------------------------------
    def _build_training_batch(self, pids_list, cids_list):
        pad = int(self._pad_token_id)
        seqs, cms = [], []
        for p, c in zip(pids_list, cids_list):
            seqs.append(torch.cat([p, c]))
            cms.append(torch.cat([torch.zeros(len(p), dtype=torch.long), torch.ones(len(c), dtype=torch.long)]))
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

    @staticmethod
    def _token_logps(logits, input_ids, temperature: float = 1.0):
        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]
        rows = []
        for i in range(shift_logits.shape[0]):
            scaled = shift_logits[i].float() / temperature
            lse = torch.logsumexp(scaled, dim=-1)
            tgt = scaled.gather(-1, shift_labels[i].unsqueeze(-1)).squeeze(-1)
            rows.append(tgt - lse)
        return torch.stack(rows, dim=0)

    @staticmethod
    @torch.no_grad()
    def _token_entropy(logits, temperature: float = 1.0):
        shift_logits = logits[:, :-1, :]
        rows = []
        for i in range(shift_logits.shape[0]):
            log_probs = F.log_softmax(shift_logits[i].float() / temperature, dim=-1)
            rows.append(-(log_probs.exp() * log_probs).sum(-1))
        return torch.stack(rows, dim=0)

    def _group_advantages(self, rewards):
        G = int(self.args.num_generations)
        r = torch.tensor(rewards, dtype=torch.float32).view(-1, G)
        mean = r.mean(1, keepdim=True)
        std = r.std(1, keepdim=True)
        return ((r - mean) / (std + 1e-4)).view(-1)

    # ------------------------------------------------------------------
    # Core GRPO step
    # ------------------------------------------------------------------
    def _grpo_forward(self, model, prompts, **extra_kwargs):
        args = self.args
        G = int(args.num_generations)
        temp = float(args.temperature)
        device = model.device
        P0 = len(prompts)

        # 1. first rollout (this is what the logged metrics describe)
        groups0, rewards0, scores0, trunc0 = self._rollout(model, prompts, extra_kwargs, 0)
        zero0 = [g["std"] < _ZERO_STD for g in groups0]

        # 2. dynamic sampling: replace zero-variance groups with fresh prompts
        max_rounds = int(getattr(args, "dynamic_sampling_rounds", 0) or 0)
        rounds = 0
        if max_rounds > 0 and self.train_dataset is not None:
            keep = [g for g in groups0 if g["std"] >= _ZERO_STD]
            while len(keep) < P0 and rounds < max_rounds:
                rounds += 1
                new_prompts, new_extra = self._refill_prompts(P0 - len(keep))
                new_groups, _, _, _ = self._rollout(model, new_prompts, new_extra, rounds)
                keep += [g for g in new_groups if g["std"] >= _ZERO_STD]
            if not keep:
                keep = groups0          # nothing informative: advantages are 0, only KL acts
            keep = keep[:P0]
        else:
            keep = groups0
        informative = sum(g["std"] >= _ZERO_STD for g in keep)

        pids = [p for g in keep for p in g["pids"]]
        cids = [c for g in keep for c in g["cids"]]
        rewards = [r for g in keep for r in g["rewards"]]

        # 3. forward passes on the training batch
        input_ids, attn, cmask = self._build_training_batch(pids, cids)
        input_ids, attn, cmask = input_ids.to(device), attn.to(device), cmask.to(device)
        shift_mask = cmask[:, 1:].float()
        denom = shift_mask.sum().clamp(min=1.0)

        out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
        cur_logps = self._token_logps(out.logits, input_ids, temperature=temp)
        old_logps = cur_logps.detach()
        entropy = (self._token_entropy(out.logits, temperature=temp) * shift_mask).sum() / denom
        del out

        ref_logps = None
        if self.ref_model is not None:
            with torch.no_grad():
                ref_out = self.ref_model(input_ids=input_ids, attention_mask=attn, use_cache=False)
                ref_logps = self._token_logps(ref_out.logits, input_ids, temperature=temp)
                del ref_out
        elif self._is_peft and hasattr(model, "disable_adapter"):
            with model.disable_adapter(), torch.no_grad():
                ref_out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
                ref_logps = self._token_logps(ref_out.logits, input_ids, temperature=temp)
                del ref_out

        ratio = torch.exp(cur_logps - old_logps)
        if ref_logps is not None:
            d = ref_logps - cur_logps
            kl_tok = torch.exp(d) - d - 1.0
        else:
            kl_tok = torch.zeros_like(cur_logps)

        # 4. loss
        adv_tok = self._group_advantages(rewards).to(device).unsqueeze(1)
        eps = float(_first_attr(args, ("epsilon", "epsilon_low"), 0.2) or 0.2)
        surr1 = ratio * adv_tok
        surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv_tok
        pg_loss = -(torch.min(surr1, surr2) * shift_mask).sum() / denom
        kl_loss = (kl_tok * shift_mask).sum() / denom
        beta = float(getattr(args, "beta", 0.0) or 0.0)
        loss = pg_loss + beta * kl_loss

        # 5. metrics: reward/accuracy/length/std from the FIRST rollout (unbiased); loss terms from the batch
        clip_frac = (((ratio - 1.0).abs() > eps).float() * shift_mask).sum() / denom
        stds0 = [g["std"] for g in groups0]
        metrics = {
            "loss": loss.detach(),
            "reward": sum(rewards0) / len(rewards0),
            "reward_std": sum(stds0) / len(stds0),
            "frac_reward_zero_std": sum(zero0) / len(zero0),
            "kl": kl_loss.detach(),
            "entropy": entropy.detach(),
            "clip_ratio": clip_frac.detach(),
            "completions/mean_length": sum(len(c) for g in groups0 for c in g["cids"]) / (len(groups0) * G),
            "completions/clipped_ratio": sum(trunc0) / max(len(trunc0), 1),
            "dynamic/extra_rounds": float(rounds),
            "dynamic/informative_groups": informative / max(P0, 1),
        }
        for rf, scores in zip(self.reward_funcs, scores0):
            name = getattr(rf, "__name__", "reward_fn")
            t = torch.tensor(scores, dtype=torch.float32)
            metrics[f"rewards/{name}/mean"] = t.mean()
            metrics[f"rewards/{name}/std"] = t.std() if t.numel() > 1 else torch.tensor(0.0)

        pm = self._pending_metrics
        for k, v in metrics.items():
            val = float(v.item()) if hasattr(v, "item") else float(v)
            pm["sums"][k] = pm["sums"].get(k, 0.0) + val
        pm["count"] += 1
        return {"loss": loss, "metrics": metrics}

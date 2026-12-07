# grpo.py
"""
From-scratch GRPO (Group Relative Policy Optimization), interface-compatible
with the parts of TRL's GRPOTrainer that train_grpo.py uses.

One policy update per generation round (TRL's num_iterations=1):
  1. sample G completions per prompt (left-padded batch generate)
  2. score them with every reward function, combine with reward_weights
  3. (optional, DAPO-style dynamic sampling) drop groups whose G rewards are all
     identical (zero advantage => zero gradient) and replace them with freshly
     sampled prompts, so every micro-step carries learning signal
  4. advantages:  A_i = r_i - mean_group, divided by std_group ("group"),
     by the std over the micro-batch ("batch"), or not at all ("none", Dr. GRPO)
  5. loss = sum_t [ -min(rho*A, clip(rho, 1-eps, 1+eps)*A) + beta * KL_t ] / (#completion tokens)
     rho = pi / pi_old == 1 on-policy (old = cur.detach()), so only the gradient matters
     and clip_ratio is always 0 by construction.
     KL_t = exp(ref - cur) - (ref - cur) - 1   (k3 estimator, same as TRL).
     With beta == 0 the reference forward pass is skipped entirely.
Log-probs (and entropy) use logits / temperature so they describe the
distribution the completions were actually sampled from (same as TRL).
The LM head is only evaluated on completion positions (logits_to_keep) when the
model supports it, which saves time and VRAM with Qwen's 152k vocabulary.
"""
import copy
import inspect
import logging
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.checkpoint import checkpoint
from transformers import GenerationConfig, Trainer, TrainingArguments
from transformers.utils import is_peft_available

logger = logging.getLogger(__name__)


@dataclass
class GRPOConfig(TrainingArguments):
    num_generations: int = 8
    max_prompt_length: int = 512
    max_completion_length: int = 256
    beta: float = 0.0
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: Optional[int] = None          # None or 0 = top-k disabled (TRL's default)
    repetition_penalty: float = 1.0      # 1.0 = off. Anything else makes sampling off-policy.
    epsilon: float = 0.2
    reward_weights: Optional[list[float]] = None
    scale_rewards: str = "group"         # "group" (GRPO), "batch", or "none" (Dr. GRPO)
    dynamic_sampling: bool = False       # DAPO: replace zero-std groups with fresh prompts
    max_resample_rounds: int = 3         # extra generate() rounds per micro-step at most
    mask_truncated_completions: bool = False  # exclude completions that hit max length from the loss
    logit_chunk: int = 64                # completion positions per lm_head chunk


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

        self.reward_funcs = (
            list(reward_funcs) if isinstance(reward_funcs, (list, tuple)) else [reward_funcs]
        )

        # ---- config sanity checks (fail fast instead of silently mis-training) ----
        G = int(args.num_generations)
        if G < 2:
            raise ValueError("num_generations must be >= 2 (group std is undefined otherwise).")
        if int(args.per_device_train_batch_size) % G != 0:
            raise ValueError(
                f"per_device_train_batch_size ({args.per_device_train_batch_size}) must be a "
                f"multiple of num_generations ({G}); it counts COMPLETIONS, like TRL."
            )
        weights = getattr(args, "reward_weights", None)
        if weights is not None and len(weights) != len(self.reward_funcs):
            raise ValueError(
                f"reward_weights has {len(weights)} entries but there are "
                f"{len(self.reward_funcs)} reward functions."
            )
        scale = str(getattr(args, "scale_rewards", "group")).lower()
        if scale not in ("group", "batch", "none"):
            raise ValueError(f"scale_rewards must be 'group', 'batch' or 'none', got {scale!r}.")
        self._scale_rewards = scale

        self.reward_processing_classes = reward_processing_classes
        self.peft_config = peft_config
        self._pending_metrics: dict = {"sums": {}, "counts": {}}
        self._printed_gen_config = False
        self._logits_to_keep_ok: Optional[bool] = None
        self._resample_perm = None
        self._resample_pos = 0
        self._resample_epoch = 0

        args.remove_unused_columns = False

        # ---- PEFT ----
        self._is_peft = peft_config is not None
        if self._is_peft:
            if not is_peft_available():
                raise ImportError("peft must be installed for peft_config.")
            from peft import get_peft_model
            model = get_peft_model(model, peft_config)
            if getattr(args, "gradient_checkpointing", False) and hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        # ---- processing class ----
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

        # ---- reference model (only when beta > 0; PEFT uses disable_adapter()) ----
        self.ref_model = None
        self._beta = float(getattr(args, "beta", 0.0) or 0.0)
        if self._beta > 0.0 and not self._is_peft:
            self.ref_model = copy.deepcopy(model)
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)
        if self._beta > 0.0 and self._is_peft and not hasattr(model, "disable_adapter"):
            logger.warning(
                "GRPOTrainer: beta=%.4f with PEFT but the model has no disable_adapter(); "
                "the KL penalty will be zero.", self._beta,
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
            trainer_kwargs["preprocess_logits_for_metrics"] = preprocess_logits_for_metrics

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
        # Like TRL: per_device_train_batch_size counts COMPLETIONS, so
        # prompts per micro-batch = per_device_train_batch_size // num_generations.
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

    def _draw_prompts(self, n):
        """n replacement prompts for dynamic sampling (own shuffled stream, separate from the dataloader)."""
        ds = self.train_dataset
        if self._resample_perm is None or self._resample_pos + n > len(self._resample_perm):
            g = torch.Generator().manual_seed(self._seed() + 1000 + self._resample_epoch)
            self._resample_perm = torch.randperm(len(ds), generator=g).tolist()
            self._resample_pos = 0
            self._resample_epoch += 1
        idx = self._resample_perm[self._resample_pos:self._resample_pos + n]
        self._resample_pos += n
        batch = self._prompt_collate([ds[int(i)] for i in idx])
        prompts = batch.pop("prompts")
        return prompts, batch

    # ------------------------------------------------------------------
    # Loss / metrics hooks
    # ------------------------------------------------------------------
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # The batch has no "labels", so Trainer passes num_items_in_batch=None and
        # divides this loss by gradient_accumulation_steps itself.
        extra_kwargs = {k: v for k, v in inputs.items() if k != "prompts"}
        result = self._grpo_forward(model, inputs["prompts"], **extra_kwargs)
        if return_outputs:
            return result["loss"], result
        return result["loss"]

    def compute_loss_and_metrics(self, model, inputs, num_items_in_batch=None):
        loss, result = self.compute_loss(
            model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
        )
        metrics = {
            k: (float(v.item()) if hasattr(v, "item") else float(v))
            for k, v in result["metrics"].items()
            if k != "loss"
        }
        return loss, metrics

    def _accumulate_metrics(self, metrics):
        pm = self._pending_metrics
        for k, v in metrics.items():
            val = float(v.item()) if hasattr(v, "item") else float(v)
            if val != val:  # NaN: metric not defined for this micro-step
                continue
            pm["sums"][k] = pm["sums"].get(k, 0.0) + val
            pm["counts"][k] = pm["counts"].get(k, 0) + 1

    def log(self, logs, start_time=None, **kwargs):
        """Add GRPO metrics averaged over every micro-step since the last log()."""
        pm = self._pending_metrics
        for k, s in pm["sums"].items():
            if k == "loss":  # Trainer's own loss is authoritative
                continue
            logs.setdefault(k, s / max(pm["counts"].get(k, 1), 1))
        self._pending_metrics = {"sums": {}, "counts": {}}
        return super().log(logs, start_time, **kwargs)

    # ------------------------------------------------------------------
    # Length / sampling helpers
    # ------------------------------------------------------------------
    def _max_prompt_length(self):
        v = _first_attr(self.args, ("max_prompt_length",))
        return int(v) if v is not None else 512

    def _max_completion_length(self):
        v = _first_attr(self.args, ("max_completion_length",))
        return int(v) if v is not None else 256

    def _top_k(self):
        k = getattr(self.args, "top_k", None)
        return 0 if (k is None or int(k) <= 0) else int(k)   # 0 disables top-k in HF

    def _eos_token_ids(self, model):
        """All stop ids: tokenizer EOS plus the model's (Qwen2.5: <|im_end|>, <|endoftext|>)."""
        tok = self.processing_class
        ids = set()
        for src in (
            getattr(tok, "eos_token_id", None),
            getattr(getattr(model, "generation_config", None), "eos_token_id", None),
            getattr(getattr(model, "config", None), "eos_token_id", None),
        ):
            if isinstance(src, (list, tuple, set)):
                ids.update(int(x) for x in src if x is not None)
            elif src is not None:
                ids.add(int(src))
        if not ids:
            ids.add(int(self._pad_token_id))
        return sorted(ids)

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _sample_completions(self, model, prompts):
        """
        One generate() call per micro-batch, rows ordered [p0 x G, p1 x G, ...].
        Prompts are left-padded for generation. The training batch later uses the
        unpadded prompt ids. Completions are trimmed right after the first stop
        token, and the stop token is kept so the model learns to emit it.
        Returns flat_prompts, prompt_ids, completion_ids, truncated flags.
        """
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

        # Tokenize. If a prompt is too long, keep its END (the actual question), like TRL.
        prompt_ids = []
        for p in prompts:
            ids = tok(p, return_tensors="pt")["input_ids"][0].long()
            if ids.shape[0] > max_pl:
                ids = ids[-max_pl:]
            prompt_ids.append(ids)

        # Left-pad into one rectangular batch.
        L_pad = max(int(x.shape[0]) for x in prompt_ids)
        P = len(prompt_ids)
        base_ids = torch.full((P, L_pad), int(self._pad_token_id), dtype=torch.long)
        base_am = torch.zeros((P, L_pad), dtype=torch.long)
        for i, ids in enumerate(prompt_ids):
            base_ids[i, L_pad - ids.shape[0]:] = ids
            base_am[i, L_pad - ids.shape[0]:] = 1
        input_ids = base_ids.repeat_interleave(G, dim=0).to(model.device)
        attention_mask = base_am.repeat_interleave(G, dim=0).to(model.device)

        # Fully explicit config, so nothing is inherited from the hub's generation_config.json.
        generation_config = GenerationConfig(
            max_new_tokens=self._max_completion_length(),
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=rep,
            pad_token_id=int(self._pad_token_id),
            eos_token_id=eos_ids,
        )
        if not self._printed_gen_config:
            print(
                f"[grpo] sampling: temperature={temperature} top_p={top_p} "
                f"top_k={top_k or 'off'} repetition_penalty={rep} "
                f"max_new_tokens={self._max_completion_length()} stop_ids={eos_ids} | "
                f"beta={self._beta} scale_rewards={self._scale_rewards} "
                f"dynamic_sampling={bool(getattr(self.args, 'dynamic_sampling', False))}"
            )
            self._printed_gen_config = True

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
                    truncated.append(True)  # hit max_new_tokens without stopping
                cids_list.append(completion.cpu())
                row += 1
        return flat_prompts, pids_list, cids_list, truncated

    # ------------------------------------------------------------------
    # Batch construction
    # ------------------------------------------------------------------
    def _build_training_batch(self, pids_list, cids_list):
        """Right-padded [prompt | completion | pad]. cmask = 1 on completion tokens."""
        pad = int(self._pad_token_id)
        seqs, cms = [], []
        for p, c in zip(pids_list, cids_list):
            seqs.append(torch.cat([p, c]))
            cms.append(torch.cat([torch.zeros(len(p), dtype=torch.long),
                                  torch.ones(len(c), dtype=torch.long)]))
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
    # Forward helpers (row-wise to keep the 152k-vocab logits small in VRAM)
    # ------------------------------------------------------------------
    def _tail_logits(self, model, input_ids, attn, keep: int):
        """Logits for the last `keep` positions only. Falls back to slicing full logits."""
        if self._logits_to_keep_ok is not False:
            try:
                out = model(input_ids=input_ids, attention_mask=attn, use_cache=False,
                            logits_to_keep=keep)
                logits = out.logits
                self._logits_to_keep_ok = logits.shape[1] == keep
                return logits if logits.shape[1] == keep else logits[:, -keep:, :]
            except TypeError:
                self._logits_to_keep_ok = False
        out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
        return out.logits[:, -keep:, :]

    @staticmethod
    def _split_lm(model):
        """(backbone, lm_head), so the vocab projection can run in chunks.
        With PEFT, LoRA lives inside the backbone's Linear modules, so it is still applied."""
        m = model.get_base_model() if hasattr(model, "get_base_model") else model
        body = getattr(m, "model", None)
        head = m.get_output_embeddings() if hasattr(m, "get_output_embeddings") else None
        return (body, head) if (body is not None and head is not None) else (None, None)

    def _completion_logps(self, model, input_ids, attn, start, targets, need_entropy):
        """
        Per-token log-probs [B, K-1] for targets = input_ids[:, start+1:], plus optional entropy.
        Never builds the full [B, K, 152k] logits: lm_head runs on `logit_chunk` positions at a
        time and each chunk is checkpointed, so only one chunk of fp32 logits is alive at once.
        """
        temp = float(self.args.temperature)
        chunk = max(int(getattr(self.args, "logit_chunk", 64) or 64), 1)
        body, head = self._split_lm(model)

        if body is None:  # unknown architecture: old path
            keep = input_ids.shape[1] - start
            logits = self._tail_logits(model, input_ids, attn, keep)
            lp = self._token_logps(logits, targets, temperature=temp)
            ent = self._token_entropy(logits, temperature=temp) if need_entropy else None
            return lp, ent

        with self.accelerator.autocast():
            h = body(input_ids=input_ids, attention_mask=attn, use_cache=False).last_hidden_state
        h = h[:, start:-1]  # hidden state at position t predicts token t+1

        def chunk_logp(hs, ts):
            logits = head(hs).float() / temp
            return logits.gather(-1, ts.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)

        lps, ents = [], []
        for s in range(0, h.shape[1], chunk):
            hs, ts = h[:, s:s + chunk], targets[:, s:s + chunk]
            if torch.is_grad_enabled():
                lps.append(checkpoint(chunk_logp, hs, ts, use_reentrant=False))
            else:
                lps.append(chunk_logp(hs, ts))
            if need_entropy:
                with torch.no_grad():
                    lg = F.log_softmax(head(hs.detach()).float() / temp, dim=-1)
                    ents.append(-(lg.exp() * lg).sum(-1))
        return torch.cat(lps, 1), (torch.cat(ents, 1) if need_entropy else None)

    @staticmethod
    def _token_logps(logits, targets, temperature: float = 1.0):
        """logits [B, K, V] at positions s..L-1, targets [B, K-1] = tokens s+1..L-1."""
        rows = []
        for i in range(logits.shape[0]):
            scaled = logits[i, :-1].float() / temperature
            lse = torch.logsumexp(scaled, dim=-1)
            tgt = scaled.gather(-1, targets[i].unsqueeze(-1)).squeeze(-1)
            rows.append(tgt - lse)
        return torch.stack(rows, dim=0)

    @staticmethod
    @torch.no_grad()
    def _token_entropy(logits, temperature: float = 1.0):
        """Per-token entropy of the (temperature-scaled) distribution. Shape [B, K-1]."""
        rows = []
        for i in range(logits.shape[0]):
            log_probs = F.log_softmax(logits[i, :-1].float() / temperature, dim=-1)
            rows.append(-(log_probs.exp() * log_probs).sum(-1))
        return torch.stack(rows, dim=0)

    # ------------------------------------------------------------------
    # Rewards and advantages
    # ------------------------------------------------------------------
    def _compute_rewards(self, flat_prompts, cids_list, **kwargs):
        """Returns (weighted rewards list, per-function metrics dict)."""
        proc = self.processing_class
        completions = [proc.decode(c, skip_special_tokens=True) for c in cids_list]
        cids = [c.tolist() for c in cids_list]
        n = len(completions)

        all_scores = []
        for rf in self.reward_funcs:
            scores = rf(prompts=flat_prompts, completions=completions,
                        completion_ids=cids, **kwargs)
            scores = [0.0 if s is None else float(s) for s in scores]
            if len(scores) != n:
                raise ValueError(f"Reward function {getattr(rf, '__name__', rf)} returned "
                                 f"{len(scores)} scores for {n} completions.")
            all_scores.append(scores)

        weights = getattr(self.args, "reward_weights", None) or [1.0] * len(self.reward_funcs)

        func_metrics = {}
        for rf, scores in zip(self.reward_funcs, all_scores):
            name = getattr(rf, "__name__", "reward_fn")
            t = torch.tensor(scores, dtype=torch.float32)
            func_metrics[f"rewards/{name}/mean"] = t.mean()
            func_metrics[f"rewards/{name}/std"] = t.std() if n > 1 else torch.tensor(0.0)

        combined = [float(sum(w * s for w, s in zip(weights, row))) for row in zip(*all_scores)]
        return combined, func_metrics

    def _advantages(self, r):
        """r: [num_groups, G] rewards -> flat advantages [num_groups * G]."""
        adv = r - r.mean(1, keepdim=True)
        if self._scale_rewards == "group":
            adv = adv / (r.std(1, keepdim=True) + 1e-4)   # unbiased, same as TRL
        elif self._scale_rewards == "batch":
            adv = adv / (r.std() + 1e-4)
        return adv.view(-1)  # identical rewards in a group give advantage 0

    # ------------------------------------------------------------------
    # Core GRPO step
    # ------------------------------------------------------------------
    def _grpo_forward(self, model, prompts, **extra_kwargs):
        args = self.args
        G = int(args.num_generations)
        temp = float(args.temperature)
        device = model.device
        P = len(prompts)
        dynamic = bool(getattr(args, "dynamic_sampling", False)) and self.train_dataset is not None
        max_rounds = max(int(getattr(args, "max_resample_rounds", 0) or 0), 0)

        # 1-3. sample, score, and (optionally) keep only groups with reward variance
        kept = []      # (prompt_ids[G], completion_ids[G], truncated[G], rewards[G])
        first = None   # metrics of the FIRST round only: unbiased view of the policy
        rounds = 0
        cur_prompts, cur_extra = prompts, extra_kwargs
        while True:
            flat_prompts, pids, cids, truncated = self._sample_completions(model, cur_prompts)
            flat_extra = {k: [v for v in vals for _ in range(G)] for k, vals in cur_extra.items()}
            rewards, func_metrics = self._compute_rewards(flat_prompts, cids, **flat_extra)
            r = torch.tensor(rewards, dtype=torch.float32).view(-1, G)
            std = r.std(1)
            if first is None:
                first = {
                    "reward": r.mean(),
                    "reward_std": std.mean(),
                    "frac_reward_zero_std": (std < 1e-6).float().mean(),
                    "completions/mean_length": torch.tensor([float(len(c)) for c in cids]).mean(),
                    "completions/clipped_ratio": torch.tensor(float(sum(truncated)) / max(len(truncated), 1)),
                    **func_metrics,
                }
            for gi in range(r.shape[0]):
                if dynamic and std[gi] < 1e-6:
                    continue
                sl = slice(gi * G, (gi + 1) * G)
                kept.append((pids[sl], cids[sl], truncated[sl], rewards[sl]))
            rounds += 1
            need = P - len(kept)
            if not dynamic or need <= 0 or rounds > max_rounds:
                break
            cur_prompts, cur_extra = self._draw_prompts(need)
        kept = kept[:P]

        metrics = dict(first)
        metrics["dyn/kept_groups_frac"] = torch.tensor(len(kept) / max(P, 1))
        metrics["dyn/sampling_rounds"] = torch.tensor(float(rounds))

        if not kept:
            # Nothing to learn from in this micro-step: contribute an exact zero gradient.
            loss = torch.zeros((), device=device, requires_grad=True) * 1.0
            metrics["loss"] = loss.detach()
            self._accumulate_metrics(metrics)
            return {"loss": loss, "metrics": metrics}

        pids = [p for g in kept for p in g[0]]
        cids = [c for g in kept for c in g[1]]
        trunc = [t for g in kept for t in g[2]]
        r_kept = torch.tensor([x for g in kept for x in g[3]], dtype=torch.float32).view(-1, G)
        adv_tok = self._advantages(r_kept).to(device).unsqueeze(1)

        input_ids, attn, cmask = self._build_training_batch(pids, cids)
        input_ids, attn, cmask = input_ids.to(device), attn.to(device), cmask.to(device)

        # Only completion positions matter: keep logits from (shortest prompt - 1) onward.
        L = input_ids.shape[1]
        keep = L - min(int(p.shape[0]) for p in pids) + 1
        start = L - keep
        targets = input_ids[:, start + 1:]
        mask = cmask[:, start + 1:].float()
        if bool(getattr(args, "mask_truncated_completions", False)):
            mask = mask * torch.tensor([0.0 if t else 1.0 for t in trunc], device=device).unsqueeze(1)
        denom = mask.sum().clamp(min=1.0)

        # 4. policy forward (old == cur on-policy, so one pass is enough)
        cur_logps, ent_tok = self._completion_logps(model, input_ids, attn, start, targets,
                                                    need_entropy=True)
        entropy = (ent_tok * mask).sum() / denom

        # 5. reference forward, only if the KL term is actually used
        ref_logps = None
        if self._beta > 0.0:
            with torch.no_grad():
                if self.ref_model is not None:
                    ref_logps, _ = self._completion_logps(self.ref_model, input_ids, attn,
                                                          start, targets, False)
                elif self._is_peft and hasattr(model, "disable_adapter"):
                    with model.disable_adapter():
                        ref_logps, _ = self._completion_logps(model, input_ids, attn,
                                                              start, targets, False)

        # ratio == 1 on-policy, but its gradient is the policy gradient
        old_logps = cur_logps.detach()
        ratio = torch.exp(cur_logps - old_logps)
        if ref_logps is not None:
            d = ref_logps - cur_logps
            kl_tok = torch.exp(d) - d - 1.0          # k3 estimator, same as TRL
        else:
            kl_tok = torch.zeros_like(cur_logps)

        # 6. loss, normalized by total completion tokens in the micro-batch (TRL bnpo)
        eps = float(_first_attr(args, ("epsilon", "epsilon_low"), 0.2) or 0.2)
        surr1 = ratio * adv_tok
        surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv_tok
        pg_loss = -(torch.min(surr1, surr2) * mask).sum() / denom
        kl_loss = (kl_tok * mask).sum() / denom
        loss = pg_loss + self._beta * kl_loss

        # 7. metrics (names match TRL where possible)
        clip_frac = (((ratio - 1.0).abs() > eps).float() * mask).sum() / denom
        metrics.update({
            "loss": loss.detach(),
            "kl": kl_loss.detach() if ref_logps is not None else torch.tensor(float("nan")),
            "entropy": entropy.detach(),
            "clip_ratio": clip_frac.detach(),
            "adv_abs_mean": adv_tok.abs().mean().detach(),
        })
        self._accumulate_metrics(metrics)
        return {"loss": loss, "metrics": metrics}
"""
eval_heldout.py: greedy, matched before/after evaluation on rows never trained on.

    python eval_heldout.py --scratchpad spell --out eval_base_spell.jsonl      # base model, new prompt
    python eval_heldout.py --scratchpad plain --out eval_base_plain.jsonl      # base model, old prompt
    python eval_heldout.py --adapter ./grpo_checkpoints/final --out eval_trained.jsonl
    python eval_heldout.py --adapter ./grpo_checkpoints/final --samples 8 --out eval_trained_s8.jsonl

With --adapter, --scratchpad and --max_new_tokens default to the values saved in
<adapter>/train_args.json, so the eval prompt always matches the training prompt.
--adapter may also point at a merged model (--save_merged).
"""
import argparse, json, os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from train_grpo import (load_csv, format_prompt, score_completion, expected_words,
                        DEFAULT_MAX_COMPLETION, SCRATCHPAD_MODES)

p = argparse.ArgumentParser()
p.add_argument("--csv", default="heldout_eval.csv")
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--adapter", default=None)
p.add_argument("--out", required=True)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--scratchpad", choices=SCRATCHPAD_MODES, default=None,
               help="default: from <adapter>/train_args.json, else 'spell'")
p.add_argument("--max_new_tokens", type=int, default=None,
               help="default: training max_completion_length (96 plain / 256 spell)")
p.add_argument("--samples", type=int, default=1, help="1 = greedy; >1 = sampled at temperature 1.0 (pass@1 avg)")
args = p.parse_args()

train_args = {}
if args.adapter and os.path.isfile(os.path.join(args.adapter, "train_args.json")):
    with open(os.path.join(args.adapter, "train_args.json"), encoding="utf-8") as f:
        train_args = json.load(f)
mode = args.scratchpad or train_args.get("scratchpad") or "spell"
if args.scratchpad and train_args.get("scratchpad") and args.scratchpad != train_args["scratchpad"]:
    print(f"WARNING: evaluating with scratchpad={args.scratchpad} but the adapter was trained "
          f"with {train_args['scratchpad']}.")
max_new = args.max_new_tokens or train_args.get("max_completion_length") or DEFAULT_MAX_COMPLETION[mode]
print(f"scratchpad={mode} max_new_tokens={max_new} samples={args.samples}")

model_path, adapter = args.model, args.adapter
if adapter and not os.path.isfile(os.path.join(adapter, "adapter_config.json")):
    model_path, adapter = adapter, None   # merged checkpoint: load it directly

tok = AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).to("cuda")
if adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter)
model.eval()

eos = model.generation_config.eos_token_id
stop_ids = sorted({tok.eos_token_id, *(eos if isinstance(eos, (list, tuple)) else [eos])} - {None})
gen_kwargs = dict(max_new_tokens=max_new, eos_token_id=stop_ids, pad_token_id=tok.pad_token_id,
                  repetition_penalty=1.0)
if args.samples > 1:
    gen_kwargs.update(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, num_return_sequences=args.samples)
else:
    gen_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)

rows = load_csv(args.csv)
tot_r = tot_e = tot_tag = tot_trunc = 0.0
n = 0
spelled = []
with open(args.out, "w", encoding="utf-8") as f:
    for s in range(0, len(rows), args.batch):
        chunk = rows[s:s + args.batch]
        enc = tok([format_prompt(r["prompt"], mode) for r in chunk], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        hit_stop = [bool(torch.isin(g, torch.tensor(stop_ids, device=g.device)).any()) for g in gen]
        k = args.samples
        for i, r in enumerate(chunk):
            scores = [score_completion(texts[i * k + j], r["text_used"], r["letter_used"], mode) for j in range(k)]
            rew = sum(sc[0] for sc in scores) / k
            ex = sum(sc[1]["exact"] for sc in scores) / k
            tag = sum(sc[1]["answer"] is not None for sc in scores) / k
            trunc = sum(not hit_stop[i * k + j] for j in range(k)) / k
            sp = [sc[1]["spelled"] for sc in scores if sc[1]["spelled"] is not None]
            spelled.extend(sp)
            tot_r += rew; tot_e += ex; tot_tag += tag; tot_trunc += trunc; n += 1
            f.write(json.dumps({"id": s + i, "text_used": r["text_used"], "letter_used": r["letter_used"],
                                "expected": scores[0][1]["expected"], "answer": scores[0][1]["answer"],
                                "n_words": len(expected_words(r["text_used"])),
                                "reward": rew, "exact": ex, "spelled": scores[0][1]["spelled"],
                                "completion": texts[i * k]}) + "\n")
        print(f"{n}/{len(rows)}  reward {tot_r/n:.3f}  exact {tot_e/n:.3f}", end="\r")
sp_txt = f"  spelled-correctly {sum(spelled)/len(spelled):.3f}" if spelled else ""
print(f"\n{args.out}: n={n}  mean reward {tot_r/n:.3f}  exact accuracy {tot_e/n:.3f}  "
      f"single tag {tot_tag/n:.3f}  truncated {tot_trunc/n:.3f}{sp_txt}")

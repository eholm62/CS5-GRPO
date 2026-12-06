"""
eval_heldout.py: matched before/after evaluation on rows never trained on.
Use the same --format the adapter was trained with.

    python eval_heldout.py --format spell --out eval_base_spell.jsonl
    python eval_heldout.py --format spell --adapter ./grpo_checkpoints/final --out eval_trained_spell.jsonl
"""
import argparse, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import train_grpo as T

p = argparse.ArgumentParser()
p.add_argument("--csv", default="heldout_eval.csv")
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--adapter", default=None)
p.add_argument("--format", choices=["spell", "plain"], default="spell")
p.add_argument("--out", required=True)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--max_new_tokens", type=int, default=None, help="default 128 spell / 96 plain")
p.add_argument("--samples", type=int, default=1, help="1 = greedy; >1 = sampled at temperature 1.0")
args = p.parse_args()
T.FORMAT = args.format
max_new = args.max_new_tokens or (128 if args.format == "spell" else 96)

tok = AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter)
model.eval()

eos = model.generation_config.eos_token_id
stop_ids = sorted({tok.eos_token_id, *(eos if isinstance(eos, (list, tuple)) else [eos])} - {None})
gen = dict(max_new_tokens=max_new, eos_token_id=stop_ids, pad_token_id=tok.pad_token_id, repetition_penalty=1.0)
if args.samples > 1:
    gen.update(do_sample=True, temperature=1.0, top_p=0.95, top_k=0, num_return_sequences=args.samples)
else:
    gen.update(do_sample=False, temperature=None, top_p=None, top_k=None)

rows = T.load_csv(args.csv)
tot_r = tot_e = n = 0
with open(args.out, "w", encoding="utf-8") as f:
    for s in range(0, len(rows), args.batch):
        chunk = rows[s:s + args.batch]
        enc = tok([T.format_prompt(r["prompt"]) for r in chunk], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, **gen)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        k = args.samples
        for i, r in enumerate(chunk):
            sc = [T.score_completion(texts[i * k + j], r["text_used"], r["letter_used"]) for j in range(k)]
            rew = sum(x[0] for x in sc) / k
            ex = sum(x[1]["exact"] for x in sc) / k
            tot_r += rew; tot_e += ex; n += 1
            f.write(json.dumps({"id": s + i, "text_used": r["text_used"], "letter_used": r["letter_used"],
                                "expected": sc[0][1]["expected"], "n_words": len(T.expected_words(r["text_used"])),
                                "reward": rew, "exact": ex, "completion": texts[i * k]}) + "\n")
        print(f"{n}/{len(rows)}  reward {tot_r/n:.3f}  exact {tot_e/n:.3f}", end="\r")
print(f"\n{args.out}: n={n}  format={args.format}  mean reward {tot_r/n:.3f}  exact accuracy {tot_e/n:.3f}")

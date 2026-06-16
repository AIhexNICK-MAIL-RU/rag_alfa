"""Подбор параметров сборки vs sample_submission (прокси-эталон) на выборке вопросов.
Точный скорер метрики: bert-base-multilingual-cased (--model models/mbert).

  python sweep.py --n 400 --model models/mbert
"""
from __future__ import annotations
import argparse, subprocess
import numpy as np
import pandas as pd
from metric import length_coef

# каждый конфиг — список доп. флагов для ext_assemble.py
CFGS = {
    "fixed_short":   ["--budget", "300", "--topp", "2", "--max-sents", "4"],
    "fixed_base":    ["--budget", "550", "--topp", "3", "--max-sents", "6"],
    "adapt_1.0":     ["--target-csv", "sample_submission.csv", "--lenmult", "1.0", "--max-sents", "14", "--topp", "3"],
    "adapt_1.3":     ["--target-csv", "sample_submission.csv", "--lenmult", "1.3", "--max-sents", "14", "--topp", "3"],
    "adapt_1.0_al":  ["--target-csv", "sample_submission.csv", "--lenmult", "1.0", "--max-sents", "14", "--topp", "3", "--align-abstain"],
    "adapt_1.3_al":  ["--target-csv", "sample_submission.csv", "--lenmult", "1.3", "--max-sents", "14", "--topp", "3", "--align-abstain"],
    "adapt_1.3_al_j":["--target-csv", "sample_submission.csv", "--lenmult", "1.3", "--max-sents", "14", "--topp", "3", "--align-abstain", "--junkw", "0.4"],
    "adapt_1.3_al_t2":["--target-csv", "sample_submission.csv", "--lenmult", "1.3", "--max-sents", "14", "--topp", "2", "--align-abstain"],
    "adapt_1.6_al":  ["--target-csv", "sample_submission.csv", "--lenmult", "1.6", "--max-sents", "16", "--topp", "3", "--align-abstain"],
}


def score(pred_csv, ref, idx, scorer, tok, num_layers=None):
    from bert_score import score as bscore
    pred = pd.read_csv(pred_csv)
    pc = [c for c in pred.columns if c != "q_id"][0]
    m = ref.merge(pred[["q_id", pc]], on="q_id", how="inner").iloc[idx]
    preds = m[pc].fillna("").astype(str).tolist()
    refs = m["_ref"].tolist()
    kw = {"num_layers": num_layers} if num_layers else {}
    P, Rc, F = bscore(preds, refs, model_type=scorer, lang="ru",
                      rescale_with_baseline=False, verbose=False, batch_size=64, **kw)
    Rc = Rc.cpu().numpy()
    coefs = np.array([length_coef(len(tok.encode(p, add_special_tokens=False)),
                                  len(tok.encode(r, add_special_tokens=False)))
                      for p, r in zip(preds, refs)])
    ml = np.mean([len(p) for p in preds])
    return float((Rc * coefs).mean()), float(Rc.mean()), float(coefs.mean()), ml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="bert-base-multilingual-cased")
    ap.add_argument("--num-layers", type=int, default=0)
    ap.add_argument("--also", nargs="*", default=[])
    ap.add_argument("--content-only", action="store_true",
                    help="оценивать только на вопросах, где эталон НЕ 'Нет ответа.' (честная оценка контента)")
    args = ap.parse_args()

    ref = pd.read_csv("sample_submission.csv")
    rcol = [c for c in ref.columns if c != "q_id"][0]
    ref = ref.rename(columns={rcol: "_ref"})
    ref["_ref"] = ref["_ref"].fillna("").astype(str)
    pool = np.arange(len(ref))
    if args.content_only:
        pool = pool[ref["_ref"].str.strip().values != "Нет ответа."]
    rng = np.random.RandomState(args.seed)
    idx = np.sort(rng.choice(pool, size=min(args.n, len(pool)), replace=False))
    nl = args.num_layers or None

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)

    res = []
    for c in args.also:
        rl, rc, lc, ml = score(c, ref, idx, args.model, tok, nl)
        res.append((c, rl, rc, lc, ml)); print(f"{c:18s} RL={rl:.5f} R={rc:.4f} L={lc:.3f} len={ml:.0f}", flush=True)
    for name, flags in CFGS.items():
        out = f"sweep_{name}.csv"
        subprocess.run(["python3", "ext_assemble.py", "--out", out, "--abstain", "-6"] + flags,
                       check=True, capture_output=True)
        rl, rc, lc, ml = score(out, ref, idx, args.model, tok, nl)
        res.append((name, rl, rc, lc, ml)); print(f"{name:18s} RL={rl:.5f} R={rc:.4f} L={lc:.3f} len={ml:.0f}", flush=True)

    res.sort(key=lambda x: -x[1])
    print("\n=== РЕЙТИНГ ===")
    for name, rl, rc, lc, ml in res:
        print(f"  {rl:.5f}  R={rc:.4f} L={lc:.3f} len={ml:.0f}  {name}")


if __name__ == "__main__":
    main()

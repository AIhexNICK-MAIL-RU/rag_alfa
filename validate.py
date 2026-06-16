"""Локальная валидация: Recall-L предсказаний против sample_submission (прокси-эталон).

Если current submission.csv (мусорный 0.5B) даёт против sample_submission ~0.41
(совпадает с лидербордом), значит sample_submission ≈ скрытый эталон, и локальной
валидации можно доверять.

  python validate.py <submission.csv> [--n 500] [--seed 0]
"""
from __future__ import annotations
import sys, argparse
import numpy as np
import pandas as pd

from metric import length_coef


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("--ref", default="sample_submission.csv")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="bert-base-multilingual-cased")
    ap.add_argument("--num-layers", type=int, default=9)  # как у bert-base-multilingual-cased в bert_score
    args = ap.parse_args()

    pred = pd.read_csv(args.pred)
    ref = pd.read_csv(args.ref)
    pcol = [c for c in pred.columns if c != "q_id"][0]
    rcol = [c for c in ref.columns if c != "q_id"][0]
    pred = pred[["q_id", pcol]].rename(columns={pcol: "_pred"})
    ref = ref[["q_id", rcol]].rename(columns={rcol: "_ref"})
    m = ref.merge(pred, on="q_id", how="inner")
    m["_pred"] = m["_pred"].fillna("").astype(str)
    m["_ref"] = m["_ref"].fillna("").astype(str)

    if args.n and args.n < len(m):
        m = m.sample(n=args.n, random_state=args.seed).reset_index(drop=True)
    preds = m["_pred"].tolist()
    refs = m["_ref"].tolist()
    print(f"[validate] {len(m)} пар, pred={args.pred}")

    from bert_score import score as bscore
    from transformers import AutoTokenizer
    P, Rc, F = bscore(preds, refs, model_type=args.model, num_layers=args.num_layers,
                      lang="ru", rescale_with_baseline=False, verbose=False, batch_size=64)
    Rc = Rc.cpu().numpy()
    tok = AutoTokenizer.from_pretrained(args.model)
    coefs = []
    for p, r in zip(preds, refs):
        la = len(tok.encode(p, add_special_tokens=False))
        lr = len(tok.encode(r, add_special_tokens=False))
        coefs.append(length_coef(la, lr))
    coefs = np.array(coefs)
    rl = Rc * coefs
    print(f"  BERT-Recall mean = {Rc.mean():.4f}")
    print(f"  length-coef mean = {coefs.mean():.4f}  (==1 у {np.mean(coefs==1):.1%})")
    print(f"  Recall-L  mean   = {rl.mean():.5f}")


if __name__ == "__main__":
    main()

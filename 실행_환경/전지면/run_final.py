"""12~14장 최종 실험 — LG 카탈로그 × 페르소나 여정, 유저 분할 평가.

실행:  ../.venv/bin/python run_final.py  [--quick]
출력:  ../검증_근거/final_eval.json, final_eval.log(표준출력 tee), artifacts_lge.pt
"""
import json
import sys
import time

import torch

from recsys_mvp.eval import evaluate
from recsys_mvp.train import run_pipeline

QUICK = "--quick" in sys.argv
SEED = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 7
CFG = dict(source="lge", sitemap_path="data/lge_sitemap_product-detail-list.xml",
           texts_path="data/lge_product_texts.json", emb_model="BAAI/bge-m3",
           n_personas=40000, max_users=40000, epochs=5, seq_len=24, ranker_epochs=3,
           seed=SEED, train_ratio=0.8, out="artifacts_lge" if SEED == 7 else f"artifacts_lge_s{SEED}")
KD = "--kd" in sys.argv
if KD:
    CFG.update(use_kd=True, out="artifacts_lge_kd")
if QUICK:
    CFG.update(n_personas=6000, max_users=6000, epochs=2, ranker_epochs=2,
               emb_model=None, out="artifacts_quick")


def fmt(r):
    return " ".join(f"{k}={r[k]:.3f}" for k in ("R@3", "R@10", "R@50", "MRR"))


def main():
    t0 = time.time()
    bundle = run_pipeline(**CFG)
    t_train = time.time() - t0
    print(f"== train done {t_train:.0f}s ==")
    out = {"config": CFG, "train_sec": round(t_train),
           "n_eval_users": len(bundle["users"]),
           "eval_uids": [u["uid"] for u in bundle["users"]]}

    t1 = time.time()
    res = evaluate(bundle, seq_len=CFG["seq_len"])
    out["eval_sec"] = round(time.time() - t1)
    print("== 미본 유저 leave-last-out ==")
    for k, v in res.items():
        print(f"  {k:9s} {fmt(v)}  member={v['by_member']}")
    out["all"] = {k: {kk: vv for kk, vv in v.items()} for k, v in res.items()}

    print("== 지면별 R@10 ==")
    surf = sorted(res["ranked"]["by_surface"])
    for k in ("hstu", "alpharec", "graph", "plum", "merged", "ranked"):
        print(f"  {k:9s} " + " ".join(f"{s}={res[k]['by_surface'][s]:.2f}" for s in surf))

    cold = dict(bundle)
    store = bundle["store"]
    keep = [i for i, u in enumerate(bundle["users"]) if len(store.batch.get(u["uid"], [])) <= 3]
    cold["users"] = [bundle["users"][i] for i in keep]
    cold["prof"] = bundle["prof"][keep]
    rc = evaluate(cold, seq_len=CFG["seq_len"])
    print(f"== 콜드 유저(이력<=3) {len(keep)}명 ==")
    for k, v in rc.items():
        print(f"  {k:9s} {fmt(v)}")
    out["cold"] = {"n": len(keep), **{k: {kk: v[kk] for kk in ("R@3", "R@10", "R@50", "MRR")}
                                      for k, v in rc.items()}}

    rp = evaluate(bundle, seq_len=CFG["seq_len"], holdout_action="purchase")
    print("== 구매 타깃 ==")
    for k, v in rp.items():
        print(f"  {k:9s} {fmt(v)}")
    out["purchase"] = {k: {kk: v[kk] for kk in ("R@3", "R@10", "R@50", "MRR")} for k, v in rp.items()}

    path = ("../검증_근거/quick_eval.json" if QUICK else "../검증_근거/final_eval_kd.json" if KD
            else "../검증_근거/final_eval.json" if SEED == 7
            else f"../검증_근거/final_eval_s{SEED}.json")
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(f"saved {path}  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    main()

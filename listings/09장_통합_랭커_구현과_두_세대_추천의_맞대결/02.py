# 전지면/recsys_mvp/kd.py
            fsc = fm.scores(it, ac, mk)  # (B, I) 오프라인 FM 채점
            for b, s in enumerate(batch):
                row = fsc[b][torch.tensor(s["cands"])]
                rank = row.argsort(descending=True).argsort().float()
                soft = F.softmax(-rank / tau, dim=0)
                labels.append(soft)

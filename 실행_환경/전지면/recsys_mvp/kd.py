"""ExFM-lite: FM 점수 테이블 → supervision 계약 → pseudo-label → 보조 헤드 KL.

원본 흐름:
  FM 이 후보별 점수를 오프라인 적재 → VM 이 유저·학습시점으로 조인 →
  같은 (유저, FM버전) 그룹 내 "점수 값 대신 순서"를 pseudo-label 로 → 보조 헤드 KL.
"""
import torch
import torch.nn.functional as F

from .models.hstu import encode_batch


def distill_ranker(fm, samples, text, prof, tau=2.0, seq_len=64):
    """각 샘플의 후보 세트에 FM 점수를 매기고, 그룹 내 순위 → softmax pseudo-label."""
    fm.eval()
    labels = []
    with torch.no_grad():
        for i in range(0, len(samples), 64):
            batch = samples[i:i + 64]
            it, ac, mk = encode_batch([s["events"] for s in batch], seq_len)  # FM 학습 길이와 같게
            fsc = fm.scores(it, ac, mk)  # (B, I) FM 점수 테이블
            for b, s in enumerate(batch):
                row = fsc[b][torch.tensor(s["cands"])]
                rank = row.argsort(descending=True).argsort().float()  # 그룹 내 순위
                soft = F.softmax(-rank / tau, dim=0)  # 순위→분포 (값 불안정 → 순서 사용)
                labels.append(soft)
    return torch.stack(labels)


def train_fm(*a, **kw):  # 별칭 — 파이프라인에서 가독성용
    from .train import train_seq_model
    return train_seq_model(*a, **kw)

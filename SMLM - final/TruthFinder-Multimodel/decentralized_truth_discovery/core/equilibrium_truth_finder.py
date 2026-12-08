"""EqO-RepW 的加权选优、离群判定和在线信誉更新。"""

from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np


@dataclass
class _SourceHistory:
    r: float
    h: int = 0
    m: int = 0
    n: int = 0


class EquilibriumTruthFinder:
    """以多媒体相似度适配 Equilibrium Oracle 的无审计信誉机制。"""

    def __init__(
        self,
        *,
        initial_reputation=0.5,
        min_reputation=1e-3,
        lam=2.5,
        r_rep=0.05,
        p0=0.05,
        nu=1.5,
        kappa=1.5,
    ):
        if not all(isfinite(value) for value in (initial_reputation, min_reputation, lam, r_rep, p0, nu, kappa)):
            raise ValueError("EqO-RepW 参数必须为有限值。")
        if not 0 < min_reputation <= initial_reputation <= 1:
            raise ValueError("EqO-RepW 的初始信誉必须在信誉下限与 1 之间。")
        if lam <= 0 or r_rep < 0 or p0 < 0 or nu <= 1 or kappa <= 1:
            raise ValueError("EqO-RepW 要求正的 MAD 带宽、非负奖惩和大于 1 的超线性指数。")
        self.initial_reputation = initial_reputation
        self.min_reputation = min_reputation
        self.lam, self.r_rep, self.p0 = lam, r_rep, p0
        self.nu, self.kappa = nu, kappa
        self.source_state: dict[str, _SourceHistory] = {}

    def reset_history(self):
        """清空所有来源的信誉与计数。"""
        self.source_state.clear()

    reset = reset_history

    def reputations_for(self, websites):
        """读取来源信誉快照，未参与过的来源使用初始信誉。"""
        return {
            source: self.source_state[source].r if source in self.source_state else self.initial_reputation
            for source in map(str, websites)
        }

    def get_source_reliability(self, website=None):
        """读取信誉和历史计数，保留 SenteTruth 的 credibility 字段。"""
        if website is None:
            return {source: self.get_source_reliability(source) for source in self.source_state}
        state = self.source_state.get(str(website))
        if state is None:
            state = _SourceHistory(self.initial_reputation)
        return {**asdict(state), "credibility": state.r}

    def select(self, websites, similarity_matrix):
        """返回最高分候选、内点标记和得分，保留调用方的矩阵与信誉状态。"""
        sources = tuple(map(str, websites))
        count = len(sources)
        if not count or len(set(sources)) != count:
            raise ValueError("EqO-RepW 要求至少一个候选，且同一对象中来源不能重复。")

        affinity = np.array(similarity_matrix, dtype=np.float64, copy=True)
        if affinity.shape != (count, count) or not np.isfinite(affinity).all():
            raise ValueError("EqO-RepW 相似度矩阵的形状必须与来源数匹配，且元素必须为有限值。")
        if (affinity < -1e-12).any() or (affinity > 1 + 1e-12).any():
            raise ValueError("EqO-RepW 相似度必须落在 [0, 1]。")
        # 沿用 Ours 的加权选优，分母和支持度均排除当前候选。
        np.clip(affinity, 0.0, 1.0, out=affinity)
        np.fill_diagonal(affinity, 0.0)
        reputations = self.reputations_for(sources)
        weights = np.array([reputations[source] for source in sources], dtype=np.float64)
        peer_weights = weights.sum() - weights
        scores = np.divide(affinity @ weights, peer_weights, out=np.zeros(count), where=peer_weights > 0)
        winner = max(range(count), key=lambda i: (scores[i], weights[i], -i))

        # MAD 继续将胜出候选的自相似度视为 1。
        agreement = affinity[:, winner].copy()
        agreement[winner] = 1.0
        deviation = np.abs(agreement - np.median(agreement))
        mad = np.median(deviation)
        inliers = deviation <= (self.lam * mad if mad > 1e-12 else 1e-9)
        if not inliers.any():
            inliers.fill(True)
        return winner, inliers, scores

    def update(self, verdicts):
        """每个参与来源更新一次，使用本次任务之前的计数计算奖惩。"""
        for website, inlier in verdicts.items():
            source = str(website)
            state = self.source_state.setdefault(source, _SourceHistory(self.initial_reputation))
            if inlier:
                clean_ratio = state.h / state.n if state.n else 0.5
                delta = self.r_rep * clean_ratio ** self.nu
            else:
                delta = -self.p0 * (1 + state.m) ** self.kappa
            state.r = min(1.0, max(self.min_reputation, state.r + delta))
            state.h += int(inlier)
            state.m += int(not inlier)
            state.n += 1

    def select_and_update(self, websites, similarity_matrix):
        """执行单对象任务的选优、离群判定和在线更新。"""
        sources = tuple(map(str, websites))
        winner, inliers, scores = self.select(sources, similarity_matrix)
        self.update(dict(zip(sources, inliers.tolist())))
        return winner, inliers, scores

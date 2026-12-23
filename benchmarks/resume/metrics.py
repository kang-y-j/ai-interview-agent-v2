"""Binary chunk relevance and evidence coverage for one ranked query."""
from math import log2


def evaluate(ranking, evidence, cutoffs=(1, 3, 5, 10)):
    """evidence is a list of groups. Any chunk in each group proves that fact."""
    ranking = list(ranking)
    groups = [set(group) for group in evidence]
    if not groups or not all(groups):
        raise ValueError("모든 근거에 정답 청크가 필요합니다.")
    if len(set(ranking)) != len(ranking):
        raise ValueError("검색 순위에 같은 청크가 두 번 등장했습니다.")
    relevant = set.union(*groups)
    ranks = [i for i, c in enumerate(ranking, 1) if c in relevant]
    # 첫 정답이 몇 위인지 평가한다. 전체 질문의 RR 평균이 MRR이다.
    result = {"RR": 1 / ranks[0] if ranks else 0.0}
    for k in cutoffs:
        if not 1 <= k <= len(ranking):
            raise ValueError("K는 1 이상 검색 결과 수 이하여야 합니다.")
        top = set(ranking[:k])
        hits = len(top & relevant)
        result[f"Recall@{k}"] = hits / len(relevant)
        result[f"Precision@{k}"] = hits / k
        # 이진 관련도. 상위에 정답 청크가 있을수록 높은 점수를 준다.
        dcg = sum(1 / log2(r + 1) for r in ranks if r <= k)
        ideal = sum(1 / log2(r + 1) for r in range(1, min(k, len(relevant)) + 1))
        result[f"nDCG@{k}"] = dcg / ideal
        # 중복된 근거는 한 번만 요구하고 서로 다른 근거는 모두 요구한다.
        covered = sum(bool(top & group) for group in groups)
        result[f"EvidenceRecall@{k}"] = covered / len(groups)
        result[f"Complete@{k}"] = int(covered == len(groups))
    return result

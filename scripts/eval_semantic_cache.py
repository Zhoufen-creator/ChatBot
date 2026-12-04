"""Đánh giá model cho Semantic Cache trên bộ cặp câu có nhãn (tests/data/semantic_cache_pairs.json).

Cách chạy:
    python scripts/eval_semantic_cache.py bi:BAAI/bge-m3 ce:BAAI/bge-reranker-v2-m3

- bi:<model>  : bi-encoder, điểm = cosine giữa hai vector.
- ce:<model>  : cross-encoder, đọc cả hai câu cùng lúc rồi chấm điểm.
- judge:<model>: LLM local qua Ollama, điểm = P(YES) đọc từ logprob (vd: judge:qwen3:4b-instruct-2507-q4_K_M).

Với mỗi model in ra: AUC, recall tại ngưỡng đạt precision 100% / >=97%, và độ trễ.
Ưu tiên precision vì trả nhầm câu trả lời của câu hỏi khác tệ hơn là gọi lại LLM.
"""

import io
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from app.services.cache_service import _identifier_tokens, identifiers_conflict  # noqa: E402

PAIRS = json.loads((ROOT / "tests" / "data" / "semantic_cache_pairs.json").read_text(encoding="utf-8"))["pairs"]


def score_bi(name: str, a: list[str], b: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name)
    prefix = "query: " if "e5" in name.lower() else ""
    va = model.encode([prefix + x for x in a], normalize_embeddings=True, batch_size=16)
    vb = model.encode([prefix + x for x in b], normalize_embeddings=True, batch_size=16)
    return np.sum(va * vb, axis=1)


def score_ce(name: str, a: list[str], b: list[str]) -> np.ndarray:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(name, max_length=256)
    # Đối xứng hóa: trung bình điểm (A,B) và (B,A) vì bài toán trùng nghĩa không có chiều.
    s1 = model.predict(list(zip(a, b)), batch_size=16, activation_fn=None)
    s2 = model.predict(list(zip(b, a)), batch_size=16, activation_fn=None)
    return 1 / (1 + np.exp(-(np.asarray(s1) + np.asarray(s2)) / 2))


def score_judge(name: str, a: list[str], b: list[str]) -> np.ndarray:
    from app.services.cache_service import judge_probability

    out = []
    for x, y in zip(a, b):
        t = time.perf_counter()
        p = judge_probability(x, y, model=name)
        JUDGE_LATENCY.append(time.perf_counter() - t)
        out.append(-1.0 if p is None else p)
    return np.array(out)


JUDGE_LATENCY: list[float] = []


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def recall_at_precision(scores: np.ndarray, labels: np.ndarray, min_precision: float) -> tuple[float, float]:
    best = (0.0, float("inf"))
    for t in sorted(set(scores.tolist())):
        pred = scores >= t
        if not pred.any():
            continue
        precision = labels[pred].mean()
        recall = pred[labels == 1].mean()
        if precision >= min_precision and recall > best[0]:
            best = (float(recall), float(t))
    return best


def main() -> None:
    a = [p[0] for p in PAIRS]
    b = [p[1] for p in PAIRS]
    labels = np.array([p[2] for p in PAIRS])
    blocked = np.array([identifiers_conflict(_identifier_tokens(x), _identifier_tokens(y)) for x, y in zip(a, b)])
    print(f"{len(PAIRS)} cặp: {labels.sum()} cùng nghĩa, {(labels == 0).sum()} khác nghĩa; "
          f"lọc mã số chặn {blocked.sum()} cặp (trong đó {(blocked & (labels == 1)).sum()} cặp cùng nghĩa bị chặn oan)")

    for spec in sys.argv[1:]:
        kind, name = spec.split(":", 1)
        start = time.perf_counter()
        scores = {"bi": score_bi, "ce": score_ce, "judge": score_judge}[kind](name, a, b)
        per_pair_ms = (time.perf_counter() - start) * 1000 / len(PAIRS)
        final = np.where(blocked, -1.0, scores)
        r100, t100 = recall_at_precision(final, labels, 1.0)
        r97, t97 = recall_at_precision(final, labels, 0.97)
        print(f"\n== {spec}  (~{per_pair_ms:.0f} ms/cặp kể cả tải model)")
        print(f"  AUC={auc(scores, labels):.3f}  | precision 100%: recall={r100:.0%} @ {t100:.2e}"
              f"  | precision≥97%: recall={r97:.0%} @ {t97:.2e}")
        if kind == "judge":
            lat = np.array(JUDGE_LATENCY)
            print(f"  độ trễ LLM: trung vị {np.median(lat)*1000:.0f} ms, p90 {np.percentile(lat, 90)*1000:.0f} ms")
            JUDGE_LATENCY.clear()
        order = np.argsort(-final)
        top_neg = [i for i in order if labels[i] == 0][:3]
        low_pos = [i for i in order[::-1] if labels[i] == 1 and not blocked[i]][:3]
        for i in top_neg:
            print(f"   khác nghĩa điểm cao {final[i]:.2e}: {a[i][:45]} | {b[i][:45]}")
        for i in low_pos:
            print(f"   cùng nghĩa điểm thấp {final[i]:.2e}: {a[i][:45]} | {b[i][:45]}")


if __name__ == "__main__":
    main()

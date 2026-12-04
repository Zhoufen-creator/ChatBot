"""Đánh giá router chế độ Tự động (Jev) trên tests/data/router_cases.json.

CẢNH BÁO: script gọi API TypeSafe thật cho từng câu (tốn phí token đầu vào). Cần TYPESAFE_API_KEY trong .env.

Cách chạy:
    python scripts/eval_router.py            # chạy toàn bộ
    python scripts/eval_router.py --limit 10 # thử nhanh 10 câu đầu
"""

import argparse
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from app.config import ROUTER_RAG_THRESHOLD, TYPESAFE_API_KEY  # noqa: E402
from app.services.router_service import ask_jev, build_state  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Chỉ chạy N câu đầu (0 = tất cả)")
    args = parser.parse_args()
    if not TYPESAFE_API_KEY:
        sys.exit("Chưa có TYPESAFE_API_KEY trong .env")

    data = json.loads((ROOT / "tests" / "data" / "router_cases.json").read_text(encoding="utf-8"))
    cases = data["cases"][: args.limit or None]
    rows, latencies = [], []
    for case in cases:
        started = time.perf_counter()
        p = ask_jev(build_state(case["question"], case.get("history", []), data["documents"]))
        latencies.append(time.perf_counter() - started)
        if p is None:
            sys.exit(f"Gọi Jev thất bại ở câu: {case['question']} (xem log cảnh báo ở trên)")
        rows.append((p, case["rag"], case["question"]))

    print(f"{len(rows)} câu, độ trễ trung vị {sorted(latencies)[len(latencies) // 2] * 1000:.0f} ms\n")
    for threshold in (0.3, 0.4, 0.5, 0.6, 0.7):
        pred = [p >= threshold for p, _, _ in rows]
        tp = sum(1 for (_, y, _), h in zip(rows, pred) if h and y)
        fp = sum(1 for (_, y, _), h in zip(rows, pred) if h and not y)
        fn = sum(1 for (_, y, _), h in zip(rows, pred) if not h and y)
        acc = sum(1 for (_, y, _), h in zip(rows, pred) if h == bool(y)) / len(rows)
        mark = "  <- ngưỡng hiện tại" if threshold == ROUTER_RAG_THRESHOLD else ""
        print(f"ngưỡng {threshold:.1f}: accuracy={acc:.0%}  RAG thừa={fp}  RAG thiếu={fn}  (đúng RAG={tp}){mark}")

    print("\nCâu bị phân loại sai ở ngưỡng hiện tại:")
    for p, y, q in rows:
        if (p >= ROUTER_RAG_THRESHOLD) != bool(y):
            print(f"  P(RAG)={p:.2f} nhãn={'RAG' if y else 'chat'}: {q}")


if __name__ == "__main__":
    main()

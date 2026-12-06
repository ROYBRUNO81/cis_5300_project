"""Rank correlation between Qwen confidence and paired dev quality scores."""
import json
from pathlib import Path

from scipy.stats import spearmanr

root = Path(__file__).resolve().parents[1] / "results/ms3-utility"
def indexed(suffix):
    with (root / f"dev-bm25-{suffix}.jsonl").open() as stream:
        rows = list(map(json.loads, stream))
    result = {row["example_id"]: row for row in rows}
    assert len(result) == len(rows)
    return result

predictions = indexed("predictions")
scores = indexed("scores")
assert scores.keys() == predictions.keys()
print(f"{len(scores)} continuations from {len({s['paper_id'] for s in scores.values()})} papers")
for metric in ("rougeL_f1", "bertscore_f1"):
    confidence = [predictions[key]["confidence"] for key in scores]
    quality = [row[metric] for row in scores.values()]
    print(metric, round(spearmanr(confidence, quality).statistic, 4))

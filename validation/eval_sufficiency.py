import json
import csv
from typing import List, Dict
from sklearn.metrics import precision_score, recall_score, f1_score


class SufficiencyEvaluator:
    """
    Evaluate sufficiency classifier:
    - Precision
    - Recall
    - F1
    - Avg retrieval count
    """

    def evaluate(self, pred_data: List[Dict], gt_data: Dict):

        y_pred = []
        y_true = []
        retrieval_counts = []

        for item in pred_data:
            qid = item["id"]

            pred_label = item["sufficient"]   # 0/1
            retrieval_count = item["retrieval_times"]

            gt_label = gt_data[qid]["sufficient"]

            y_pred.append(pred_label)
            y_true.append(gt_label)
            retrieval_counts.append(retrieval_count)

        results = {
            "Precision": precision_score(y_true, y_pred),
            "Recall": recall_score(y_true, y_pred),
            "F1": f1_score(y_true, y_pred),
            "AvgRetrievalTimes": sum(retrieval_counts) / len(retrieval_counts),
        }

        return results


if __name__ == "__main__":
    pred_file = "sufficiency_pred.json"
    gt_file = "sufficiency_gt.json"
    output_csv = "sufficiency_metrics.csv"

    with open(pred_file, "r") as f:
        pred_data = json.load(f)

    with open(gt_file, "r") as f:
        gt_data = json.load(f)

    evaluator = SufficiencyEvaluator()
    results = evaluator.evaluate(pred_data, gt_data)

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(results.keys())
        writer.writerow(results.values())
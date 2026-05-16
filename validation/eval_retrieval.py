import json
import csv
from typing import List, Dict
import numpy as np


class RetrievalEvaluator:
    """
    Evaluate retrieval-level metrics:
    - Hits@K
    - MRR
    - Path Recall
    - Avg Hop
    """

    def __init__(self, k_list: List[int] = [1, 3]):
        self.k_list = k_list

    def _hits_at_k(self, pred_list, gt, k):
        return int(gt in pred_list[:k])

    def _mrr(self, pred_list, gt):
        if gt in pred_list:
            return 1.0 / (pred_list.index(gt) + 1)
        return 0.0

    def _path_recall(self, pred_path, gt_path):
        pred_set = set(map(tuple, pred_path))
        gt_set = set(map(tuple, gt_path))
        if len(gt_set) == 0:
            return 0.0
        return len(pred_set & gt_set) / len(gt_set)

    def evaluate(self, pred_data: List[Dict], gt_data: Dict):
        """
        pred_data: list of predictions
        gt_data: dict[id] to ground truth
        """

        hits = {k: [] for k in self.k_list}
        mrr_list = []
        path_recall_list = []
        hop_list = []

        for item in pred_data:
            qid = item["id"]
            pred_entities = item["retrieved_entities"]   # ranked list
            pred_path = item["path"]                     # list of triples
            hop = item["hop"]

            gt = gt_data[qid]
            gt_entity = gt["target"]
            gt_path = gt["path"]

            for k in self.k_list:
                hits[k].append(self._hits_at_k(pred_entities, gt_entity, k))

            mrr_list.append(self._mrr(pred_entities, gt_entity))
            path_recall_list.append(self._path_recall(pred_path, gt_path))
            hop_list.append(hop)

        results = {
            f"Hits@{k}": np.mean(hits[k]) for k in self.k_list
        }
        results["MRR"] = np.mean(mrr_list)
        results["PathRecall"] = np.mean(path_recall_list)
        results["AvgHop"] = np.mean(hop_list)

        return results


if __name__ == "__main__":
    pred_file = "retrieval_pred.json"
    gt_file = "retrieval_gt.json"
    output_csv = "retrieval_metrics.csv"

    with open(pred_file, "r") as f:
        pred_data = json.load(f)

    with open(gt_file, "r") as f:
        gt_data = json.load(f)

    evaluator = RetrievalEvaluator(k_list=[1, 3])
    results = evaluator.evaluate(pred_data, gt_data)

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(results.keys())
        writer.writerow(results.values())
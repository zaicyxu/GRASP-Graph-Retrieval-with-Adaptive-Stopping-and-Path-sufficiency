import json
import csv
from typing import List, Dict
from collections import Counter
from bert_score import score


class GenerationEvaluator:
    """
    Evaluate generation-level metrics:
    - EM
    - Token F1
    - BERTScore
    - Hallucination Rate
    """

    def _token_f1(self, pred, gt):
        pred_tokens = pred.split()
        gt_tokens = gt.split()

        common = Counter(pred_tokens) & Counter(gt_tokens)
        num_same = sum(common.values())

        if num_same == 0:
            return 0.0

        precision = num_same / len(pred_tokens)
        recall = num_same / len(gt_tokens)

        return 2 * precision * recall / (precision + recall)

    def _exact_match(self, pred, gt):
        return int(pred.strip() == gt.strip())

    def _hallucination_rate(self, pred_entities, path_entities):
        if len(pred_entities) == 0:
            return 0.0

        hallucinated = [e for e in pred_entities if e not in path_entities]
        return len(hallucinated) / len(pred_entities)

    def evaluate(self, pred_data: List[Dict], gt_data: Dict):

        em_list = []
        f1_list = []
        hallucination_list = []

        pred_texts = []
        gt_texts = []

        for item in pred_data:
            qid = item["id"]
            pred_answer = item["answer"]
            pred_entities = item["answer_entities"]
            path_entities = item["path_entities"]

            gt_answer = gt_data[qid]["answer"]

            em_list.append(self._exact_match(pred_answer, gt_answer))
            f1_list.append(self._token_f1(pred_answer, gt_answer))
            hallucination_list.append(
                self._hallucination_rate(pred_entities, path_entities)
            )

            pred_texts.append(pred_answer)
            gt_texts.append(gt_answer)

        # BERTScore
        P, R, F1 = score(pred_texts, gt_texts, lang="en", verbose=False)

        results = {
            "EM": sum(em_list) / len(em_list),
            "TokenF1": sum(f1_list) / len(f1_list),
            "BERTScore_F1": F1.mean().item(),
            "HallucinationRate": sum(hallucination_list) / len(hallucination_list),
        }

        return results


if __name__ == "__main__":
    pred_file = "generation_pred.json"
    gt_file = "generation_gt.json"
    output_csv = "generation_metrics.csv"

    with open(pred_file, "r") as f:
        pred_data = json.load(f)

    with open(gt_file, "r") as f:
        gt_data = json.load(f)

    evaluator = GenerationEvaluator()
    results = evaluator.evaluate(pred_data, gt_data)

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(results.keys())
        writer.writerow(results.values())
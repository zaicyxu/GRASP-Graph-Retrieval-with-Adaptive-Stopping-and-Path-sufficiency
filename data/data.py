import os
import json
import random
from tqdm import tqdm


class Config:
    def __init__(self):
        base = os.path.dirname(os.path.abspath(__file__))

        self.input_paths = [
            os.path.join(base, "multihop_part_0.jsonl"),
            os.path.join(base, "multihop_part_1.jsonl"),
            os.path.join(base, "multihop_part_2.jsonl"),
            os.path.join(base, "multihop_part_3.jsonl"),
        ]

        # 👉 输出到同目录（不会再错）
        self.output_paths = [
            os.path.join(base, "rank_part_0.jsonl"),
            os.path.join(base, "rank_part_1.jsonl"),
            os.path.join(base, "rank_part_2.jsonl"),
            os.path.join(base, "rank_part_3.jsonl"),
        ]

        self.neg_size = 5


class RankDataBuilder:

    def __init__(self, cfg):
        self.cfg = cfg

    def parse_cur(self, state):
        if "[CUR]" in state:
            return state.split("[CUR]")[1].split("[PATH]")[0].strip()
        return state

    def run_single(self, input_path, output_path):
        fw = open(output_path, "w", encoding="utf-8")

        total = 0

        with open(input_path, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc=os.path.basename(input_path)):
                item = json.loads(line)

                query = item["query"]   # ❗你这个数据是确定有的

                for step in item["steps"]:
                    actions = step["actions"]
                    label = step["label"]

                    if label >= len(actions):
                        continue

                    pos = actions[label]

                    neg_pool = [a for i, a in enumerate(actions) if i != label]
                    if len(neg_pool) == 0:
                        continue

                    neg = random.sample(
                        neg_pool,
                        min(self.cfg.neg_size, len(neg_pool))
                    )

                    cur = self.parse_cur(step["state"])

                    sample = {
                        "query": query,
                        "cur": cur,
                        "pos": pos,
                        "neg": neg
                    }

                    fw.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    total += 1

        fw.close()
        print(f"✅ {output_path} -> {total} samples")

    def run(self):
        for inp, out in zip(self.cfg.input_paths, self.cfg.output_paths):
            self.run_single(inp, out)


if __name__ == "__main__":
    cfg = Config()
    builder = RankDataBuilder(cfg)
    builder.run()
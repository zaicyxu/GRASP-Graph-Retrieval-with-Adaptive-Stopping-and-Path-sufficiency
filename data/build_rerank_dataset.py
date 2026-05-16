import os
import json
import random
import re
import torch
import torch.nn.functional as F
from neo4j import GraphDatabase
from transformers import AutoTokenizer, AutoModel


class RerankDataBuilder:

    def __init__(self):
        self.uri = "bolt://localhost:7687"
        self.username = "neo4j"
        self.password = "12345678"

        self.output_dir = "../data/data_rerank"
        os.makedirs(self.output_dir, exist_ok=True)

        self.samples_per_file = 50000
        self.num_files = 4

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model_name = "sentence-transformers/all-MiniLM-L6-v2"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self.model.eval()

        self.model_relations = ["Treats", "Causes", "Associate", "Cotreat", "Negative_Correlate"]

    def get_driver(self):
        return GraphDatabase.driver(self.uri, auth=(self.username, self.password))

    def clean(self, x):
        if x.isupper():
            return x.lower()
        return re.sub(r'([a-z])([A-Z])', r'\1 \2', x).lower()

    def path_to_text(self, h, r1, m, r2, t):
        return f"{h} {r1} {m} {r2} {t}"

    # ===== YOUR QUERY LOGIC (UNCHANGED) =====
    def build_query(self, h, t):
        h = self.clean(h)
        t = self.clean(t)

        q1 = [
            f"can {h} cause {t}",
            f"is {h} related to {t}",
            f"does {h} lead to {t}",
            f"{h} cause {t}?",
            f"{t} because of {h}?",
        ]

        q2 = [
            f"i have {h} and now i feel {t}",
            f"after getting {h} i started having {t}",
            f"{h} then {t} happened",
            f"dealing with {h} recently and now {t}",
            f"{h} followed by {t}",
        ]

        q3 = [
            f"i was fine before but after {h} i got {t}, could they be connected",
            f"{h} is the only thing changed and now {t} appears",
            f"since i had {h} i keep getting {t}",
            f"before {h} no issue, now {t} happens",
            f"{h} might be why {t} is happening",
        ]

        q4 = [
            f"im worried that {h} is causing {t}",
            f"this is scary, {h} and now {t}",
            f"should i worry about {h} leading to {t}",
            f"this is stressing me out, {h} then {t}",
            f"im not sure but {h} might cause {t}",
        ]

        q5 = [
            f"{h} maybe cause {t}",
            f"{h} -> {t} ???",
            f"{t} after {h} normal?",
            f"{h} {t} relation",
            f"{h} cause {t} or not",
        ]

        q6 = [
            f"i have been dealing with {h} for a while and recently started noticing {t}, not sure if related",
            f"ever since i got {h} i feel like {t} shows up more often, is that possible",
            f"i didnt have issues before but after {h} now experiencing {t}",
            f"i started with {h} and then gradually {t} appeared, coincidence?",
            f"not sure if this makes sense but {h} and {t} both happening",
        ]

        q7 = [
            f"{h} {t}",
            f"{h} side effect {t}",
            f"{t} caused by {h}",
            f"{h} vs {t}",
            f"{h} and {t}",
        ]

        q8 = [
            f"is {t} caused by {h} or something else",
            f"{h} or other reasons for {t}",
            f"why {t} after {h} not before",
            f"{h} vs other causes of {t}",
            f"{t} only happens when {h}",
        ]

        q9 = [
            f"{h} cause",
            f"{t} after",
            f"{h} why {t}",
            f"{h} then",
            f"{t} why",
        ]

        q10 = [
            f"anyone knows if {h} can cause {t}",
            f"has anyone experienced {t} after {h}",
            f"does anyone know about {h} and {t}",
            f"people say {h} leads to {t}, true?",
            f"heard {h} might cause {t}, is that real",
        ]

        q11 = [
            f"not sure if {h} caused {t} or the other way",
            f"{h} and {t} came together, which caused which",
            f"{t} started when {h} happened",
            f"maybe {h} maybe something else causing {t}",
            f"{t} shows up after {h}, not sure why",
        ]

        q12 = [
            f"{h} {t}",
            f"{h} -> {t}",
            f"{t} {h}",
            f"{h}/{t}",
            f"{h}+{t}",
        ]

        q13 = [
            f"{h.replace('a', '')} cause {t}",
            f"{h} caus {t}",
            f"{h} -> {t}???",
            f"{h} {t} idk",
            f"{h} {t} pls",
        ]

        pool = q1 + q2 + q3 + q4 + q5 + q6 + q7 + q8 + q9 + q10 + q11 + q12 + q13

        q = random.choice(pool)

        if random.random() < 0.4:
            q += random.choice(["?", "??", "???", "...", "!!"])
        if random.random() < 0.3:
            q = q.lower()
        if random.random() < 0.2:
            q = q.replace(" ", "")

        return q

    # ===== ENCODE =====
    def encode_batch(self, texts, batch_size=256):
        outputs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]

            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                out = self.model(**inputs)

            emb = out.last_hidden_state[:, 0]
            emb = F.normalize(emb, dim=1)

            outputs.append(emb.cpu())  # keep on CPU

        return torch.cat(outputs, dim=0)

    def load_paths(self):
        driver = self.get_driver()

        query = """
        MATCH (h)-[r1]->(m)-[r2]->(t)
        WHERE type(r1) IN $rels AND type(r2) IN $rels
        RETURN h.name AS h, type(r1) AS r1, m.name AS m, type(r2) AS r2, t.name AS t
        LIMIT 200000
        """

        with driver.session() as session:
            results = session.run(query, rels=self.model_relations)
            paths = [(r["h"], r["r1"], r["m"], r["r2"], r["t"]) for r in results]

        driver.close()
        print(f"[Loaded] {len(paths)} paths")
        return paths

    def build_pool(self, paths):
        texts = [self.path_to_text(*p) for p in paths]
        print("[Encoding pool...]")
        emb = self.encode_batch(texts)
        return texts, emb  # stay on CPU

    # ===== HARD NEG (FIX + ACCELERATION) =====
    def hard_negatives(self, q_emb, pos, texts, emb):

        device = q_emb.device
        chunk_size = 20000

        all_scores = []
        all_idx = []

        for i in range(0, len(emb), chunk_size):
            chunk = emb[i:i+chunk_size].to(device)

            scores = torch.matmul(q_emb, chunk.T).squeeze(0)

            vals, idxs = torch.topk(scores, 5)

            all_scores.extend(vals.tolist())
            all_idx.extend((idxs + i).tolist())

        pairs = list(zip(all_scores, all_idx))
        pairs.sort(key=lambda x: x[0], reverse=True)

        negs = []
        for _, i in pairs:
            if texts[i] != pos:
                negs.append(texts[i])
            if len(negs) >= 8:
                break

        return negs

    def generate(self):

        paths = self.load_paths()
        texts, emb = self.build_pool(paths)

        for file_idx in range(self.num_files):

            out_path = os.path.join(self.output_dir, f"part_{file_idx}.jsonl")

            with open(out_path, "w", encoding="utf-8") as f:

                for i in range(self.samples_per_file):

                    h, r1, m, r2, t = random.choice(paths)

                    query = self.build_query(h, t)
                    positive = self.path_to_text(h, r1, m, r2, t)

                    q_emb = self.encode_batch([query]).to(self.device)

                    hard = self.hard_negatives(q_emb, positive, texts, emb)

                    medium = []
                    for _ in range(3):
                        h2, r1_, m_, r2_, t2 = random.choice(paths)
                        if random.random() < 0.5:
                            h2 = h
                        else:
                            t2 = t
                        medium.append(self.path_to_text(h2, r1_, m_, r2_, t2))

                    easy = [
                        self.path_to_text(*random.choice(paths))
                        for _ in range(2)
                    ]

                    candidates = list(set([positive] + hard + medium + easy))

                    item = {
                        "query": query,
                        "candidates": [
                            {"text": c, "label": 1 if c == positive else 0}
                            for c in candidates
                        ]
                    }

                    f.write(json.dumps(item, ensure_ascii=False) + "\n")

                    if i % 2000 == 0:
                        print(f"[File {file_idx}] {i}/{self.samples_per_file}")

            print(f"[Saved] {out_path}")

        print("DONE")

    def run(self):
        self.generate()


if __name__ == "__main__":
    RerankDataBuilder().run()
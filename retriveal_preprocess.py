import os
import pickle
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModel
from neo4j import GraphDatabase


class RetrievalPreprocessor:
    """Stable full preprocessing pipeline"""

    def __init__(
        self,
        model_name: str,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_password: str,
        emb_dim: int = 128,
        batch_size: int = 32
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.graph_pkl_path = os.path.join(base_dir, "graph_emb.pkl")
        print("[PATH]", self.graph_pkl_path)

        self.batch_size = batch_size

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

        self.encoder = AutoModel.from_pretrained(model_name).to(self.device)
        self.encoder.eval()

        if self.device == "cuda":
            self.encoder = self.encoder.half()

        self.proj = nn.Linear(self.encoder.config.hidden_size, emb_dim).to(self.device)

        if self.device == "cuda":
            self.proj = self.proj.half()

        self.node2id: Dict[str, int] = {}
        self.graph: Dict[int, List[int]] = {}
        self.node_embeddings = None

        self.driver = GraphDatabase.driver(
            neo4j_uri,
            auth=(neo4j_user, neo4j_password)
        )

    def run(self, query: str):
        if os.path.isfile(self.graph_pkl_path):
            print("[INFO] Load cached...")
            self._load()
        else:
            print("[INFO] Build graph + embedding...")
            self._build_graph_stream()
            print(f"[INFO] Nodes: {len(self.node2id)}")
            self._encode_nodes()
            self._save()

        query_emb = self._encode_query(query)

        return {
            "query_emb": query_emb,
            "node_embeddings": self.node_embeddings
        }

    def _build_graph_stream(self):
        node2id = self.node2id
        graph = self.graph

        total = 0

        cypher = """
        MATCH (h)-[r]->(t)
        RETURN h.name AS h, t.name AS t
        """

        with self.driver.session() as session:
            result = session.run(cypher)

            for record in result:
                h = record["h"]
                t = record["t"]

                if not isinstance(h, str) or not isinstance(t, str):
                    continue
                if h.strip() == "" or t.strip() == "":
                    continue

                if h not in node2id:
                    node2id[h] = len(node2id)
                if t not in node2id:
                    node2id[t] = len(node2id)

                h_id = node2id[h]
                t_id = node2id[t]

                graph.setdefault(h_id, []).append(t_id)

                total += 1
                if total % 10000 == 0:
                    print(f"[GRAPH] edges={total}, nodes={len(node2id)}")

        print("[GRAPH] Done")

    def _encode_nodes(self):
        id2node = {v: k for k, v in self.node2id.items()}
        texts = [id2node[i] for i in range(len(id2node))]

        texts = [t for t in texts if isinstance(t, str) and t.strip() != ""]

        embeddings = []
        total = len(texts)

        for i in range(0, total, self.batch_size):
            batch = texts[i:i + self.batch_size]

            try:
                inputs = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True
                ).to(self.device)
            except Exception as e:
                print("[TOKENIZER ERROR SAMPLE]", batch[:5])
                raise e

            with torch.inference_mode():
                outputs = self.encoder(**inputs)

            cls = outputs.last_hidden_state[:, 0].clone().detach()

            emb = self.proj(cls)
            emb = F.normalize(emb, dim=1).cpu()

            embeddings.append(emb)

            if i % (self.batch_size * 20) == 0:
                print(f"[EMB] {i}/{total}")

        self.node_embeddings = torch.cat(embeddings, dim=0)

        print("[EMB] Done")

    def _encode_query(self, query: str):
        inputs = self.tokenizer(
            query,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)

        with torch.inference_mode():
            outputs = self.encoder(**inputs)

        cls = outputs.last_hidden_state[:, 0].clone().detach()

        emb = self.proj(cls)
        emb = F.normalize(emb, dim=1).cpu()

        return emb.squeeze(0)

    def _save(self):
        with open(self.graph_pkl_path, "wb") as f:
            pickle.dump({
                "node2id": self.node2id,
                "graph": self.graph,
                "node_embeddings": self.node_embeddings
            }, f)

        print("[SAVE] OK ->", self.graph_pkl_path)

    def _load(self):
        with open(self.graph_pkl_path, "rb") as f:
            data = pickle.load(f)

        self.node2id = data["node2id"]
        self.graph = data["graph"]
        self.node_embeddings = data["node_embeddings"]

        print("[LOAD] OK")


if __name__ == "__main__":
    preprocessor = RetrievalPreprocessor(
        model_name="distilbert-base-uncased",
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="12345678",
        batch_size=32
    )

    result = preprocessor.run("init query")

    print("[DONE]", result["node_embeddings"].shape)

    preprocessor.driver.close()
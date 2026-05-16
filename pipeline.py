import torch
from transformers import AutoTokenizer
from google import genai
from neo4j import GraphDatabase

import configuration as cfg
from retriveal_preprocess import RetrievalPreprocessor
from retriveal.model import AdaptiveGraphSearcher
from sufficiency_model import SufficiencySystem


class InferenceSystem:
    """
    Full pipeline:
    query → retrieval → path → cypher query → sufficiency → Gemini
    """

    def __init__(self, device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")

        # Preprocessor
        self.preprocessor = RetrievalPreprocessor(
            model_name="distilbert-base-uncased",
            neo4j_uri=cfg.NEO4J_URI,
            neo4j_user=cfg.NEO4J_USER,
            neo4j_password=cfg.NEO4J_PASSWORD,
            batch_size=32
        )
        self.preprocessor._load()

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

        # Retrieval Model
        self.retrieval_model = AdaptiveGraphSearcher()
        self.retrieval_model.load_state_dict(
            torch.load("retrieval/best_model.pt", map_location=self.device)
        )
        self.retrieval_model.to(self.device)
        self.retrieval_model.eval()

        # Sufficiency Model
        self.sufficiency_model = SufficiencySystem(query_dim=128)
        self.sufficiency_model.load_state_dict(
            torch.load("sufficiency_model.pt", map_location=self.device)
        )
        self.sufficiency_model.to(self.device)
        self.sufficiency_model.eval()

        # Neo4j
        self.driver = GraphDatabase.driver(
            cfg.NEO4J_URI,
            auth=(cfg.NEO4J_USER, cfg.NEO4J_PASSWORD)
        )

        # Gemini
        self.gemini_client = genai.Client()

    def run(self, query: str):

        # Encode query
        query_emb = self.preprocessor.run(query)["query_emb"].to(self.device)

        inputs = self.tokenizer(
            query,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)

        max_iter = 3

        for _ in range(max_iter):

            # Retrieval
            path = self.retrieval_model.search(
                query_input_ids=inputs["input_ids"],
                query_attention_mask=inputs["attention_mask"],
                graph_retriever=self.preprocessor,
                tokenizer=self.tokenizer
            )

            # Graph Query
            knowledge = self._query_neo4j(path)

            # Convert path → tensor
            node_embeddings, logits, chosen_idx = self._convert_path(path)

            # Sufficiency
            prob = self.sufficiency_model(
                query_emb.unsqueeze(0),
                node_embeddings,
                logits,
                chosen_idx
            )

            if prob.item() > 0.5:
                return self._call_gemini(query, knowledge)

        return self._call_gemini(query, knowledge)

    def _query_neo4j(self, path):
        """
        Convert path → Cypher and query Neo4j
        """

        results = []

        with self.driver.session() as session:
            for step in path:
                src = step["from"]
                rel = step["relation"]
                dst = step["to"]

                if rel == "STOP":
                    continue

                cypher = f"""
                MATCH (a {{name: $src}})-[r]->(b {{name: $dst}})
                RETURN a.name AS src, type(r) AS rel, b.name AS dst
                LIMIT 5
                """

                records = session.run(cypher, src=src, dst=dst)

                for record in records:
                    results.append(
                        f"{record['src']} -[{record['rel']}]-> {record['dst']}"
                    )

        return results

    def _convert_path(self, path):
        """
        Convert path to tensor (minimal consistent version)
        """

        T = len(path)
        D = 128
        K = 10

        node_embeddings = torch.zeros(1, T, D, device=self.device)
        logits = torch.zeros(1, T, K, device=self.device)
        chosen_idx = torch.zeros(1, T, dtype=torch.long, device=self.device)

        for t, step in enumerate(path):
            logits[0, t, 0] = step["score"]
            chosen_idx[0, t] = 0

        return node_embeddings, logits, chosen_idx

    def _call_gemini(self, query, knowledge):
        """
        Call Gemini API
        """
        context = "\n".join(knowledge)

        prompt = f"""
                You are a medical reasoning assistant.
                Given a user query and retrieved medical knowledge graph facts, provide a precise and safe answer.
                Query:
                {query}
                
                Knowledge:
                {context}
                
                Requirements:
                - Use evidence step-by-step
                - Be medically cautious
                - If uncertain, say so
                - Provide final clear answer
                
                Answer:
                """

        response = self.gemini_client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=prompt,
        )

        return response.text


if __name__ == "__main__":
    system = InferenceSystem()
    query = input("Enter query: ")
    result = system.run(query)

    print("\n=== FINAL RESULT ===\n")
    print(result)
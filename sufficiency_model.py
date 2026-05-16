import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import configuration as cfg

from retriveal_preprocess import RetrievalPreprocessor


class SufficiencySystem(nn.Module):
    """
    End-to-end sufficiency classification system.
    Input:
        - query embedding (q_cls)
        - ranked multi-hop search path
    Output:
        - sufficiency probability
    """

    def __init__(self, query_dim=128, hidden_dim=256, device=None):
        super().__init__()

        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")

        # classifier: query + path + scalar + interaction
        self.classifier = nn.Sequential(
            nn.Linear(query_dim * 2 + 6 + 1, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)
        )

        self.to(self.device)

    def extract_features(self, node_embeddings, logits, chosen_idx):
        """
        Extract trajectory-level features from ranked multi-hop search path.
        """
        B, T, D = node_embeddings.shape

        # path embedding
        h_path = node_embeddings.mean(dim=1)  # (B, D)

        # selected scores
        selected_scores = logits.gather(2, chosen_idx.unsqueeze(-1)).squeeze(-1)
        score_mean = selected_scores.mean(dim=1)
        score_max = selected_scores.max(dim=1).values

        # gap
        top2_vals = torch.topk(logits, k=2, dim=2).values
        gap = top2_vals[:, :, 0] - top2_vals[:, :, 1]
        gap_mean = gap.mean(dim=1)
        gap_min = gap.min(dim=1).values

        # entropy
        prob = F.softmax(logits, dim=2)
        entropy = -(prob * torch.log(prob + 1e-12)).sum(dim=2)
        entropy_mean = entropy.mean(dim=1)

        # path length
        path_length = torch.full((B,), float(T), device=logits.device)

        # scalar features
        scalar = torch.stack([
            score_mean,
            score_max,
            gap_mean,
            gap_min,
            entropy_mean,
            path_length
        ], dim=1)

        # stable normalization (fix)
        scalar = scalar / (scalar.abs().mean(dim=1, keepdim=True) + 1e-6)

        return h_path, scalar

    def forward(self, q_cls, node_embeddings, logits, chosen_idx):
        """
        Forward pass for sufficiency prediction.
        """
        h_path, scalar = self.extract_features(node_embeddings, logits, chosen_idx)

        # interaction feature (important)
        interaction = (q_cls * h_path).sum(dim=1, keepdim=True)

        z = torch.cat([q_cls, h_path, scalar, interaction], dim=1)

        logits = self.classifier(z)

        return torch.sigmoid(logits).squeeze(-1)

    def load_data(self, jsonl_files, preprocessor):
        """
        Load dataset and encode queries.
        """
        dataset = []

        for file in jsonl_files:
            with open(file, "r") as f:
                for line in f:
                    item = json.loads(line)

                    query = item["query"]

                    # FIX: do NOT call run()
                    query_emb = preprocessor._encode_query(query)

                    dataset.append({
                        "q_cls": query_emb,
                        "node_embeddings": torch.tensor(item["node_embeddings"], dtype=torch.float32),
                        "logits": torch.tensor(item["logits"], dtype=torch.float32),
                        "chosen_idx": torch.tensor(item["chosen_idx"], dtype=torch.long),
                        "label": item["label"]
                    })

        return dataset

    def collate_fn(self, batch):
        """
        Custom collate function for batching.
        """
        q_cls = torch.stack([x["q_cls"] for x in batch])
        node_embeddings = torch.stack([x["node_embeddings"] for x in batch])
        logits = torch.stack([x["logits"] for x in batch])
        chosen_idx = torch.stack([x["chosen_idx"] for x in batch])
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.float32)

        return q_cls, node_embeddings, logits, chosen_idx, labels

    def train_model(self, dataloader, epochs=5, lr=1e-4):
        """
        Standard training loop.
        """
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr)
        criterion = nn.BCELoss()

        for epoch in range(epochs):
            self.train()
            total_loss = 0

            for q_cls, node_emb, logits, chosen_idx, label in dataloader:
                q_cls = q_cls.to(self.device)
                node_emb = node_emb.to(self.device)
                logits = logits.to(self.device)
                chosen_idx = chosen_idx.to(self.device)
                label = label.to(self.device)

                pred = self(q_cls, node_emb, logits, chosen_idx)

                loss = criterion(pred, label)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            print(f"Epoch {epoch+1}: Loss = {total_loss / len(dataloader):.4f}")

    def save_model(self, path="sufficiency_model.pt"):
        """
        Save trained model weights.
        """
        torch.save(self.state_dict(), path)


if __name__ == "__main__":
    preprocessor = RetrievalPreprocessor(
        model_name="distilbert-base-uncased",
        neo4j_uri=cfg.NEO4J_URI,
        neo4j_user=cfg.NEO4J_USER,
        neo4j_password=cfg.NEO4J_PASSWORD,
        batch_size=32
    )

    preprocessor.run("init")

    jsonl_files = [
        "mutihop_part_0.jsonl",
        "mutihop_part_1.jsonl",
        "mutihop_part_2.jsonl",
        "mutihop_part_3.jsonl"
    ]

    model = SufficiencySystem(query_dim=128)

    dataset = model.load_data(jsonl_files, preprocessor)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        collate_fn=model.collate_fn
    )

    model.train_model(dataloader, epochs=5)
    model.save_model()
    preprocessor.driver.close()
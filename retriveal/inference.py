"""
inference.py
推理接口：图检索器 + 模型推理 + 结果展示
"""

import json
import faiss
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from transformers import AutoTokenizer

from data_utils import Vocabulary, parse_action, is_stop
from model import AdaptiveGraphSearcher
from train import load_checkpoint



class GraphRetriever:
    """
    封装图数据库的检索接口。

    实际使用时可替换为:
      - Neo4j 查询
      - 已全局 embedding 的向量数据库 (FAISS)
      - 预加载的邻接表

    当前实现: 从 JSONL 构建内存邻接表 + FAISS 向量检索
    """

    def __init__(self, vocab: Vocabulary):
        self.vocab = vocab
        # 邻接表: node_name → [(relation, dst_node)]
        self.adj: Dict[str, List[Tuple[str, str]]] = {}
        # 节点 embedding 索引 (可选, 用于 ANN 检索起始节点)
        self.node_embeddings: Optional[np.ndarray] = None
        self.node_id_to_name: Dict[int, str] = vocab.id2node

    def build_from_jsonl(self, jsonl_path: str):
        """从训练数据构建邻接表"""
        import json
        with open(jsonl_path, "r") as f:
            for line in f:
                obj = json.loads(line.strip())
                for action in [obj["pos"]] + obj["neg"]:
                    if is_stop(action):
                        continue
                    src, rel, dst = parse_action(action)
                    if src not in self.adj:
                        self.adj[src] = []
                    edge = (rel, dst)
                    if edge not in self.adj[src]:
                        self.adj[src].append(edge)

        print(f"Graph built: {len(self.adj)} nodes, "
              f"{sum(len(v) for v in self.adj.values())} edges")

    def load_node_embeddings(self, emb_matrix: np.ndarray):
        """
        加载预计算的节点 embedding 矩阵 (num_nodes, emb_dim)
        用于从 query 向量检索最相似的起始节点
        """

        self.node_embeddings = emb_matrix.astype(np.float32)
        emb_dim = emb_matrix.shape[1]
        # L2 归一化后做内积检索 (等价于余弦相似度)
        faiss.normalize_L2(self.node_embeddings)
        self.faiss_index = faiss.IndexFlatIP(emb_dim)
        self.faiss_index.add(self.node_embeddings)

    def get_start_nodes(
        self, query_vec: np.ndarray, top_k: int = 5
    ) -> List[str]:
        """
        给定 query embedding，检索最相关的起始节点
        query_vec: (1, H) numpy array
        """
        if self.node_embeddings is None:
            # Fallback: 返回词表中所有实体 (不推荐用于大图)
            return list(self.adj.keys())[:top_k]

        vec = query_vec.astype(np.float32)
        faiss.normalize_L2(vec)
        _, indices = self.faiss_index.search(vec, top_k)
        return [
            self.node_id_to_name[i]
            for i in indices[0]
            if i in self.node_id_to_name
        ]

    def get_neighbors(self, node_name: str) -> List[Tuple[str, str]]:
        """返回节点的所有出边 [(relation, dst_node)]"""
        return self.adj.get(node_name, [])


class GraphSearchPipeline:
    """
    端到端推理 Pipeline:
      query string → 多 hop 搜索路径
    """

    def __init__(
        self,
        model: AdaptiveGraphSearcher,
        retriever: GraphRetriever,
        tokenizer: AutoTokenizer,
        device: torch.device,
        max_query_len: int = 64,
        max_action_len: int = 32,
        stop_threshold: float = 0.5,
        top_k_start: int = 3,
        top_k_expand: int = 5,
    ):
        self.model = model
        self.retriever = retriever
        self.tokenizer = tokenizer
        self.device = device
        self.max_query_len = max_query_len
        self.max_action_len = max_action_len
        self.stop_threshold = stop_threshold
        self.top_k_start = top_k_start
        self.top_k_expand = top_k_expand

    def _encode_query(self, query: str) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = self.tokenizer(
            query,
            max_length=self.max_query_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return (
            enc["input_ids"].to(self.device),
            enc["attention_mask"].to(self.device),
        )

    def _encode_candidates(
        self,
        candidates: List[Tuple[str, str, str]],  # [(rel, dst, src), ...]
    ) -> Dict[str, torch.Tensor]:
        texts, n_ids, r_ids = [], [], []
        for rel, dst, src in candidates:
            if rel == "STOP":
                texts.append("stop search")
                n_ids.append(0)
                r_ids.append(0)
            else:
                texts.append(f"{src} {rel} {dst}")
                n_ids.append(self.retriever.vocab.get_node_id(dst))
                r_ids.append(self.retriever.vocab.get_rel_id(rel))

        enc = self.tokenizer(
            texts,
            max_length=self.max_action_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].unsqueeze(0).to(self.device),      # (1,K,L)
            "attention_mask": enc["attention_mask"].unsqueeze(0).to(self.device),
            "node_ids": torch.tensor(n_ids, device=self.device).unsqueeze(0),     # (1,K)
            "rel_ids":  torch.tensor(r_ids, device=self.device).unsqueeze(0),
        }

    @torch.no_grad()
    def search(
        self,
        query: str,
        start_node: Optional[str] = None,   # 若指定则跳过向量检索
        verbose: bool = True,
    ) -> List[Dict]:
        """
        执行多 hop 搜索，返回路径列表
        """
        self.model.eval()

        # 1. 编码 query
        q_ids, q_mask = self._encode_query(query)
        cls_emb, token_emb = self.model.query_encoder(q_ids, q_mask)

        # 2. 确定起始节点
        if start_node is not None:
            frontier = [start_node]
        else:
            query_vec = cls_emb.cpu().numpy()
            frontier = self.retriever.get_start_nodes(
                query_vec, top_k=self.top_k_start
            )

        if verbose:
            print(f"\n{'='*60}")
            print(f"Query: {query}")
            print(f"Start nodes: {frontier}")
            print(f"{'='*60}")

        path = []
        state = cls_emb.clone()
        path_history = []
        visited = set()
        max_hops = self.model.max_hops

        for hop in range(max_hops):
            best_score    = -1e9
            best_cand     = None
            best_act_emb  = None

            # 对当前 frontier 的每个节点评估候选动作
            for cur_node in frontier:
                if cur_node in visited:
                    continue

                neighbors = self.retriever.get_neighbors(cur_node)
                if not neighbors:
                    continue

                # 构建候选 (STOP 排在最后，便于模型学会停止)
                candidates = [(rel, dst, cur_node) for rel, dst in neighbors]
                candidates.append(("STOP", cur_node, cur_node))

                enc = self._encode_candidates(candidates)

                # Action encoding
                action_emb = self.model.action_encoder(
                    enc["input_ids"], enc["attention_mask"],
                    enc["node_ids"],  enc["rel_ids"],
                )  # (1, K, H)

                # Scoring
                scores = self.model.scorer(
                    cls_emb, token_emb, action_emb, q_mask
                )  # (1, K)

                top_score_val, top_idx_val = scores[0].max(dim=0)

                if top_score_val.item() > best_score:
                    best_score   = top_score_val.item()
                    best_cand    = candidates[top_idx_val.item()]
                    best_act_emb = action_emb[0, top_idx_val]  # (H,)

            if best_cand is None:
                if verbose:
                    print(f"Hop {hop}: No candidates found, stopping.")
                break

            # 停止决策
            stop_logit = self.model.stop_gate(cls_emb, state, hop)
            stop_prob  = torch.sigmoid(stop_logit).item()

            rel, dst, src = best_cand
            explicit_stop = (rel == "STOP")
            gate_stop     = (stop_prob > self.stop_threshold)
            should_stop   = explicit_stop or gate_stop

            step_info = {
                "hop":          hop + 1,
                "from":         src,
                "relation":     rel if rel != "STOP" else "—",
                "to":           dst if rel != "STOP" else "(END)",
                "score":        round(best_score, 4),
                "stop_prob":    round(stop_prob, 4),
                "stopped_by":   "model_choice" if explicit_stop
                                else "stop_gate" if gate_stop
                                else "continue",
            }
            path.append(step_info)

            if verbose:
                arrow = f"{src}  --[{rel}]-->  {dst}" if not explicit_stop \
                        else f"{src}  [STOP]"
                print(
                    f"Hop {hop+1}: {arrow}\n"
                    f"         score={best_score:.4f}  "
                    f"stop_prob={stop_prob:.4f}"
                )

            if should_stop:
                if verbose:
                    print(f"         ↳ Stopped ({'explicit' if explicit_stop else 'gate'})")
                break

            # 状态更新
            hist = (torch.stack(path_history, dim=1) if path_history else None)
            state = self.model.state_updater(
                best_act_emb.unsqueeze(0), state, hist
            )
            path_history.append(best_act_emb.unsqueeze(0))

            visited.add(src)
            # 展开 top-k 邻居作为下一轮 frontier
            next_neighbors = self.retriever.get_neighbors(dst)
            frontier = [n[1] for n in next_neighbors[:self.top_k_expand]]
            if not frontier:
                frontier = [dst]

        if verbose:
            print(f"\nFinal path ({len(path)} hops):")
            for s in path:
                print(f"  {s['hop']}. {s['from']} --[{s['relation']}]--> {s['to']}")

        return path


def load_pipeline(
    checkpoint_path: str,
    vocab_path: str,
    data_path: str,
    model_name: str = "dmis-lab/biobert-base-cased-v1.2",
    hidden_dim: int = 256,
    device_str: str = "cuda",
) -> GraphSearchPipeline:

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    # 加载词表
    with open(vocab_path) as f:
        vocab_data = json.load(f)
    vocab = Vocabulary()
    vocab.node2id = vocab_data["node2id"]
    vocab.id2node = {int(v): k for k, v in vocab_data["node2id"].items()}
    vocab.rel2id  = vocab_data["rel2id"]
    vocab.id2rel  = {int(v): k for k, v in vocab_data["rel2id"].items()}

    # 构建图检索器
    retriever = GraphRetriever(vocab)
    retriever.build_from_jsonl(data_path)

    # 初始化模型
    model = AdaptiveGraphSearcher(
        model_name=model_name,
        hidden_dim=hidden_dim,
        num_nodes=vocab.num_nodes,
        num_relations=vocab.num_relations,
    ).to(device)
    load_checkpoint(checkpoint_path, model)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    return GraphSearchPipeline(
        model=model,
        retriever=retriever,
        tokenizer=tokenizer,
        device=device,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--vocab",      type=str, required=True)
    parser.add_argument("--data",       type=str, required=True)
    parser.add_argument("--query",      type=str,
                        default="Can Infant Death influence biological processes?")
    parser.add_argument("--start_node", type=str, default=None)
    args = parser.parse_args()

    pipeline = load_pipeline(
        checkpoint_path=args.checkpoint,
        vocab_path=args.vocab,
        data_path=args.data,
    )

    path = pipeline.search(
        query=args.query,
        start_node=args.start_node,
        verbose=True,
    )

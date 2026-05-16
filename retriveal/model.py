"""
model.py
自适应图搜索模型完整实现

架构总览:
  QueryEncoder          → 将 query 文本编码为语义向量
  ActionEncoder         → 将候选动作 (文本/结构化) 编码为向量
  NodeEmbedding         → 可学习的节点/关系 embedding table
  CrossAttentionScorer  → query vs action 的 attention 打分
  StopGate              → 预测当前节点是否应该停止搜索
  AdaptiveGraphSearcher → 组合以上模块，端到端前向传播 + 推理
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
from typing import Dict, List, Optional, Tuple



class QueryEncoder(nn.Module):
    """
    用预训练 BERT 编码 query 文本。
    输出:
        cls_emb  : (B, H)   [CLS] 向量，代表 query 全局语义
        token_emb: (B, L, H) 所有 token 向量，供 cross-attention 使用
    """

    def __init__(self, model_name: str = "dmis-lab/biobert-base-cased-v1.2",
                 output_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        bert_hidden = self.bert.config.hidden_size      # 通常 768

        # 投影到统一隐层维度
        self.proj = nn.Sequential(
            nn.Linear(bert_hidden, output_dim),
            nn.LayerNorm(output_dim),
            nn.Dropout(dropout),
        )
        self.token_proj = nn.Linear(bert_hidden, output_dim)

    def forward(
        self,
        input_ids: torch.Tensor,        # (B, L)
        attention_mask: torch.Tensor,   # (B, L)
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb   = self.proj(out.last_hidden_state[:, 0, :])       # (B, H)
        token_emb = self.token_proj(out.last_hidden_state)           # (B, L, H)
        return cls_emb, token_emb


# 2.  Action Encoder  (Share BERT + MLP)
class ActionEncoder(nn.Module):
    """
    将动作文本（如 "Infant Death Associate Premature Birth"）
    以及可选的结构化 (节点id, 关系id) 一起编码。

    text_emb   : BERT [CLS]
    struct_emb : node_emb + rel_emb  (可选，需传入 NodeEmbedding)
    final_emb  = MLP( concat(text_emb, struct_emb) )   或仅 text_emb
    """

    def __init__(
        self,
        model_name: str = "dmis-lab/biobert-base-cased-v1.2",
        output_dim: int = 256,
        node_embedding: Optional["NodeEmbedding"] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        bert_hidden = self.bert.config.hidden_size
        self.node_embedding = node_embedding

        if node_embedding is not None:
            fuse_dim = bert_hidden + node_embedding.embed_dim * 2
        else:
            fuse_dim = bert_hidden

        self.proj = nn.Sequential(
            nn.Linear(fuse_dim, output_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim * 2, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(
        self,
        input_ids: torch.Tensor,        # (B, K, L) 或 (B, L)
        attention_mask: torch.Tensor,
        node_ids: Optional[torch.Tensor] = None,   # (B, K) 或 (B,)
        rel_ids:  Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        支持两种调用方式：
          - 单个动作: input_ids (B, L) → 输出 (B, output_dim)
          - K 个候选: input_ids (B, K, L) → 输出 (B, K, output_dim)
        """
        batched_k = (input_ids.dim() == 3)

        if batched_k:
            B, K, L = input_ids.shape
            ids  = input_ids.view(B * K, L)
            mask = attention_mask.view(B * K, L)
        else:
            B, L = input_ids.shape
            K = 1
            ids, mask = input_ids, attention_mask

        out = self.bert(input_ids=ids, attention_mask=mask)
        text_emb = out.last_hidden_state[:, 0, :]   # (B*K, bert_hidden)

        if self.node_embedding is not None and node_ids is not None:
            n_ids = node_ids.view(-1) if batched_k else node_ids
            r_ids = rel_ids.view(-1)  if batched_k else rel_ids
            n_emb = self.node_embedding.get_node(n_ids)   # (B*K, E)
            r_emb = self.node_embedding.get_rel(r_ids)    # (B*K, E)
            text_emb = torch.cat([text_emb, n_emb, r_emb], dim=-1)

        emb = self.proj(text_emb)   # (B*K, output_dim)

        if batched_k:
            emb = emb.view(B, K, -1)
        return emb


# 3.  Node & Relation Embedding Table
class NodeEmbedding(nn.Module):
    """
    可学习的节点 & 关系 embedding，作为结构化先验。
    初始化可以用预训练的图 embedding（如 TransE / RotatE）。
    """

    def __init__(self, num_nodes: int, num_relations: int, embed_dim: int = 128,
                 padding_idx: int = 0):
        super().__init__()
        self.embed_dim = embed_dim
        self.node_emb = nn.Embedding(num_nodes,     embed_dim, padding_idx=padding_idx)
        self.rel_emb  = nn.Embedding(num_relations, embed_dim, padding_idx=padding_idx)
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.node_emb.weight.data)
        nn.init.xavier_uniform_(self.rel_emb.weight.data)

    def get_node(self, ids: torch.Tensor) -> torch.Tensor:
        return self.node_emb(ids)

    def get_rel(self, ids: torch.Tensor) -> torch.Tensor:
        return self.rel_emb(ids)

    def load_pretrained(self, node_emb_matrix: torch.Tensor,
                        rel_emb_matrix: torch.Tensor):
        """加载预训练图 embedding"""
        self.node_emb.weight.data.copy_(node_emb_matrix)
        self.rel_emb.weight.data.copy_(rel_emb_matrix)


# 4.  Cross-Attention Scorer
class CrossAttentionScorer(nn.Module):
    """
    计算 query 对每个候选动作的 attention 得分。

    实现两层机制：
      Layer-1: 全局对齐  CLS_query · action_emb
      Layer-2: token-level cross-attention  query_tokens → action_emb
    最终得分 = α * global_score + (1-α) * token_score
    """

    def __init__(self, hidden_dim: int = 256, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim

        # token-level cross-attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.score_proj = nn.Linear(hidden_dim, 1)

        # 可学习融合权重
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        cls_emb:    torch.Tensor,   # (B, H)   query [CLS]
        token_emb:  torch.Tensor,   # (B, L, H) query tokens
        action_emb: torch.Tensor,   # (B, K, H) K 个候选动作
        query_mask: Optional[torch.Tensor] = None,  # (B, L) bool, True=pad
    ) -> torch.Tensor:
        """
        返回每个候选动作的 logit 分数，shape: (B, K)
        """
        B, K, H = action_emb.shape

        # Layer-1: 全局点积得分
        # (B, H) → (B, 1, H) → broadcast 与 (B, K, H) 点积
        global_score = torch.bmm(
            cls_emb.unsqueeze(1),           # (B, 1, H)
            action_emb.transpose(1, 2)      # (B, H, K)
        ).squeeze(1) / math.sqrt(H)         # (B, K)

        # Layer-2: token cross-attention score
        # 对每个 action，用 action_emb 作为 Query 去 attend query_tokens
        # action_emb: (B, K, H) → (B*K, 1, H) as Q
        # token_emb:  (B, L, H) → (B*K, L, H) as K,V
        token_scores = []
        token_expand = token_emb.unsqueeze(1).expand(-1, K, -1, -1)  # (B, K, L, H)
        token_expand = token_expand.reshape(B * K, token_emb.size(1), H)

        action_q = action_emb.reshape(B * K, 1, H)

        key_padding_mask = None
        if query_mask is not None:
            # MultiheadAttention: key_padding_mask True = ignored
            key_padding_mask = (~query_mask.bool()).unsqueeze(1).expand(-1, K, -1)
            key_padding_mask = key_padding_mask.reshape(B * K, -1)

        attended, _ = self.cross_attn(
            query=action_q,
            key=token_expand,
            value=token_expand,
            key_padding_mask=key_padding_mask,
        )  # (B*K, 1, H)

        token_score = self.score_proj(attended.squeeze(1))   # (B*K, 1)
        token_score = token_score.view(B, K)                 # (B, K)

        # 融合
        alpha = torch.sigmoid(self.alpha)
        score = alpha * global_score + (1 - alpha) * token_score
        return score   # (B, K)


# 5.  Stop Gate
class StopGate(nn.Module):
    """
    给定 query 语义 + 当前搜索状态（历史累积信息），
    预测是否应该停止搜索。
    """

    def __init__(self, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # hop 位置编码（最大支持 10 hop）
        self.hop_enc = nn.Embedding(10, hidden_dim)

    def forward(
        self,
        query_emb: torch.Tensor,    # (B, H)
        state_emb: torch.Tensor,    # (B, H)
        hop_idx: int = 0,
    ) -> torch.Tensor:

        B = query_emb.size(0)
        hop_emb = self.hop_enc(
            torch.full((B,), hop_idx, dtype=torch.long, device=query_emb.device)
        )  # (B, H)

        combined = torch.cat([query_emb, state_emb, hop_emb], dim=-1)  # (B, 3H)
        return self.gate(combined)   # (B, 1)


# 6.  Search State Updater  (GRU-based)
class SearchStateUpdater(nn.Module):
    """
    维护跨 hop 的搜索状态记忆。
    每一步: state_t = GRU(chosen_action_emb, state_{t-1})

    同时有一个 attention 机制，让 state 关注历史选择的动作序列。
    """

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)

        # 历史路径 self-attention（让 state 回顾整条路径）
        self.path_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=4, batch_first=True
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        action_emb: torch.Tensor,       # (B, H) 当前选中动作的 embedding
        prev_state: torch.Tensor,        # (B, H) 上一步状态
        path_history: Optional[torch.Tensor] = None,  # (B, T, H) 历史轨迹
    ) -> torch.Tensor:

        # GRU 更新
        new_state = self.gru(action_emb, prev_state)   # (B, H)

        # 若有历史轨迹，做 self-attention 增强
        if path_history is not None and path_history.size(1) > 0:
            query = new_state.unsqueeze(1)    # (B, 1, H)
            attended, _ = self.path_attn(query, path_history, path_history)
            new_state = self.layer_norm(new_state + attended.squeeze(1))

        return new_state   # (B, H)


# 7. AdaptiveGraphSearcher
class AdaptiveGraphSearcher(nn.Module):
    """
    端到端自适应图搜索模型

    训练模式  (forward):
        输入一条 (query, cur_node, candidates=[pos]+negs)
        输出 action_logits: (B, K+1)，其中 index=0 对应正样本

    推理模式  (search):
        给定 query 和图检索接口，自动迭代多 hop 直到 STOP
    """

    def __init__(
        self,
        model_name: str = "dmis-lab/biobert-base-cased-v1.2",
        hidden_dim: int = 256,
        num_nodes: int = 10000,
        num_relations: int = 50,
        node_embed_dim: int = 128,
        num_heads: int = 4,
        max_hops: int = 5,
        share_encoder: bool = True,    # query/action 是否共享 BERT
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_hops = max_hops

        #节点 & 关系 Embedding
        self.node_embedding = NodeEmbedding(num_nodes, num_relations, node_embed_dim)

        # 文本编码器
        self.query_encoder = QueryEncoder(model_name, hidden_dim, dropout)

        if share_encoder:
            # Action Encoder 复用 Query Encoder 的 BERT 权重（减少参数，适合小数据）
            self.action_encoder = ActionEncoder(
                model_name, hidden_dim, self.node_embedding, dropout
            )
            # 权重共享
            self.action_encoder.bert = self.query_encoder.bert
        else:
            self.action_encoder = ActionEncoder(
                model_name, hidden_dim, self.node_embedding, dropout
            )

        # 打分 & 控制
        self.scorer       = CrossAttentionScorer(hidden_dim, num_heads, dropout)
        self.stop_gate    = StopGate(hidden_dim, dropout)
        self.state_updater = SearchStateUpdater(hidden_dim)

        # 当前节点 embedding 投影（用于初始化搜索状态）
        self.node_state_proj = nn.Sequential(
            nn.Linear(node_embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    # 训练前向传播
    def forward(
        self,
        # query
        query_input_ids:      torch.Tensor,   # (B, L_q)
        query_attention_mask: torch.Tensor,   # (B, L_q)
        # current node
        cur_node_id: torch.Tensor,            # (B,)
        # all candidate actions  [pos, neg1, neg2, ...]
        cand_input_ids:   torch.Tensor,       # (B, K, L_a)
        cand_attn_masks:  torch.Tensor,       # (B, K, L_a)
        cand_node_ids:    torch.Tensor,       # (B, K)
        cand_rel_ids:     torch.Tensor,       # (B, K)
        cand_is_stops:    torch.Tensor,       # (B, K)  1=STOP
    ) -> Dict[str, torch.Tensor]:
        """
        返回:
            action_logits : (B, K)  每个候选动作的得分
            stop_logit    : (B, 1)  停止概率 logit
        """
        # 1. 编码 query
        cls_emb, token_emb = self.query_encoder(
            query_input_ids, query_attention_mask
        )  # (B,H), (B,L,H)

        # 2. 用当前节点初始化搜索状态
        cur_node_emb = self.node_embedding.get_node(cur_node_id)   # (B, E)
        state = self.node_state_proj(cur_node_emb)                  # (B, H)

        # 3. 编码候选动作
        action_emb = self.action_encoder(
            cand_input_ids, cand_attn_masks,
            cand_node_ids, cand_rel_ids
        )  # (B, K, H)

        # 4. Cross-attention 打分
        action_logits = self.scorer(
            cls_emb=cls_emb,
            token_emb=token_emb,
            action_emb=action_emb,
            query_mask=query_attention_mask,
        )  # (B, K)

        # 5. 停止门预测（基于 query + 当前节点状态）
        stop_logit = self.stop_gate(cls_emb, state, hop_idx=0)  # (B, 1)

        return {
            "action_logits":  action_logits,        # (B, K)
            "stop_logit":     stop_logit,            # (B, 1)
            "pos_action_emb": action_emb[:, 0, :],  # (B, H) 正样本 emb，用于 in-batch neg
        }

    # 推理接口（多 hop 自动搜索）
    @torch.no_grad()
    def search(
        self,
        query_input_ids:      torch.Tensor,  # (1, L_q)
        query_attention_mask: torch.Tensor,
        graph_retriever,                      # 图检索接口（见 graph_retriever.py）
        tokenizer,
        max_action_len: int = 32,
        stop_threshold: float = 0.5,
        top_k_expand: int = 3,               # 每 hop 展开多少个节点
    ) -> List[Dict]:
        """
        自动多 hop 推理，返回搜索路径。
        graph_retriever.get_neighbors(node_name) → List[(rel, dst_node)]
        """
        self.eval()
        device = query_input_ids.device

        # 编码 query
        cls_emb, token_emb = self.query_encoder(
            query_input_ids, query_attention_mask
        )

        # 起始节点（由图检索器提供初始候选）
        start_nodes = graph_retriever.get_start_nodes(
            cls_emb.cpu().numpy(), top_k=top_k_expand
        )

        path = []
        state = cls_emb.clone()   # 初始状态 = query 语义
        path_history = []
        visited = set()

        frontier = start_nodes[:top_k_expand]

        for hop in range(self.max_hops):
            best_score = -1e9
            best_action = None
            best_action_emb = None

            for cur_node in frontier:
                if cur_node in visited:
                    continue

                # 获取邻居
                neighbors = graph_retriever.get_neighbors(cur_node)
                if not neighbors:
                    continue

                # 构建候选列表（包含 STOP）
                candidates = [("STOP", "STOP", cur_node)] + [
                    (rel, dst, cur_node) for rel, dst in neighbors
                ]

                # 编码所有候选
                cand_texts = []
                cand_n_ids = []
                cand_r_ids = []
                for rel, dst, src in candidates:
                    if rel == "STOP":
                        cand_texts.append("stop search")
                        cand_n_ids.append(0)
                        cand_r_ids.append(0)
                    else:
                        cand_texts.append(f"{src} {rel} {dst}")
                        cand_n_ids.append(
                            graph_retriever.vocab.get_node_id(dst)
                        )
                        cand_r_ids.append(
                            graph_retriever.vocab.get_rel_id(rel)
                        )

                enc = tokenizer(
                    cand_texts,
                    max_length=max_action_len,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                ).to(device)

                n_ids = torch.tensor(cand_n_ids, device=device).unsqueeze(0)
                r_ids = torch.tensor(cand_r_ids, device=device).unsqueeze(0)

                cand_input_ids  = enc["input_ids"].unsqueeze(0)    # (1,K,L)
                cand_attn_masks = enc["attention_mask"].unsqueeze(0)

                # 打分
                action_emb = self.action_encoder(
                    cand_input_ids, cand_attn_masks, n_ids, r_ids
                )  # (1, K, H)
                scores = self.scorer(
                    cls_emb, token_emb, action_emb, query_attention_mask
                )  # (1, K)

                top_score, top_idx = scores[0].max(dim=0)

                if top_score.item() > best_score:
                    best_score = top_score.item()
                    best_cand  = candidates[top_idx.item()]
                    best_action_emb = action_emb[0, top_idx]   # (H,)

            if best_action_emb is None:
                break

            # 检查停止条件
            stop_logit = self.stop_gate(cls_emb, state, hop)
            stop_prob  = torch.sigmoid(stop_logit).item()

            rel, dst, src = best_cand
            is_stop = (rel == "STOP") or (stop_prob > stop_threshold)

            path.append({
                "hop":       hop,
                "from":      src,
                "relation":  rel,
                "to":        dst,
                "score":     best_score,
                "stop_prob": stop_prob,
            })

            if is_stop:
                break

            # 更新状态
            history_tensor = (
                torch.stack(path_history, dim=1) if path_history else None
            )
            state = self.state_updater(
                best_action_emb.unsqueeze(0), state, history_tensor
            )
            path_history.append(best_action_emb.unsqueeze(0))

            visited.add(src)
            frontier = [dst]

        return path

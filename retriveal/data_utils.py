"""
data_utils.py
数据加载、预处理、词表构建
"""

import json
import re
from collections import defaultdict
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer



@dataclass
class SearchStep:
    """
    单条训练样本，对应 JSONL 中的一行
    表示在某个搜索状态下，模型需要做出的一步决策
    """
    query: str                      # 原始问题
    cur_node: str                   # 当前所在节点
    pos_action: str                 # 正确的下一步 ("STOP" 或 "follow:A|Rel|B")
    neg_actions: List[str]          # 错误的候选动作列表
    query_id: str = ""              # 同一 query 的所有 step 共享此 id（用于分组）


@dataclass
class SearchPath:
    """
    一个完整的搜索路径（一个 query 的所有 step）
    用于构建序列级训练
    """
    query: str
    steps: List[SearchStep] = field(default_factory=list)



STOP_TOKEN = "STOP"

def parse_action(action_str: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    解析动作字符串
    "follow:A|Rel|B"  → (src_node, relation, dst_node)
    "STOP"            → (None, None, None)
    """
    if action_str == STOP_TOKEN:
        return None, None, None
    # 格式: follow:SrcNode|Relation|DstNode
    match = re.match(r"^follow:(.+)\|(.+)\|(.+)$", action_str)
    if match:
        return match.group(1), match.group(2), match.group(3)
    raise ValueError(f"无法解析动作: {action_str}")


def is_stop(action_str: str) -> bool:
    return action_str == STOP_TOKEN



class Vocabulary:
    """
    统一管理节点名称 → id、关系类型 → id 的映射
    """
    PAD = "<PAD>"
    UNK = "<UNK>"

    def __init__(self):
        self.node2id: Dict[str, int] = {self.PAD: 0, self.UNK: 1}
        self.id2node: Dict[int, str] = {0: self.PAD, 1: self.UNK}
        self.rel2id:  Dict[str, int] = {self.PAD: 0, self.UNK: 1}
        self.id2rel:  Dict[int, str] = {0: self.PAD, 1: self.UNK}

    def add_node(self, name: str) -> int:
        if name not in self.node2id:
            idx = len(self.node2id)
            self.node2id[name] = idx
            self.id2node[idx] = name
        return self.node2id[name]

    def add_rel(self, name: str) -> int:
        if name not in self.rel2id:
            idx = len(self.rel2id)
            self.rel2id[name] = idx
            self.id2rel[idx] = name
        return self.rel2id[name]

    def get_node_id(self, name: str) -> int:
        return self.node2id.get(name, self.node2id[self.UNK])

    def get_rel_id(self, name: str) -> int:
        return self.rel2id.get(name, self.rel2id[self.UNK])

    @property
    def num_nodes(self):
        return len(self.node2id)

    @property
    def num_relations(self):
        return len(self.rel2id)



def load_jsonl(path: str) -> List[SearchStep]:
    """从 JSONL 文件加载所有 SearchStep"""
    steps = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            step = SearchStep(
                query=obj["query"],
                cur_node=obj["cur"],
                pos_action=obj["pos"],
                neg_actions=obj["neg"],
            )
            steps.append(step)
    return steps


def build_vocab(steps: List[SearchStep]) -> Vocabulary:
    """扫描全部样本，构建节点/关系词表"""
    vocab = Vocabulary()
    for step in steps:
        vocab.add_node(step.cur_node)
        for action in [step.pos_action] + step.neg_actions:
            if not is_stop(action):
                src, rel, dst = parse_action(action)
                vocab.add_node(src)
                vocab.add_node(dst)
                vocab.add_rel(rel)
    return vocab


def group_by_query(steps: List[SearchStep]) -> List[SearchPath]:
    """将同一 query 的 step 按出现顺序分组为 SearchPath"""
    groups: Dict[str, SearchPath] = {}
    for step in steps:
        q = step.query
        if q not in groups:
            groups[q] = SearchPath(query=q)
        groups[q].steps.append(step)
    return list(groups.values())



class GraphSearchDataset(Dataset):
    """
    每个样本 = 一个 SearchStep
    返回:
        query_input_ids / query_attention_mask  : BERT tokenized query
        cur_node_id                             : 当前节点 id
        pos_action_encoded                      : 正样本编码 (node_id, rel_id, is_stop)
        neg_actions_encoded                     : 负样本编码列表 (同上)
        pos_text_ids / neg_text_ids             : 动作文本 token ids（用于文本编码器路径）
    """

    def __init__(
        self,
        steps: List[SearchStep],
        vocab: Vocabulary,
        tokenizer: AutoTokenizer,
        max_query_len: int = 64,
        max_action_len: int = 32,
        num_neg: int = 5,           # 每步负样本数量（不足则重复采样）
    ):
        self.steps = steps
        self.vocab = vocab
        self.tokenizer = tokenizer
        self.max_query_len = max_query_len
        self.max_action_len = max_action_len
        self.num_neg = num_neg

    def __len__(self):
        return len(self.steps)

    def _encode_text(self, text: str, max_len: int) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            text,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }

    def _encode_action(self, action_str: str) -> Dict[str, torch.Tensor]:
        """
        返回结构化编码 + 文本编码两套表示
        """
        if is_stop(action_str):
            node_id = 0        # PAD
            rel_id  = 0
            is_stop_flag = 1
            text = "stop search"
        else:
            src, rel, dst = parse_action(action_str)
            node_id = self.vocab.get_node_id(dst)   # 目标节点
            rel_id  = self.vocab.get_rel_id(rel)
            is_stop_flag = 0
            text = f"{src} {rel} {dst}"             # 拼接为自然语言

        text_enc = self._encode_text(text, self.max_action_len)
        return {
            "node_id":   torch.tensor(node_id,       dtype=torch.long),
            "rel_id":    torch.tensor(rel_id,        dtype=torch.long),
            "is_stop":   torch.tensor(is_stop_flag,  dtype=torch.long),
            "input_ids": text_enc["input_ids"],
            "attention_mask": text_enc["attention_mask"],
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        step = self.steps[idx]

        # 1. Query 编码
        query_enc = self._encode_text(step.query, self.max_query_len)

        # 2. 当前节点
        cur_id = self.vocab.get_node_id(step.cur_node)

        # 3. 正样本
        pos = self._encode_action(step.pos_action)

        # 4. 负样本（固定 num_neg 个，不足时循环）
        negs = step.neg_actions
        neg_list = []
        for i in range(self.num_neg):
            neg_list.append(self._encode_action(negs[i % len(negs)]))

        # 堆叠负样本为 batch 维度
        def stack_encoded(lst):
            return {k: torch.stack([d[k] for d in lst], dim=0) for k in lst[0]}

        neg_stacked = stack_encoded(neg_list)

        return {
            # query
            "query_input_ids":      query_enc["input_ids"],       # (L_q,)
            "query_attention_mask": query_enc["attention_mask"],   # (L_q,)
            # current node
            "cur_node_id": torch.tensor(cur_id, dtype=torch.long),
            # positive action
            "pos_node_id":    pos["node_id"],
            "pos_rel_id":     pos["rel_id"],
            "pos_is_stop":    pos["is_stop"],
            "pos_input_ids":  pos["input_ids"],                    # (L_a,)
            "pos_attn_mask":  pos["attention_mask"],
            # negative actions  shape: (num_neg, ...)
            "neg_node_ids":   neg_stacked["node_id"],
            "neg_rel_ids":    neg_stacked["rel_id"],
            "neg_is_stops":   neg_stacked["is_stop"],
            "neg_input_ids":  neg_stacked["input_ids"],            # (num_neg, L_a)
            "neg_attn_masks": neg_stacked["attention_mask"],
        }

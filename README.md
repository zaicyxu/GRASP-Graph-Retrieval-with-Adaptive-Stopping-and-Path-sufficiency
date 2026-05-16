# AdaptiveGraphSearcher

## 项目结构
```
adaptive_graph_search/
├── data_utils.py     # 数据加载、词表构建、Dataset
├── model.py          # 完整模型架构
├── loss.py           # 损失函数（InfoNCE + Margin + Stop BCE）
├── train.py          # 训练脚本
├── inference.py      # 推理接口
└── requirements.txt
```

## 数据格式
每行 JSONL:
```json
{
  "query": "Can Infant Death influence biological processes?",
  "cur":   "Infant Death",
  "pos":   "follow:Infant Death|Associate|Premature Birth",
  "neg":   ["STOP", "follow:Infant Death|Negative_Correlate|Dexamethasone", ...]
}
```
- `cur`  : 当前搜索所在节点
- `pos`  : 本步应选择的正确动作（STOP 或 follow:src|rel|dst）
- `neg`  : 本步错误的候选动作列表

## 模型架构
```
QueryEncoder (BioBERT)
    ├── [CLS] → cls_emb (B, H)         全局语义
    └── tokens → token_emb (B, L, H)   细粒度语义

ActionEncoder (共享 BioBERT)
    └── 动作文本 + 节点/关系 embedding → action_emb (B, K, H)

CrossAttentionScorer
    ├── 全局对齐分: cls_emb · action_emb
    └── Token 级分: action_emb attend → query_tokens
    → action_logits (B, K)

StopGate
    └── [query_emb; state_emb; hop_enc] → stop_logit (B, 1)

SearchStateUpdater (GRU)
    └── 维护跨 hop 的搜索记忆
```

## 训练
```bash
python train.py \
  --data_path  data/rank_part_0.jsonl \
  --output_dir checkpoints \
  --model_name dmis-lab/biobert-base-cased-v1.2 \
  --epochs     10 \
  --batch_size 32 \
  --lr         2e-5 \
  --fp16
```

## 推理
```bash
python inference.py \
  --checkpoint checkpoints/best_model.pt \
  --vocab      checkpoints/vocab.json \
  --data       data/rank_part_0.jsonl \
  --query      "Can Infant Death influence biological processes?"
```

## 损失函数
| 损失         | 公式                              | 作用         |
|------------|-----------------------------------|--------------|
| InfoNCE    | -log(softmax(s_pos/τ))            | 正样本排名最高    |
| Margin     | max(0, margin - s_pos + s_neg)    | 拉开正负分数间距  |
| Stop BCE   | BCE(stop_logit, is_stop_label)    | 正确时机停止搜索  |

## 评估指标
- **Top-1 Accuracy**: 正样本排名第一的比例
- **MRR**: Mean Reciprocal Rank，越高越好
- **Stop F1**: 停止预测的 F1 分数
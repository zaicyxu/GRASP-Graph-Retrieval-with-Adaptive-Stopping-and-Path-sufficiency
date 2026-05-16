# GRASP — Graph Retrieval with Adaptive Stopping and Path-Sufficiency

GRASP is a two-stage biomedical question-answering framework that treats knowledge retrieval as a sequential decision problem over a structured graph rather than a single-pass lookup.
Given a natural language query, Stage 1 walks a biomedical knowledge graph hop by hop, selecting relational edges through a cross-attention scoring mechanism that aligns each candidate action against the token sequence of the query.
A learned stop gate decides when to terminate traversal; the resulting multi-hop evidence path is then evaluated by Stage 2, a sufficiency classifier that determines whether the assembled evidence is adequate for generation.
If the classifier rejects the path, Stage 1 is reinvoked; once the classifier accepts, the query and path are forwarded to an LLM for grounded response generation.

The system addresses a failure mode common to both flat RAG pipelines and fixed-depth graph traversal methods: neither can detect that the evidence assembled so far is incomplete before generation begins.
GRASP makes this judgment explicit and learnable.

---

## Repository Layout

```
grasp/
├── data_utils.py          # JSONL loading, vocabulary construction, Dataset class
├── model.py               # Full Stage 1 model: encoders, scorer, stop gate, state updater
├── loss.py                # Composite training objective: InfoNCE + in-batch NCE + margin + stop BCE
├── train.py               # Stage 1 training loop with mixed precision and gradient accumulation
├── inference.py           # GraphRetriever and GraphSearchPipeline for end-to-end inference
├── sufficiency_model.py   # Stage 2 sufficiency classifier: feature extraction and MLP classifier
├── requirements.txt
└── README.md
```

---

## System Architecture

### Stage 1 — Adaptive Graph Retrieval

At each traversal step, the system sits at a node in the knowledge graph and must decide which outgoing edge to follow.
Two components handle this decision jointly.

**Dual encoder with shared weights.**
The query and each candidate action (a source node, relation, and destination node triple) are encoded by the same pre-trained biomedical language model backbone.
Weight sharing is a geometric necessity: the dot-product compatibility used in global scoring is only meaningful if query and action representations occupy the same metric space.
The query encoder additionally retains the full token-level representation matrix for use in cross-attention.

**Cross-attention scorer.**
Each candidate action embedding attends over the token sequence of the original query through multi-head cross-attention, producing a token-level alignment score that captures which specific phrases in the query are relevant to each candidate relation.
This is combined with a global dot-product score through a learned scalar mixing coefficient.
The resulting logit determines which action is selected at each step.

**GRU state updater with path self-attention.**
The traversal state is maintained by a GRU cell initialised from the query embedding, ensuring the traversal starts in a query-conditioned state.
A self-attention layer over the history of selected action embeddings allows the current state to incorporate long-range path dependencies.

**Stop gate.**
A three-layer MLP takes as input the query embedding, the refined traversal state, and a learned hop-position embedding, and produces a stopping probability.
The hop-position embedding is included because appropriate stopping behaviour depends on traversal depth as well as path content.

**Training objective.**
The model is trained end-to-end on step-level supervision: at each position in a ground-truth traversal, the model is presented with the correct action and a set of negatives sampled from outgoing edges not taken.
The composite loss combines per-sample InfoNCE, in-batch contrastive loss (which expands the effective negative pool from `K−1` to `K−1+(B−1)` without additional data), a pairwise margin term, and a weighted binary cross-entropy loss on the stop gate.
The stop gate loss is excluded from the total for the first `N_warmup` steps to prevent it from dominating before the action scorer has calibrated.

### Stage 2 — Sufficiency Classification

The sufficiency classifier receives the retrieved path and evaluates whether its content is adequate for generation.
It is not asking whether the correct answer entity is present; it is asking whether the relational chain, taken as a whole, provides sufficient grounding.

**Feature extraction.**
Six scalar features are extracted from the per-hop scoring distributions: mean and maximum selected action score, mean and minimum score gap between the top two candidates, mean decision entropy, and path length.
These statistics characterise the retrieval's own confidence and are normalised by their mean absolute value before use.
A path-level embedding is obtained by mean-pooling the node embeddings along the retrieved path.
An interaction feature—the inner product between the query embedding and the path embedding—is the only feature that directly relates query content to path content.

**Classifier.**
A two-layer MLP with GELU activation and dropout takes the concatenation of the query embedding, path embedding, scalar features, and interaction term, and outputs a sufficiency probability.
Training uses weighted binary cross-entropy; the positive class weight is set above 1.0 because declaring an insufficient path sufficient (false positive) is more consequential than triggering a redundant retrieval cycle (false negative).

The classifier is fine-tuned separately from Stage 1 and independently for each dataset, since the distributional properties of paths, score statistics, and entity semantics differ across graphs.

---

## Reproduction

### 1. Clone and install dependencies

```bash
git clone https://github.com/your-org/grasp.git
cd grasp
pip install -r requirements.txt
```

The key dependencies are PyTorch ≥ 2.0, HuggingFace Transformers ≥ 4.38, and a biomedical language model checkpoint.
By default the system uses `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`; any HuggingFace-compatible encoder can be substituted via `--model_name`.

### 2. Prepare the data

Raw training data is expected in JSONL format.
Each line encodes one traversal step:

```json
{
  "query": "Can Infant Death influence biological processes?",
  "cur":   "Infant Death",
  "pos":   "follow:Infant Death|Associate|Premature Birth",
  "neg":   ["STOP", "follow:Infant Death|Negative_Correlate|Dexamethasone", "..."]
}
```

`cur` is the current graph node; `pos` is the correct action at this step (either `STOP` or `follow:src|rel|dst`); `neg` is a list of incorrect candidate actions.

The `data_utils.py` module handles vocabulary construction and dataset preparation automatically when the training script is first run.
No separate preprocessing step is required; point `--data_path` at one or more JSONL files and the vocabulary is built from the data.

If you are working with the MedKGent-KG dataset and want to initialise node embeddings from the pre-computed semantic embeddings, place the embedding file at the path expected by `model.py` and set `--node_embed_init` accordingly.
Random initialisation is the fallback.

### 3. Train Stage 1

```bash
python train.py \
    --data_path  data/rank_part_0.jsonl data/rank_part_1.jsonl \
    --output_dir checkpoints/stage1 \
    --model_name microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext \
    --epochs          10 \
    --batch_size      32 \
    --grad_accum       2 \
    --lr            3e-5 \
    --bert_lr       2e-5 \
    --warmup_ratio  0.03 \
    --lambda_stop    0.1 \
    --stop_warmup_steps 2000 \
    --temperature    0.1 \
    --fp16
```

The training loop logs to TensorBoard under `checkpoints/stage1/tb_logs/`.
Monitor `train/score_gap` (the margin between the top-scored action and the next candidate) and `train/top1_acc` as primary early-training health indicators; if `score_gap` is not growing after the first few hundred steps, check that the learning rate warm-up is completing and that the backbone LR is not too low.

The best checkpoint by validation MRR is saved to `checkpoints/stage1/best_model.pt` alongside `vocab.json`, which is required at inference time.
To resume training from a checkpoint:

```bash
python train.py \
    --resume checkpoints/stage1/ckpt_ep05.pt \
    [... other args ...]
```

### 4. Fine-tune Stage 2

Stage 2 training requires path-level supervision: each training example is a (query, retrieved path, sufficiency label) triple.
Generate these by running Stage 1 inference over your training queries and labelling each resulting path as sufficient or insufficient based on downstream generation quality against the ground-truth answer.

Once the labeled JSONL file is ready:

```bash
python train_sufficiency.py \
    --data_path      data/sufficiency_train.jsonl \
    --stage1_ckpt    checkpoints/stage1/best_model.pt \
    --vocab          checkpoints/stage1/vocab.json \
    --output_dir     checkpoints/stage2 \
    --epochs         5 \
    --lr             1e-4 \
    --pos_weight     2.0
```

The classifier is trained independently for each dataset; do not transfer a classifier trained on one graph to another without retraining.

### 5. End-to-end inference

The `inference.py` module provides `GraphSearchPipeline`, which wraps both stages and the LLM call into a single interface.

```bash
python inference.py \
    --stage1_ckpt    checkpoints/stage1/best_model.pt \
    --stage2_ckpt    checkpoints/stage2/best_model.pt \
    --vocab          checkpoints/stage1/vocab.json \
    --query          "Can ibuprofen be safely taken with lisinopril?" \
    --max_hops       5 \
    --max_iter       3 \
    --suf_threshold  0.5
```

`--max_hops` caps the traversal depth per retrieval pass; `--max_iter` caps the number of retrieval passes before the best path seen is used for generation regardless of the classifier's verdict; `--suf_threshold` is the decision boundary for the sufficiency classifier.

For batch evaluation over a JSONL file of queries:

```bash
python inference.py \
    --stage1_ckpt    checkpoints/stage1/best_model.pt \
    --stage2_ckpt    checkpoints/stage2/best_model.pt \
    --vocab          checkpoints/stage1/vocab.json \
    --data           data/test_queries.jsonl \
    --output         results/predictions.jsonl
```

Each line of the output file contains the query, the accepted path, the sufficiency score, and the generated response.

---

## Training Diagnostics

| Signal | Healthy range (first 1000 steps) | Action if outside range |
|--------|----------------------------------|------------------------|
| `train/score_gap` | growing from ≈0 toward 0.3+ | lower `--temperature`; check negatives are diverse |
| `train/top1_acc` | >0.30 by step 2000 | increase `--bert_lr`; verify data format |
| `train/temperature` | 0.05–0.30 | clamp manually if diverging |
| `val/val_stop_f1` | >0.60 by epoch 2 | increase `--stop_warmup_steps`; reduce `--lambda_stop` |
| `val/val_mrr` | improving each epoch | check LR schedule; reduce `--warmup_ratio` if plateau is late |

---

## Evaluation Metrics

| Metric | Stage | Description |
|--------|-------|-------------|
| Hits@1 / Hits@3 | Retrieval | Fraction of queries with correct answer in top-K ranked nodes |
| MRR | Retrieval | Mean reciprocal rank of the correct answer entity |
| Path Recall | Retrieval | Fraction of ground-truth path triples recovered (RiTeK only) |
| Token F1 | Generation | Token-level precision/recall harmonic mean against reference |
| ROUGE-L | Generation | Longest common subsequence F1 (PMC long-form answers) |
| BERTScore | Generation | Contextual semantic similarity via DeBERTa encoder |
| Hallucination Rate | Generation | Fraction of generated entities absent from the retrieved path |
| Suf. P / R / F1 | Sufficiency | Precision, recall, F1 of the sufficiency classifier |

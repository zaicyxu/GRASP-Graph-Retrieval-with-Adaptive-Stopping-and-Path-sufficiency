"""
train.py ── v2（修复版）

核心改动:
  1. LR 提高: bert_lr 1e-5→2e-5, lr 2e-5→3e-5
  2. warmup_ratio 0.1→0.03（warmup 步数大幅减少）
  3. 传入 pos_action_emb 给 loss，启用 in-batch negatives
  4. 日志增加 score_gap / temperature 监控
  5. 支持 gradient accumulation（大 batch 等效）
  6. 支持 --resume 断点续训
"""

import os, math, json, argparse, logging
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from data_utils import load_jsonl, build_vocab, GraphSearchDataset
from model import AdaptiveGraphSearcher
from loss import GraphSearchLoss

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def get_args():
    p = argparse.ArgumentParser()
    # 数据
    p.add_argument("--data_path", type=str, nargs="+", default=[
        "../data/rank_part_0.jsonl",
        "../data/rank_part_1.jsonl",
        "../data/rank_part_2.jsonl",
    ])
    p.add_argument("--output_dir",     type=str,   default="checkpoints")
    p.add_argument("--val_ratio",      type=float, default=0.05)
    p.add_argument("--num_neg",        type=int,   default=3)
    p.add_argument("--max_query_len",  type=int,   default=64)
    p.add_argument("--max_action_len", type=int,   default=32)
    # 模型
    p.add_argument("--model_name", type=str,
                   default="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext")
    p.add_argument("--hidden_dim",     type=int,   default=256)
    p.add_argument("--node_embed_dim", type=int,   default=128)
    p.add_argument("--num_heads",      type=int,   default=4)
    p.add_argument("--max_hops",       type=int,   default=5)
    p.add_argument("--share_encoder",  action="store_true", default=True)
    p.add_argument("--dropout",        type=float, default=0.1)
    # 损失 ── 修复版默认值
    p.add_argument("--temperature",       type=float, default=0.1)   # ← 从 0.07 → 0.1
    p.add_argument("--learn_temperature", action="store_true", default=True)
    p.add_argument("--margin",            type=float, default=0.2)   # ← 从 0.3 → 0.2
    p.add_argument("--stop_weight",       type=float, default=2.0)   # ← 从 3.0 → 2.0
    p.add_argument("--lambda_rank",       type=float, default=1.0)
    p.add_argument("--lambda_stop",       type=float, default=0.1)   # ← 从 0.5 → 0.1
    p.add_argument("--stop_warmup_steps", type=int,   default=2000)
    # 训练 ── 修复版默认值
    p.add_argument("--epochs",         type=int,   default=10)
    p.add_argument("--batch_size",     type=int,   default=4)
    p.add_argument("--lr",             type=float, default=3e-5)     # ← 2e-5 → 3e-5
    p.add_argument("--bert_lr",        type=float, default=2e-5)     # ← 1e-5 → 2e-5
    p.add_argument("--weight_decay",   type=float, default=0.01)
    p.add_argument("--warmup_ratio",   type=float, default=0.03)     # ← 0.1 → 0.03
    p.add_argument("--max_grad_norm",  type=float, default=1.0)
    p.add_argument("--grad_accum",     type=int,   default=1,
                   help="梯度累积步数，等效 batch_size *= grad_accum")
    p.add_argument("--fp16",           action="store_true", default=False)
    p.add_argument("--seed",           type=int,   default=42)
    p.add_argument("--num_workers",    type=int,   default=4)
    p.add_argument("--save_every",     type=int,   default=1)
    p.add_argument("--log_every",      type=int,   default=50)
    p.add_argument("--resume",         type=str,   default=None,
                   help="断点续训 checkpoint 路径")
    return p.parse_args()


# collate_fn

def collate_fn(batch):
    def stack(key): return torch.stack([b[key] for b in batch], dim=0)

    pos_input_ids  = stack("pos_input_ids").unsqueeze(1)
    pos_attn_mask  = stack("pos_attn_mask").unsqueeze(1)
    pos_node_id    = stack("pos_node_id").unsqueeze(1)
    pos_rel_id     = stack("pos_rel_id").unsqueeze(1)
    pos_is_stop    = stack("pos_is_stop")

    neg_input_ids  = stack("neg_input_ids")
    neg_attn_masks = stack("neg_attn_masks")
    neg_node_ids   = stack("neg_node_ids")
    neg_rel_ids    = stack("neg_rel_ids")
    neg_is_stops   = stack("neg_is_stops")

    cand_input_ids  = torch.cat([pos_input_ids,  neg_input_ids],  dim=1)
    cand_attn_masks = torch.cat([pos_attn_mask,  neg_attn_masks], dim=1)
    cand_node_ids   = torch.cat([pos_node_id,    neg_node_ids],   dim=1)
    cand_rel_ids    = torch.cat([pos_rel_id,     neg_rel_ids],    dim=1)
    cand_is_stops   = torch.cat([pos_is_stop.unsqueeze(1), neg_is_stops], dim=1)

    return {
        "query_input_ids":      stack("query_input_ids"),
        "query_attention_mask": stack("query_attention_mask"),
        "cur_node_id":          stack("cur_node_id"),
        "cand_input_ids":       cand_input_ids,
        "cand_attn_masks":      cand_attn_masks,
        "cand_node_ids":        cand_node_ids,
        "cand_rel_ids":         cand_rel_ids,
        "cand_is_stops":        cand_is_stops,
        "pos_is_stop":          pos_is_stop,
        # 单独保存正样本文本 id，用于 in-batch negatives
        "pos_input_ids_only":   stack("pos_input_ids"),   # (B, L_a)
        "pos_attn_mask_only":   stack("pos_attn_mask"),
        "pos_node_id_only":     stack("pos_node_id"),
        "pos_rel_id_only":      stack("pos_rel_id"),
    }


#评估
@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    tot_loss = tot_top1 = tot_mrr = 0.0
    stop_tp = stop_fp = stop_fn = 0
    n = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(
            query_input_ids=batch["query_input_ids"],
            query_attention_mask=batch["query_attention_mask"],
            cur_node_id=batch["cur_node_id"],
            cand_input_ids=batch["cand_input_ids"],
            cand_attn_masks=batch["cand_attn_masks"],
            cand_node_ids=batch["cand_node_ids"],
            cand_rel_ids=batch["cand_rel_ids"],
            cand_is_stops=batch["cand_is_stops"],
        )
        loss, m = criterion(out, batch["pos_is_stop"])
        tot_loss += loss.item()
        tot_top1 += m["top1_acc"].item()
        tot_mrr  += m["mrr"].item()
        pred_stop = (out["stop_logit"].squeeze(1) > 0).long()
        true_stop = batch["pos_is_stop"]
        stop_tp += ((pred_stop==1)&(true_stop==1)).sum().item()
        stop_fp += ((pred_stop==1)&(true_stop==0)).sum().item()
        stop_fn += ((pred_stop==0)&(true_stop==1)).sum().item()
        n += 1
    prec = stop_tp / max(stop_tp+stop_fp, 1)
    rec  = stop_tp / max(stop_tp+stop_fn, 1)
    f1   = 2*prec*rec / max(prec+rec, 1e-8)
    return {
        "val_loss":     tot_loss/n,
        "val_top1_acc": tot_top1/n,
        "val_mrr":      tot_mrr/n,
        "val_stop_f1":  f1,
    }


# 主训练循环

def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(out_dir / "tb_logs"))

    # 数据
    steps = []
    for path in args.data_path:
        steps.extend(load_jsonl(path))
    vocab = build_vocab(steps)
    logger.info(f"Steps={len(steps)} | nodes={vocab.num_nodes} | rels={vocab.num_relations}")
    with open(out_dir / "vocab.json", "w") as f:
        json.dump({"node2id": vocab.node2id, "rel2id": vocab.rel2id}, f)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    full_ds = GraphSearchDataset(steps, vocab, tokenizer,
                                 max_query_len=args.max_query_len,
                                 max_action_len=args.max_action_len,
                                 num_neg=args.num_neg)
    val_size   = max(1, int(len(full_ds) * args.val_ratio))
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=args.num_workers,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size*2, shuffle=False,
                              collate_fn=collate_fn, num_workers=args.num_workers,
                              pin_memory=True)
    logger.info(f"Train={train_size} | Val={val_size} | Batches/epoch={len(train_loader)}")

    # 模型
    model = AdaptiveGraphSearcher(
        model_name=args.model_name, hidden_dim=args.hidden_dim,
        num_nodes=vocab.num_nodes, num_relations=vocab.num_relations,
        node_embed_dim=args.node_embed_dim, num_heads=args.num_heads,
        max_hops=args.max_hops, share_encoder=args.share_encoder,
        dropout=args.dropout,
    ).to(device)

    # 损失
    criterion = GraphSearchLoss(
        init_temperature=args.temperature,
        learn_temperature=args.learn_temperature,
        margin=args.margin, stop_weight=args.stop_weight,
        lambda_rank=args.lambda_rank, lambda_stop=args.lambda_stop,
        stop_warmup_steps=args.stop_warmup_steps,
    ).to(device)

    # 差异化学习率
    bert_ids = set(id(p) for p in model.query_encoder.bert.parameters())
    other_params = [p for p in model.parameters()
                    if id(p) not in bert_ids and p.requires_grad]
    # 把 loss 中可学习温度也加进 other_params 的 group
    loss_params = list(criterion.parameters())

    optimizer = torch.optim.AdamW([
        {"params": list(model.query_encoder.bert.parameters()),
         "lr": args.bert_lr, "weight_decay": args.weight_decay},
        {"params": other_params + loss_params,
         "lr": args.lr, "weight_decay": args.weight_decay},
    ])

    # 调度器
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_updates  = updates_per_epoch * args.epochs
    warmup_updates = int(total_updates * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_updates,
        num_training_steps=total_updates,
    )
    logger.info(f"Total updates={total_updates} | Warmup={warmup_updates} "
                f"({args.warmup_ratio:.0%}) | Peak LR={args.lr:.1e}")

    scaler = GradScaler(enabled=args.fp16)

    # 断点续训
    start_epoch = 1
    best_mrr    = -1.0
    global_step = 0
    if args.resume:
        ep, _ = load_checkpoint(args.resume, model, optimizer, scheduler)
        start_epoch = ep + 1
        logger.info(f"Resumed from epoch {ep}")

    # 训练
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        acc = {k: 0.0 for k in ["total_loss","rank_loss","stop_loss",
                                  "top1_acc","mrr","score_gap","temperature"]}
        n_acc = 0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}

            with autocast(enabled=args.fp16):
                out = model(
                    query_input_ids=batch["query_input_ids"],
                    query_attention_mask=batch["query_attention_mask"],
                    cur_node_id=batch["cur_node_id"],
                    cand_input_ids=batch["cand_input_ids"],
                    cand_attn_masks=batch["cand_attn_masks"],
                    cand_node_ids=batch["cand_node_ids"],
                    cand_rel_ids=batch["cand_rel_ids"],
                    cand_is_stops=batch["cand_is_stops"],
                )

                # 获取正样本 embedding 用于 in-batch negatives
                # out 里没有直接暴露，在 model 里需要返回
                pos_emb = out.get("pos_action_emb", None)

                loss, metrics = criterion(out, batch["pos_is_stop"], pos_emb)
                loss = loss / args.grad_accum

            scaler.scale(loss).backward()

            if step % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

            for k in acc:
                v = metrics.get(k, torch.tensor(0.0))
                acc[k] += v.item() if hasattr(v, "item") else float(v)
            n_acc += 1

            if step % args.log_every == 0:
                avg = {k: v / n_acc for k, v in acc.items()}
                lr_now = scheduler.get_last_lr()[0]
                logger.info(
                    f"Ep{epoch:02d} | Step{step:06d} | "
                    f"Loss={avg['total_loss']:.4f} | "
                    f"Rank={avg['rank_loss']:.4f} | "
                    f"Top1={avg['top1_acc']:.3f} | "
                    f"MRR={avg['mrr']:.3f} | "
                    f"Gap={avg['score_gap']:.3f} | "      # ← 新增：正负分数差
                    f"τ={avg['temperature']:.3f} | "      # ← 新增：温度监控
                    f"LR={lr_now:.2e}"
                )
                for k, v in avg.items():
                    writer.add_scalar(f"train/{k}", v, global_step)
                writer.add_scalar("train/lr", lr_now, global_step)

        # 验证
        val_m = evaluate(model, val_loader, criterion, device)
        logger.info(
            f"  ── Val Ep{epoch:02d} | "
            f"Loss={val_m['val_loss']:.4f} | "
            f"Top1={val_m['val_top1_acc']:.3f} | "
            f"MRR={val_m['val_mrr']:.3f} | "
            f"StopF1={val_m['val_stop_f1']:.3f}"
        )
        for k, v in val_m.items():
            writer.add_scalar(f"val/{k}", v, epoch)

        if val_m["val_mrr"] > best_mrr:
            best_mrr = val_m["val_mrr"]
            _save(model, optimizer, scheduler, epoch, val_m, out_dir/"best_model.pt")
            logger.info(f"  ✓ New best MRR={best_mrr:.4f}")

        if epoch % args.save_every == 0:
            _save(model, optimizer, scheduler, epoch, val_m,
                  out_dir/f"ckpt_ep{epoch:02d}.pt")

    writer.close()
    logger.info(f"Done. Best MRR={best_mrr:.4f}")


def _save(model, optimizer, scheduler, epoch, metrics, path):
    torch.save({"epoch": epoch, "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "sched_state": scheduler.state_dict(),
                "metrics": metrics}, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    if optimizer:  optimizer.load_state_dict(ckpt["optim_state"])
    if scheduler:  scheduler.load_state_dict(ckpt["sched_state"])
    return ckpt["epoch"], ckpt.get("metrics", {})


if __name__ == "__main__":
    train(get_args())
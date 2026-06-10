import argparse
import json
import logging
import math
import multiprocessing as mp
import os
import random
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from torch.distributed import group
import importlib.util
import torch.nn as nn

import deepspeed
import numpy as np
import torch
import torch.distributed as dist
import torch.optim as optim
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, classification_report
from torch.utils.data import DataLoader, DistributedSampler, Sampler
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor, get_scheduler

from src.baseline.baseline_dataset import QwenDataProcessor

LOGGER: Optional[logging.Logger] = None
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


@dataclass
class EvalResult:
    loss: float
    acc: float
    total_count: int
    correct_count: int
    pred_tokens: List[int]
    label_tokens: List[int]
    gen_text: List[str]
    input_text: List[str]


@dataclass
class TrainState:
    global_step: int = 0
    micro_step: int = 0
    best_val_acc: float = float("-inf")
    best_val_loss: float = float("inf")


def setup_logger(output_dir: str, rank: int) -> logging.Logger:
    os.makedirs(output_dir, exist_ok=True)
    logger = logging.getLogger(f"qwen_sft.rank{rank}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        fmt = logging.Formatter(
            fmt="%(asctime)s [rank %(rank)d] %(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        class _RankFilter(logging.Filter):
            def __init__(self, r: int):
                super().__init__()
                self.r = r

            def filter(self, record: logging.LogRecord) -> bool:
                record.rank = self.r
                return True

        fh = logging.FileHandler(os.path.join(output_dir, f"sft_rank{rank}.log"), encoding="utf-8")
        fh.setFormatter(fmt)
        fh.addFilter(_RankFilter(rank))
        logger.addHandler(fh)
        if (not dist.is_initialized()) or dist.get_rank() == 0:
            sh = logging.StreamHandler()
            sh.setFormatter(fmt)
            sh.addFilter(_RankFilter(rank))
            logger.addHandler(sh)
    return logger


def logi(message: str) -> None:
    global LOGGER
    if LOGGER is not None:
        LOGGER.info(message)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    return str(v).lower() in ("true", "1", "yes", "y", "on")


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen SFT with DeepSpeed + LoRA")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, default="weibo")
    parser.add_argument("--train_data_path", type=str, required=True)
    parser.add_argument("--train_image_path", type=str, required=True)
    parser.add_argument("--val_data_path", type=str, required=True)
    parser.add_argument("--val_image_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./ckpt/qwen_sft")
    parser.add_argument("--ds_config_path", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--data_parallel_size", type=int, default=1)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--clip_grad", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_memory", type=str2bool, default=True)
    parser.add_argument("--persistent_workers", type=str2bool, default=True)
    parser.add_argument("--gradient_checkpointing", type=str2bool, default=True)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--mixup", type=str2bool, default=False)
    parser.add_argument("--disentangle_loss_weight", type=float, default=0.01)
    parser.add_argument("--lora", type=str2bool, default=True)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", type=str,
                        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--lora_path", type=str, default=None)
    parser.add_argument("--test_only", type=str2bool, default=False)
    parser.add_argument("--local_rank", type=int, default=int(os.environ.get("LOCAL_RANK", 0)))
    parser.add_argument("--our_model_path", type=str, default="")
    return parser.parse_args()


def init_distributed(local_rank: int) -> Tuple[int, int]:
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        deepspeed.init_distributed(dist_backend="nccl" if torch.cuda.is_available() else "gloo")
    return (dist.get_rank() if dist.is_initialized() else 0, dist.get_world_size() if dist.is_initialized() else 1)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # # 确保 CUDNN 的行为是确定性的
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

    torch.use_deterministic_algorithms(True)


def load_ds_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_model(model_path: str):
    model_name = model_path.split("/")[-1]
    if model_name.startswith("Qwen"):
        from src.ours.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation="sdpa",
        )
    else:
        raise NotImplementedError
    return model


def build_our_model(model_path: str):
    module_name = "custom_model"

    spec = importlib.util.spec_from_file_location(module_name, model_path)
    if spec is None:
        raise ImportError(f"无法在 {model_path} 找到模型文件")

    model_module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(model_module)

    our_model = model_module.model()
    return our_model

def build_final_model(our_model, ft_model):
    our_model.set_ft(ft_model)
    return our_model


def get_lora_cfg(args: argparse.Namespace):
    raw_target_modules = str(args.lora_target_modules).strip()

    # 兼容两种输入：
    # 1) 逗号分隔的模块名列表，比如 q_proj,k_proj,v_proj
    # 2) 正则表达式字符串，比如 .*\.language_model\..*\.(q_proj|k_proj)$
    if raw_target_modules == "all-linear":
        target_modules: Any = "all-linear"
    elif "," in raw_target_modules and not any(ch in raw_target_modules for ch in ("|", "(", ")", ".*", "\\")):
        target_modules = [m.strip() for m in raw_target_modules.split(",") if m.strip()]
    else:
        target_modules = raw_target_modules

    lora_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
    )
    return lora_cfg

def apply_lora(model, args):
    if not args.lora:
        return model, None
    lora_cfg = get_lora_cfg(args)
    return get_peft_model(model, lora_cfg), lora_cfg


class CustomSampler(Sampler):
    def __init__(self, data_source, rank, num_replicas):
        self.data_source = data_source
        self.rank = rank
        self.num_replicas = num_replicas
        self.range_lst = []

    def __iter__(self):
        total = len(self.data_source)
        per_rank = math.ceil(total / self.num_replicas)
        start = self.rank * per_rank
        end = min(start + per_rank, total)
        range_lst = list(range(start, end))
        self.range_lst = range_lst
        return iter(range_lst)

    def __len__(self):
        total = len(self.data_source)
        per_rank = math.ceil(total / self.num_replicas)
        start = self.rank * per_rank
        end = min(start + per_rank, total)
        return max(0, end - start)


def prepare_datasets_and_loaders(args, ds_config):
    g = torch.Generator()
    g.manual_seed(args.seed)
    mp_ctx = mp.get_context("spawn") if args.num_workers > 0 else None
    processor = QwenDataProcessor(dataset_name=args.dataset_name, image_size=args.image_size,
                                  model_path=args.model_path)
    train_dataset = processor.load_qwen_dataset(
        data_path=args.train_data_path,
        image_path=args.train_image_path,
        dataset_name=args.dataset_name,
    )
    val_dataset = processor.load_qwen_dataset(
        data_path=args.val_data_path,
        image_path=args.val_image_path,
        dataset_name=args.dataset_name,
    )
    dp_world_size = args.data_parallel_size
    dp_rank = dist.get_rank() % dp_world_size
    train_sampler = DistributedSampler(
        train_dataset, shuffle=True, drop_last=True, rank=dp_rank, num_replicas=dp_world_size, seed=args.seed
    )
    train_loader = DataLoader(
        train_dataset, sampler=train_sampler, batch_size=ds_config["train_micro_batch_size_per_gpu"],
        num_workers=args.num_workers, pin_memory=True,
        collate_fn=train_dataset.collate_fn, persistent_workers=False,
        prefetch_factor=None if args.num_workers == 0 else 4,
        multiprocessing_context=mp_ctx, worker_init_fn=seed_worker,
        generator=g,
    )
    if len(val_dataset) % dp_world_size == 0:
        val_sampler = DistributedSampler(
            val_dataset, shuffle=False, drop_last=False, rank=dp_rank, num_replicas=dp_world_size
        )
        val_loader = DataLoader(
            val_dataset, sampler=val_sampler, batch_size=ds_config["train_micro_batch_size_per_gpu"],
            num_workers=args.num_workers, pin_memory=True,
            collate_fn=val_dataset.collate_fn,
            multiprocessing_context=mp_ctx,
            prefetch_factor=None if args.num_workers == 0 else 4, worker_init_fn=seed_worker,
            generator=g,

        )
    else:
        # 改为手动按 rank 切分 val_dataset,防止 DistributedSampler 在不均匀切分时导致某些 rank 数据被填充
        val_sampler = CustomSampler(
            val_dataset, rank=dp_rank, num_replicas=dp_world_size
        )
        val_loader = DataLoader(
            val_dataset, sampler=val_sampler, batch_size=ds_config["train_micro_batch_size_per_gpu"],
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=val_dataset.collate_fn,
            multiprocessing_context=mp_ctx,
            prefetch_factor=None if args.num_workers == 0 else 4, worker_init_fn=seed_worker,
            generator=g,
        )
    return train_dataset, val_dataset, train_loader, val_loader, train_sampler, val_sampler


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def all_gather(
        t: torch.Tensor, dim: int = 0, world_size: Optional[int] = None,
        group: Optional[group] = None, op: str = "cat"
) -> torch.Tensor:
    if world_size is None:
        world_size = dist.get_world_size()
    # all_t = [torch.zeros_like(t) for _ in range(world_size)]
    # dist.all_gather(all_t, t, group=group)
    all_t = [None for _ in range(world_size)]
    dist.all_gather_object(all_t, t, group=group)
    device = t.device
    all_t = [x.to(device) for x in all_t]  # 保证拼接前在同一设备
    if op == "cat":
        all_t = torch.cat(all_t, dim=dim)
    elif op == "stack":
        all_t = torch.stack(all_t, dim=dim)
    return all_t


def all_gather_list(
        data: Any, world_size: Optional[int] = None,
        group: Optional[group] = None
) -> list:
    if world_size is None:
        world_size = dist.get_world_size()
    all_data = [None for _ in range(world_size)]
    dist.all_gather_object(all_data, data, group=group)
    return all_data

def _flatten_text_chunks(text_chunks) -> List[str]:
    flat_text: List[str] = []
    for batch in text_chunks or []:
        if isinstance(batch, (list, tuple)):
            flat_text.extend(str(x) for x in batch)
        else:
            flat_text.append(str(batch))
    return flat_text

def evaluate_model(engine, test_dataloader, device):
    engine.eval()

    processor = getattr(test_dataloader.dataset, "processor", None)
    preds_chunks = []
    labels_chunks = []
    gen_text_chunks = []
    input_text_chunks = []
    true_id = test_dataloader.dataset.true_id

    if not dist.is_initialized() or dist.get_rank() == 0:
        logi(
            f"[Eval] start dataset_size={len(test_dataloader.dataset)} batches={len(test_dataloader)} "
            f"batch_size={getattr(test_dataloader, 'batch_size', 'unknown')} true_id={true_id}"
        )

    pbar = tqdm(
        test_dataloader,
        total=len(test_dataloader),
        desc=f"Evaluating",
        dynamic_ncols=True,
        mininterval=0.5,
        smoothing=0.2,
        leave=True,
        file=sys.stdout,
        disable=(dist.is_initialized() and dist.get_rank() != 0)
    )

    with torch.no_grad():
        for batch_idx, batch in enumerate(pbar):
            inputs, labels, _ = batch
            input_text = processor.batch_decode(inputs['input_ids'], )
            inputs = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v)
                      for k, v in inputs.items()}
            outputs = engine(**inputs, use_cache=False, return_dict=True)
            preds = (outputs["preds"] > 0).int().view(-1)
            gen_text = ['真' if p == 1 else '假' for p in preds]
            preds_tensor = preds.type(torch.LongTensor)
            labels_tensor = torch.as_tensor(labels, device=outputs["preds"].device, dtype=torch.long).view(-1)
            preds_chunks.append(preds_tensor.to("cpu", dtype=torch.int8))
            labels_chunks.append(labels_tensor.to("cpu", dtype=torch.int8))
            gen_text_chunks.append(gen_text)
            input_text_chunks.append(input_text)

    preds = torch.cat(preds_chunks).float().to(device)
    tol_labels = torch.cat(labels_chunks).float().to(device)
    dist.barrier()
    eval_preds = all_gather(preds, dim=0, op='cat')
    labels = all_gather(tol_labels, dim=0, op='cat')
    # gen_text_chunks [[bsz:str], ...]
    gen_text_list = all_gather_list(gen_text_chunks)
    gen_text_all = []
    for sublist in gen_text_list:
        for bs_list in sublist:
            for seq in bs_list:
                gen_text_all.append(seq)
    input_text_list = all_gather_list(input_text_chunks)
    input_text_all = []
    for sublist in input_text_list:
        for bs_list in sublist:
            for seq in bs_list:
                input_text_all.append(seq)
    return eval_preds, labels, gen_text_all, input_text_all


def build_optimizer_and_scheduler(model, args, total_steps: int):
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    return optimizer, scheduler


def train_one_epoch(engine, train_loader, args, epoch: int, state: TrainState, scheduler=None):
    g = torch.Generator()
    g.manual_seed(args.seed + epoch)
    train_loader.sampler.generator = g
    engine.train()
    epoch_loss = 0.0
    avg_loss = 0.0
    logged_steps = 0
    pbar = tqdm(
        train_loader,
        disable=dist.is_initialized() and dist.get_rank() != 0,
        desc=f"Epoch {epoch + 1}/{args.epochs}",
        dynamic_ncols=True,
        mininterval=0.5,
        smoothing=0.2,
    )
    loss_fn = nn.BCEWithLogitsLoss()

    if not dist.is_initialized() or dist.get_rank() == 0:
        logi(
            f"[Train] start epoch={epoch + 1}/{args.epochs} "
            f"dataset_size={len(train_loader.dataset)} batches={len(train_loader)} "
            f"micro_batch_size={getattr(train_loader, 'batch_size', 'unknown')} "
            f"grad_accum={args.gradient_accumulation_steps} lr={args.lr:.6g} "
            f"mixup={args.mixup} disentangle_w={args.disentangle_loss_weight:.6g}"
        )

    for batch_idx, batch in enumerate(pbar, start=1):
        inputs, labels, label_ids = batch
        inputs = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v)
                  for k, v in inputs.items()}
        label_ids = label_ids.cuda()
        outputs = engine(**inputs, labels=label_ids, return_dict=True)
        preds = outputs["preds"] # [B,1]
        labels = torch.as_tensor(labels, device=preds.device, dtype=preds.dtype).view_as(preds)
        if args.mixup:
            mixup_lam = outputs["mixup_lambda"].to(device=preds.device, dtype=preds.dtype)
            labels = mixup_lam * labels + (1 - mixup_lam) * labels[outputs["mixup_perm"]]
        cls_loss = loss_fn(preds, labels)
        dis_loss = preds.new_zeros(())
        if args.disentangle_loss_weight > 0 and "disentangle_loss" in outputs:
            dis_loss = outputs["disentangle_loss"].to(device=preds.device, dtype=preds.dtype).mean()
        loss = cls_loss + args.disentangle_loss_weight * dis_loss
        engine.backward(loss)

        boundary = bool(getattr(engine, "is_gradient_accumulation_boundary", lambda: False)())
        state.micro_step += 1

        engine.step()
        ds_global_step = int(getattr(engine, "global_steps", 0))
        current_lr = scheduler.get_last_lr()[0] if scheduler is not None else args.lr

        loss_value = float(loss.detach().float().item())
        cls_loss_value = float(cls_loss.detach().float().item())
        dis_loss_value = float(dis_loss.detach().float().item())
        epoch_loss += loss_value
        logged_steps += 1
        avg_loss = epoch_loss / max(1, logged_steps)


        if not dist.is_initialized() or dist.get_rank() == 0:
            pbar.set_postfix(
                {
                    "loss": f"{loss_value:.4f}",
                    "cls": f"{cls_loss_value:.4f}",
                    "dis": f"{dis_loss_value:.4f}",
                    "avg_loss": f"{avg_loss:.4f}",
                }
            )

        if boundary and ds_global_step % args.log_interval == 0 and (not dist.is_initialized() or dist.get_rank() == 0):

            logi(
                f"[Train] epoch={epoch + 1}/{args.epochs} batch={batch_idx}/{len(train_loader)} "
                f"global_step={ds_global_step} micro_step={state.micro_step} boundary={boundary} "
                f"loss={loss_value:.6f} cls_loss={cls_loss_value:.6f} "
                f"dis_loss={dis_loss_value:.6f} dis_w={args.disentangle_loss_weight:.6g} "
                f"avg_loss={avg_loss:.6f} lr={current_lr:.6g} "
                f"epoch_progress={batch_idx / max(1, len(train_loader)):.2%}"
            )

    return epoch_loss / max(1, logged_steps)


def gen_report(labels, preds):
    # 转换标签类型为字符串
    str_true = [str(label) for label in labels]
    str_pred = [str(p) for p in preds]

    # 生成并打印分类报告
    target_names = ["Real News","Fake News"]
    report = classification_report(
        str_true, str_pred,
        target_names=target_names,
        digits=5
    )
    logi("[Report] generated classification report")
    return report


def main():
    args = parse_args()
    rank, world_size = init_distributed(args.local_rank)
    global LOGGER
    LOGGER = setup_logger(args.output_dir, rank)
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    if rank == 0:
        with open(os.path.join(args.output_dir, "args.json"), "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=2, ensure_ascii=False)

    ds_config = load_ds_config(args.ds_config_path)
    ds_config["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    ds_config["train_micro_batch_size_per_gpu"] = max(1, args.batch_size // args.data_parallel_size // args.gradient_accumulation_steps)
    ds_config["gradient_clipping"] = args.clip_grad
    ori_model = build_model(args.model_path)
    AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

    if args.lora_path is not None:
        lora_cfg = get_lora_cfg(args)
        ft_model = get_peft_model(ori_model, lora_cfg)
        ft_model.load_adapter(args.lora_path, adapter_name="default")
        ft_model.set_adapter("default")
    else:
        ft_model = ori_model
        lora_cfg = None

    our_model = build_our_model(args.our_model_path)
    if hasattr(our_model, "set_mixup"):
        our_model.set_mixup(args.mixup)
    final_model = build_final_model(our_model, ft_model)
    if args.test_only:
        state_dict = torch.load(os.path.join(args.output_dir, f"model_best"), map_location="cpu")
        if all(not key.startswith("ft_model.") for key in state_dict):
            if any(key.startswith("network.") for key in state_dict):
                state_dict = {
                    key.removeprefix("network."): value
                    for key, value in state_dict.items()
                    if key.startswith("network.")
                }
            our_model.network.load_state_dict(state_dict)
        else:
            our_model.load_state_dict(state_dict)
        our_model.eval()

    if rank == 0 and not args.test_only and lora_cfg is not None:
        logi(
            f"[Init] LoRA enabled r={args.lora_r} alpha={args.lora_alpha} dropout={args.lora_dropout} "
            f"target_modules={lora_cfg.target_modules} mixup={args.mixup}"
        )

    train_dataset, val_dataset, train_loader, val_loader, train_sampler, val_sampler = prepare_datasets_and_loaders(
        args, ds_config)
    total_steps = max(1, len(train_dataset) // max(1, args.batch_size)) * args.epochs
    optimizer, scheduler = build_optimizer_and_scheduler(final_model, args, total_steps)

    engine, optimizer, _, scheduler = deepspeed.initialize(model=final_model, optimizer=optimizer, lr_scheduler=scheduler,
                                                           config_params=ds_config)
    device = torch.cuda.current_device()

    state = TrainState()
    if rank == 0:
        logi(
            f"[Init] DeepSpeed initialized world_size={world_size} train_size={len(train_dataset)} "
            f"val_size={len(val_dataset)} train_batches={len(train_loader)} val_batches={len(val_loader)} "
            f"grad_accum={args.gradient_accumulation_steps} batch_size={args.batch_size} "
            f"micro_batch_size={ds_config['train_micro_batch_size_per_gpu']}"
        )

    best_acc = float("-inf")
    best_epoch = 0
    best_state_dict = None
    if not args.test_only:
        for epoch in range(args.epochs):
            train_loss = train_one_epoch(engine, train_loader, args, epoch, state, scheduler=scheduler)
            eval_preds, labels, gen_text_all, input_text_all = evaluate_model(engine, val_loader, device)

            if rank == 0:
                labels_lst = labels.tolist()
                eval_preds_lst = eval_preds.tolist()
                report = gen_report(labels_lst, eval_preds_lst)
                acc = accuracy_score(labels_lst, eval_preds_lst)
                improved = acc > best_acc
                if improved:
                    best_acc = acc
                    best_epoch = epoch + 1
                    best_state_dict = {
                        name: tensor.detach().cpu().clone()
                        for name, tensor in our_model.network.state_dict().items()
                    }
                best_acc_tensor = torch.tensor(best_acc, device=device, dtype=torch.float32)
                logi(
                    f"[Epoch Summary] epoch={epoch + 1}/{args.epochs} train_avg_loss={train_loss:.6f} "
                    f"val_acc={acc:.6f} best_acc={best_acc:.6f} val_samples={len(labels_lst)}"
                )
                logi(f"[Epoch Summary] classification_report:\n{report}")
                if improved:
                    logi(f"[Checkpoint] staged_best_model epoch={best_epoch} val_acc={best_acc:.6f}")
                report_save_path = os.path.join(args.output_dir, f"report_val_epoch_{epoch + 1}.txt")
                with open(report_save_path, "w") as f:
                    f.write(f"Epoch {epoch + 1} Evaluation Report:\n{report}\n")
                    f.write(f"Best Accuracy so far: {best_acc:.4f}\n")
                    f.write(f"Train Avg Loss: {train_loss:.4f}\n")
                    f.write(f"Val Accuracy: {acc:.4f}\n")
            else:
                best_acc_tensor = torch.empty(1, device=device, dtype=torch.float32)
            dist.barrier()
            dist.broadcast(best_acc_tensor, src=0)
            dist.barrier()
            best_acc = best_acc_tensor.item()
        if rank == 0:
            if best_state_dict is not None:
                save_path = os.path.join(args.output_dir, f"model_best")
                torch.save(best_state_dict, save_path)
                logi(
                    f"[Checkpoint] saved_best_model path={save_path} "
                    f"epoch={best_epoch} val_acc={best_acc:.6f}"
                )
            else:
                logi("[Checkpoint] no best_model staged; skip saving")
        dist.barrier()
    else:
        eval_preds, labels, gen_text_all, input_text_all = evaluate_model(engine, val_loader, device)
        if rank == 0:
            labels_lst = labels.tolist()
            eval_preds_lst = eval_preds.tolist()
            report = gen_report(labels_lst, eval_preds_lst)
            acc = accuracy_score(labels_lst, eval_preds_lst)
            best_acc = max(best_acc, acc)
            logi(
                f"[Test Summary] val_acc={acc:.6f} best_acc={best_acc:.6f} samples={len(labels_lst)}"
            )
            logi(f"[Test Summary] classification_report:\n{report}")
            report_save_path = os.path.join(args.output_dir, f"report_test.txt")
            with open(report_save_path, "w") as f:
                f.write(f"Evaluation Report:\n{report}\n")
                f.write(f"Accuracy: {acc:.4f}\n")
                f.write(f"Best Accuracy so far: {best_acc:.4f}\n")
            gen_save_path = os.path.join(args.output_dir, f"gen_text_test.txt")
            with open(gen_save_path, "w") as f:
                for text in gen_text_all:
                    f.write(text + "\n")
            input_save_path = os.path.join(args.output_dir, f"input_text_test.txt")
            with open(input_save_path, "w") as f:
                for text in input_text_all:
                    f.write(text + "\n")
            all_text_save_path = os.path.join(args.output_dir, f"all_text_test.txt")
            if gen_text_all is not None and input_text_all is not None and len(gen_text_all) == len(labels_lst):
                with open(all_text_save_path, "w", encoding="utf-8") as f:
                    for idx in range(len(gen_text_all)):
                        f.write("[sample " + str(idx + 1) + "]\n")
                        f.write("-" * 10 + "\n")
                        f.write("input text: " + str(input_text_all[idx]) + "\n")
                        f.write("-" * 10 + "\n")
                        f.write("generated text: " + str(gen_text_all[idx]) + "\n")
                        f.write("-" * 10 + "\n")
                        f.write("label: " + str(labels_lst[idx]) + "\n")
                        f.write("-" * 10 + "\n")
                        f.write("pred: " + str(eval_preds_lst[idx]) + "\n")
                        f.write("-" * 10 + "\n")
                        f.write("*" * 50 + "\n")

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


if __name__ == "__main__":
    main()

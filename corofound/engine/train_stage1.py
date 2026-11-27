"""Stage-1 pretraining on chest CT + reports (cardiac-aware weighted InfoNCE)."""

from __future__ import annotations

import os
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer

from ..data import ReportVolumeDataset, stack_samples
from ..data.transforms import CT_WINDOWS
from ..models import CoroFoundCLIP, CoroFoundCLIPConfig
from ..utils import (
    barrier,
    init_distributed,
    is_main_process,
    load_weights,
    setup_seed,
)
from ..utils.distributed import unwrap
from .common import RunningMeter, autocast_context, build_loader, build_optimizer, build_scheduler, move_to_device


def _build_model(cfg) -> CoroFoundCLIP:
    model_cfg = CoroFoundCLIPConfig(
        text_model=cfg.text_model,
        projection_dim=cfg.projection_dim,
        image_weights=cfg.image_weights,
        image_stochastic_depth=cfg.get("image_stochastic_depth", 0.1),
        logit_scale_init=cfg.logit_scale_init,
        use_gather=bool(cfg.get("gather", True)),
        freeze_image=bool(cfg.get("freeze_image", False)),
        freeze_text=bool(cfg.get("freeze_text", False)),
    )
    return CoroFoundCLIP(model_cfg)


def run(cfg) -> None:
    setup_seed(cfg.seed)
    distributed, rank, world_size, local_rank = init_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    out_dir = cfg.out_dir
    if is_main_process():
        os.makedirs(out_dir, exist_ok=True)
    barrier()

    tokenizer = AutoTokenizer.from_pretrained(cfg.text_model)
    model = _build_model(cfg)
    if cfg.get("init_checkpoint"):
        load_weights(unwrap(model), cfg.init_checkpoint, strict=False)
    model.to(device)

    if distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    windows = cfg.get("windows", [list(w) for w in CT_WINDOWS])
    train_set = ReportVolumeDataset(
        json_path=cfg.data_path,
        split=cfg.get("train_split", "train"),
        tokenizer=tokenizer,
        data_root=cfg.get("data_root", ""),
        windows=windows,
        augment=True,
        in_channels=cfg.in_channels,
        max_length=cfg.max_length,
        restructure_report=bool(cfg.get("restructure_report", True)),
        limit=cfg.get("train_limit"),
        seed=cfg.seed,
    )
    train_loader = build_loader(train_set, cfg.batch_size, True, cfg.num_workers, collate_fn=stack_samples)

    steps_per_epoch = max(len(train_loader), 1)
    epochs = int(cfg.epochs)
    max_steps = cfg.get("max_steps") or epochs * steps_per_epoch

    optimizer = build_optimizer(model, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = build_scheduler(optimizer, max_steps, cfg.get("warmup_ratio", 0.03))

    log_path = os.path.join(out_dir, "train.log")
    log_fh = open(log_path, "a", encoding="utf-8") if is_main_process() else None
    if log_fh:
        log_fh.write(f"\n===== Stage-1 start | world_size={world_size} | max_steps={max_steps} =====\n")

    save_steps = int(cfg.get("save_steps", 1000))
    log_steps = int(cfg.get("log_steps", 50))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    precision = cfg.get("precision", "bf16")

    global_step = 0
    model.train()
    started = time.time()
    meter = RunningMeter()

    for epoch in range(epochs):
        for batch in train_loader:
            batch = move_to_device(batch, device)
            with autocast_context(device, precision):
                out = model(
                    images=batch["image"],
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=torch.arange(batch["image"].size(0) * world_size, device=device)
                    if bool(cfg.get("gather", True)) else None,
                    sample_weights=batch["weight"],
                )
                loss = out["loss"]

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], grad_clip)
            optimizer.step()
            scheduler.step()

            global_step += 1
            meter.update(loss.item())
            if log_steps and global_step % log_steps == 0 and is_main_process():
                elapsed = time.time() - started
                msg = (
                    f"epoch {epoch} step {global_step}/{max_steps} "
                    f"loss {meter.avg:.4f} lr {scheduler.get_last_lr()[0]:.2e} "
                    f"logit_scale {unwrap(model).logit_scale.exp().item():.2f} "
                    f"{elapsed:.0f}s"
                )
                print(msg, flush=True)
                if log_fh:
                    log_fh.write(msg + "\n")
                meter.reset()

            if save_steps and global_step % save_steps == 0:
                _save(model, out_dir, global_step, cfg)
            if global_step >= max_steps:
                break
        if global_step >= max_steps:
            break

    _save(model, out_dir, global_step, cfg)
    if log_fh:
        log_fh.write(f"===== Stage-1 finished at step {global_step} =====\n")
        log_fh.close()
    barrier()
    if dist.is_initialized():
        dist.destroy_process_group()


def _save(model, out_dir: str, step: int, cfg) -> None:
    if not is_main_process():
        return
    state = unwrap(model).state_dict()
    ckpt_dir = os.path.join(out_dir, f"checkpoint-{step}")
    os.makedirs(ckpt_dir, exist_ok=True)
    save_state_dict = {k: v.contiguous() for k, v in state.items()}
    from safetensors.torch import save_file

    save_file(save_state_dict, os.path.join(ckpt_dir, "model.safetensors"))
    save_file(save_state_dict, os.path.join(out_dir, "model.safetensors"))
    print(f"[save] {ckpt_dir}/model.safetensors", flush=True)

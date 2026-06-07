"""PCVRHyFormer pointwise trainer (binary-classification, AUC-monitored).

Despite the historical "Ranking" suffix in the class name, the training loop
uses pointwise BCE / weighted BCE / Focal loss and evaluates Binary AUC + binary logloss.
"""

import os
import shutil
import logging
import time
import math
from typing import Any, Dict, List, Optional, Tuple
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from utils import sigmoid_focal_loss, EarlyStopping, ModelEMA
from model import ModelInput
from sample_weights import TZ_OFFSET_SEC


class PCVRHyFormerRankingTrainer:
    """PCVRHyFormer trainer for pointwise binary classification.

    Uses PCVR data layout:
    - user_int_feats, user_dense_feats
    - item_int_feats, item_dense_feats
    - seq_a, seq_b, seq_c, seq_d (each with *_len companion)
    - label (binary)

    Loss: BCEWithLogitsLoss, BCEWithLogits with ``pos_weight``, Focal Loss,
    or BCE + pairwise ranking loss.
    Metrics: BinaryAUROC + binary logloss.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        lr: float,
        num_epochs: int,
        device: str,
        save_dir: str,
        early_stopping: EarlyStopping,
        loss_type: str = 'bce',
        bce_pos_weight: float = 1.0,
        focal_alpha: float = 0.1,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.0,
        pairwise_lambda: float = 0.05,
        sparse_lr: float = 0.05,
        dense_weight_decay: float = 0.01,
        sparse_weight_decay: float = 0.0,
        reinit_sparse_after_epoch: int = 1,
        reinit_sparse_epochs: Optional[List[int]] = None,
        reinit_cardinality_threshold: int = 0,
        ckpt_params: Optional[Dict[str, Any]] = None,
        writer: Optional[Any] = None,
        schema_path: Optional[str] = None,
        ns_groups_path: Optional[str] = None,
        frequent_id_maps_path: Optional[str] = None,
        hashed_low_freq_id_maps_path: Optional[str] = None,
        eval_every_n_steps: int = 0,
        train_config: Optional[Dict[str, Any]] = None,
        use_amp_bf16: bool = False,
        torch_compile: bool = False,
        torch_compile_mode: Optional[str] = 'reduce-overhead',
        profile_train_timing: bool = False,
        clear_cuda_cache_after_eval: bool = False,
        train_scalar_log_interval: int = 100,
        log_dataset_timestamp_stats: bool = False,
        dense_lr_scheduler: str = 'none',
        dense_lr_warmup_epochs: float = 0.5,
        dense_lr_schedule_epochs: float = 8.0,
        dense_lr_peak_mult: float = 2.0,
        dense_lr_min_mult: float = 0.05,
        ema_decay: float = 0.0,
    ) -> None:
        self.raw_model: nn.Module = model
        self.model: nn.Module = model
        self.train_loader: DataLoader = train_loader
        self.valid_loader: DataLoader = valid_loader
        self.writer = writer
        # schema_path is copied alongside every checkpoint so that infer.py can
        # rebuild the exact same feature schema the model was trained with.
        self.schema_path: Optional[str] = schema_path
        # ns_groups_path is optional; copied next to schema.json when provided
        # and points at an existing file. Keeping the JSON inside the ckpt dir
        # makes the checkpoint self-contained for evaluation environments that
        # do not ship ns_groups.json separately.
        self.ns_groups_path: Optional[str] = ns_groups_path
        self.frequent_id_maps_path: Optional[str] = frequent_id_maps_path
        self.hashed_low_freq_id_maps_path: Optional[str] = hashed_low_freq_id_maps_path

        # Dual optimizer: Adagrad for sparse Embeddings, AdamW for dense params.
        self.sparse_optimizer: Optional[torch.optim.Optimizer]
        if hasattr(model, 'get_sparse_params'):
            sparse_params = model.get_sparse_params()
            dense_params = model.get_dense_params()
            sparse_param_count = sum(p.numel() for p in sparse_params)
            dense_param_count = sum(p.numel() for p in dense_params)
            logging.info(f"Sparse params: {len(sparse_params)} tensors, {sparse_param_count:,} parameters (Adagrad lr={sparse_lr})")
            logging.info(f"Dense params: {len(dense_params)} tensors, {dense_param_count:,} parameters (AdamW lr={lr})")
            self.sparse_optimizer = torch.optim.Adagrad(
                sparse_params, lr=sparse_lr, weight_decay=sparse_weight_decay
            )
            self.dense_optimizer: torch.optim.Optimizer = torch.optim.AdamW(
                dense_params, lr=lr, betas=(0.9, 0.98),
                weight_decay=dense_weight_decay,
            )
        else:
            self.sparse_optimizer = None
            self.dense_optimizer = torch.optim.AdamW(
                model.parameters(), lr=lr, betas=(0.9, 0.98),
                weight_decay=dense_weight_decay,
            )

        self.num_epochs: int = num_epochs
        self.device: str = device
        self.save_dir: str = save_dir
        self.early_stopping: EarlyStopping = early_stopping
        self.loss_type: str = loss_type
        self.bce_pos_weight: float = bce_pos_weight
        self.focal_alpha: float = focal_alpha
        self.focal_gamma: float = focal_gamma
        self.label_smoothing: float = label_smoothing
        self.pairwise_lambda: float = pairwise_lambda
        self.reinit_sparse_after_epoch: int = reinit_sparse_after_epoch
        self.reinit_sparse_epochs: Optional[List[int]] = reinit_sparse_epochs
        self.reinit_cardinality_threshold: int = reinit_cardinality_threshold
        self.sparse_lr: float = sparse_lr
        self.dense_weight_decay: float = dense_weight_decay
        self.sparse_weight_decay: float = sparse_weight_decay
        self.ckpt_params: Dict[str, Any] = ckpt_params or {}
        self.eval_every_n_steps: int = eval_every_n_steps
        self.train_config: Optional[Dict[str, Any]] = train_config
        self.use_amp_bf16: bool = bool(use_amp_bf16)
        self._amp_autocast_enabled: bool = False
        self._amp_device_type: str = 'cuda'
        self._amp_dtype: torch.dtype = torch.bfloat16
        self.torch_compile: bool = bool(torch_compile)
        self.torch_compile_mode: Optional[str] = torch_compile_mode
        self.profile_train_timing: bool = bool(profile_train_timing)
        self.clear_cuda_cache_after_eval: bool = bool(clear_cuda_cache_after_eval)
        self.train_scalar_log_interval: int = max(0, int(train_scalar_log_interval))
        self.log_dataset_timestamp_stats: bool = bool(log_dataset_timestamp_stats)
        self.dense_lr_scheduler = self._build_dense_lr_scheduler(
            scheduler_name=dense_lr_scheduler,
            warmup_epochs=dense_lr_warmup_epochs,
            schedule_epochs=dense_lr_schedule_epochs,
            peak_mult=dense_lr_peak_mult,
            min_mult=dense_lr_min_mult,
        )

        if self.use_amp_bf16:
            if not torch.cuda.is_available() or not str(self.device).startswith('cuda'):
                logging.warning("use_amp_bf16=True but device is non-CUDA; falling back to FP32")
                self.use_amp_bf16 = False
            elif not torch.cuda.is_bf16_supported():
                logging.warning("use_amp_bf16=True but CUDA bf16 unsupported on this GPU; falling back to FP32")
                self.use_amp_bf16 = False
            else:
                self._amp_autocast_enabled = True
                logging.info("AMP enabled: CUDA autocast bf16")
        else:
            logging.info("AMP disabled: using FP32")

        if self.torch_compile:
            if not hasattr(torch, 'compile'):
                raise RuntimeError("torch.compile requested, but this PyTorch build does not provide torch.compile")
            logging.info(
                f"Compiling model with torch.compile(backend=inductor, mode={self.torch_compile_mode})"
            )
            compile_kwargs: Dict[str, Any] = {'backend': 'inductor'}
            if self.torch_compile_mode is not None:
                compile_kwargs['mode'] = self.torch_compile_mode
            self.model = torch.compile(self.raw_model, **compile_kwargs)

        # ---- EMA ----
        self.ema: Optional[ModelEMA] = None
        self.ema_decay = ema_decay
        if ema_decay > 0:
            self.ema = ModelEMA(self.raw_model, decay=ema_decay)
            logging.info(f"EMA enabled: decay={ema_decay}")

        logging.info(f"PCVRHyFormerRankingTrainer loss_type={loss_type}, "
                     f"bce_pos_weight={bce_pos_weight}, "
                     f"focal_alpha={focal_alpha}, focal_gamma={focal_gamma}, "
                     f"reinit_sparse_after_epoch={reinit_sparse_after_epoch}, "
                     f"reinit_sparse_epochs={reinit_sparse_epochs}")

    @staticmethod
    def _fmt_pct(part: float, total: float) -> float:
        if total <= 0:
            return 0.0
        return 100.0 * part / total

    def _build_dense_lr_scheduler(
        self,
        scheduler_name: str,
        warmup_epochs: float,
        schedule_epochs: float,
        peak_mult: float,
        min_mult: float,
    ) -> Optional[torch.optim.lr_scheduler.LambdaLR]:
        """Build the optional warmup+cosine scheduler for dense AdamW only."""
        if scheduler_name == 'none':
            logging.info("Dense LR scheduler disabled")
            return None
        if scheduler_name != 'cosine_warmup':
            raise ValueError(f"Unsupported dense_lr_scheduler: {scheduler_name}")

        steps_per_epoch = max(1, len(self.train_loader))
        warmup_steps = int(round(steps_per_epoch * warmup_epochs))
        total_steps = int(round(steps_per_epoch * schedule_epochs))
        total_steps = max(total_steps, warmup_steps + 1, 1)
        decay_steps = max(1, total_steps - warmup_steps)

        def lr_lambda(current_step: int) -> float:
            if warmup_steps > 0 and current_step < warmup_steps:
                return peak_mult * float(current_step) / float(warmup_steps)
            if current_step >= total_steps:
                return min_mult
            progress = float(current_step - warmup_steps) / float(decay_steps)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_mult + (peak_mult - min_mult) * cosine

        logging.info(
            "Dense LR scheduler enabled: cosine_warmup, "
            f"steps_per_epoch={steps_per_epoch}, warmup_steps={warmup_steps}, "
            f"total_steps={total_steps}, peak_mult={peak_mult}, min_mult={min_mult}"
        )
        return torch.optim.lr_scheduler.LambdaLR(
            self.dense_optimizer,
            lr_lambda=lr_lambda,
        )

    @staticmethod
    def _batch_timestamp_range(batch: Dict[str, Any]) -> Optional[Tuple[int, int]]:
        timestamps = batch.get('timestamp')
        if not isinstance(timestamps, torch.Tensor) or timestamps.numel() == 0:
            return None
        valid_timestamps = timestamps[timestamps > 0]
        if valid_timestamps.numel() == 0:
            return None
        return int(valid_timestamps.min().item()), int(valid_timestamps.max().item())

    @staticmethod
    def _merge_timestamp_range(
        old_range: Optional[Tuple[int, int]],
        new_range: Optional[Tuple[int, int]],
    ) -> Optional[Tuple[int, int]]:
        if new_range is None:
            return old_range
        if old_range is None:
            return new_range
        return min(old_range[0], new_range[0]), max(old_range[1], new_range[1])

    @staticmethod
    def _format_timestamp(timestamp: int) -> str:
        local_ts = int(timestamp) + TZ_OFFSET_SEC
        day = local_ts // 86400
        hour = (local_ts % 86400) // 3600
        return f"{day} day- {hour}h"

    @classmethod
    def _format_timestamp_range(
        cls,
        timestamp_range: Optional[Tuple[int, int]],
    ) -> List[str]:
        if timestamp_range is None:
            return []
        return [
            cls._format_timestamp(timestamp_range[0]),
            cls._format_timestamp(timestamp_range[1]),
        ]

    @staticmethod
    def _merge_day_counts_from_batch(
        day_counts: Dict[int, int],
        batch: Dict[str, Any],
    ) -> None:
        timestamps = batch.get('timestamp')
        if not isinstance(timestamps, torch.Tensor) or timestamps.numel() == 0:
            return
        valid_timestamps = timestamps[timestamps > 0]
        if valid_timestamps.numel() == 0:
            return

        days = torch.div(
            valid_timestamps + TZ_OFFSET_SEC, 86400, rounding_mode='floor')
        unique_days, counts = torch.unique(days, sorted=True, return_counts=True)
        for day, count in zip(unique_days.tolist(), counts.tolist()):
            day_counts[int(day)] = day_counts.get(int(day), 0) + int(count)

    @staticmethod
    def _format_day_counts(day_counts: Dict[int, int]) -> List[str]:
        return [
            f"{day} day: {count}"
            for day, count in sorted(day_counts.items())
        ]

    def _sync_device(self) -> None:
        """Synchronize async accelerator kernels before reading wall time."""
        if str(self.device).startswith('cuda') and torch.cuda.is_available():
            torch.cuda.synchronize()
        elif str(self.device).startswith('mps') and hasattr(torch, 'mps'):
            torch.mps.synchronize()

    def _amp_context(self):
        if not self.use_amp_bf16:
            return nullcontext()
        return torch.autocast(
            device_type=self._amp_device_type,
            dtype=self._amp_dtype,
            enabled=self._amp_autocast_enabled,
        )

    def _build_step_dir_name(self, global_step: int) -> str:
        """Build a checkpoint sub-directory name such as
        ``global_step2500.layer=2.head=4.hidden=64``.
        """
        parts = [f"global_step{global_step}"]
        for key in ("layer", "head", "hidden"):
            if key in self.ckpt_params:
                parts.append(f"{key}={self.ckpt_params[key]}")
        return ".".join(parts)

    def _write_sidecar_files(self, ckpt_dir: str) -> None:
        """Write sidecar files next to a ``model.pt``.

        Currently persists up to three files, all overwritten on every call:

        - ``schema.json`` (copied from ``self.schema_path``): feature layout
          metadata needed to rebuild the Parquet dataset.
        - ``ns_groups.json`` (copied from ``self.ns_groups_path`` when set
          and the file exists): NS-token grouping used to construct the
          tokenizer. Making a per-ckpt copy lets evaluation environments
          consume the checkpoint without having to ship the original
          project-level ``ns_groups.json``.
        - ``frequent_id_maps.json`` (copied from
          ``self.frequent_id_maps_path`` when set): training-split raw-id
          frequency maps for hybrid frequent-hash embeddings.
        - ``train_config.json`` (serialized from ``self.train_config``):
          full set of training-time hyperparameters. When ``ns_groups.json``
          is copied into ``ckpt_dir``, the ``ns_groups_json`` field is
          rewritten to the bare filename so that ``infer.py`` resolves it
          against ``ckpt_dir`` rather than the original absolute path on
          the training machine.
        """
        os.makedirs(ckpt_dir, exist_ok=True)
        if self.schema_path and os.path.exists(self.schema_path):
            shutil.copy2(self.schema_path, ckpt_dir)

        ns_groups_copied = False
        if self.ns_groups_path and os.path.exists(self.ns_groups_path):
            shutil.copy2(self.ns_groups_path, ckpt_dir)
            ns_groups_copied = True

        frequent_maps_copied = False
        if self.frequent_id_maps_path and os.path.exists(self.frequent_id_maps_path):
            shutil.copy2(self.frequent_id_maps_path, ckpt_dir)
            frequent_maps_copied = True

        hashed_low_freq_maps_copied = False
        if self.hashed_low_freq_id_maps_path and os.path.exists(self.hashed_low_freq_id_maps_path):
            shutil.copy2(self.hashed_low_freq_id_maps_path, ckpt_dir)
            hashed_low_freq_maps_copied = True

        if self.train_config:
            import json
            cfg_to_dump = self.train_config
            if ns_groups_copied or frequent_maps_copied or hashed_low_freq_maps_copied:
                # Override the stored path to a filename relative to ckpt_dir;
                # infer.py already falls back to `<ckpt_dir>/<basename>` when
                # the recorded path is not absolute, which keeps the ckpt
                # portable across hosts.
                cfg_to_dump = dict(self.train_config)
            if ns_groups_copied:
                cfg_to_dump['ns_groups_json'] = os.path.basename(
                    self.ns_groups_path)
            if frequent_maps_copied:
                cfg_to_dump['frequent_id_maps_json'] = os.path.basename(
                    self.frequent_id_maps_path)
            if hashed_low_freq_maps_copied:
                cfg_to_dump['hashed_low_freq_id_maps_json'] = os.path.basename(
                    self.hashed_low_freq_id_maps_path)
            with open(os.path.join(ckpt_dir, 'train_config.json'), 'w') as f:
                json.dump(cfg_to_dump, f, indent=2)

    def _save_step_checkpoint(
        self,
        global_step: int,
    ) -> str:
        """Save ``model.pt`` plus sidecar files under a ``global_step`` sub-dir.

        Args:
            global_step: current global step used to name the directory.

        Returns:
            The absolute path of the checkpoint directory.
        """
        dir_name = self._build_step_dir_name(global_step)
        ckpt_dir = os.path.join(self.save_dir, dir_name)
        os.makedirs(ckpt_dir, exist_ok=True)
        # Save EMA weights if available (better generalization)
        if self.ema is not None:
            self.ema.apply_shadow(self.raw_model)
        torch.save(self.raw_model.state_dict(), os.path.join(ckpt_dir, "model.pt"))
        if self.ema is not None:
            self.ema.restore(self.raw_model)
        self._write_sidecar_files(ckpt_dir)
        logging.info(f"Saved checkpoint to {ckpt_dir}/model.pt")
        return ckpt_dir

    def _batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move all tensors in ``batch`` to ``self.device`` (``non_blocking=True``,
        to cooperate with ``pin_memory``). Non-tensor values pass through.
        """
        device_batch: Dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                device_batch[k] = v.to(self.device, non_blocking=True)
            else:
                device_batch[k] = v
        return device_batch

    def _handle_validation_result(
        self,
        total_step: int,
        val_auc: float,
        val_logloss: float,
    ) -> None:
        """Persist every validation checkpoint without duplicating best files.

        Flow:

        1. Decide whether ``val_auc`` is *likely* to beat the current best
           using the same threshold as ``EarlyStopping._is_not_improved``,
           so our path setup and EarlyStopping's internal save decision stay
           in sync.
        2. If unlikely, save the plain ``global_stepN...`` checkpoint and
           feed the score into ``EarlyStopping`` for patience accounting.
        3. If likely, point ``EarlyStopping`` at that same plain checkpoint's
           ``model.pt`` path. EarlyStopping writes the model file once, then
           we add sidecar files next to it. No separate ``*.best_model``
           directory is created.
        """
        old_best = self.early_stopping.best_score
        is_likely_new_best = (
            old_best is None
            or val_auc > old_best + self.early_stopping.delta
        )
        extra_metrics = {
            "best_val_AUC": val_auc,
            "best_val_logloss": val_logloss,
        }

        if not is_likely_new_best:
            self._save_step_checkpoint(total_step)
            self.early_stopping(val_auc, self.raw_model, extra_metrics)
            return

        ckpt_dir = os.path.join(
            self.save_dir,
            self._build_step_dir_name(total_step),
        )
        self.early_stopping.checkpoint_path = os.path.join(ckpt_dir, "model.pt")
        # Save EMA weights if available (better generalization)
        if self.ema is not None:
            self.ema.apply_shadow(self.raw_model)
        self.early_stopping(val_auc, self.raw_model, extra_metrics)
        if self.ema is not None:
            self.ema.restore(self.raw_model)

        if self.early_stopping.best_score != old_best and os.path.exists(
            self.early_stopping.checkpoint_path
        ):
            self._write_sidecar_files(ckpt_dir)
            logging.info(f"Saved checkpoint to {ckpt_dir}/model.pt")
        else:
            self._save_step_checkpoint(total_step)

    def train(self) -> None:
        """Main training loop: iterates over epochs, performs step-level and
        epoch-level validation, triggers EarlyStopping and the periodic sparse
        re-initialization strategy.
        """
        print("Start training (PCVRHyFormer)")
        self.model.train()
        total_step = 0
        profile_window_steps = 500

        for epoch in range(1, self.num_epochs + 1):
            loss_sum = 0.0
            loss_sum_tensor: Optional[torch.Tensor] = None
            epoch_timestamp_range: Optional[Tuple[int, int]] = None
            epoch_day_counts: Dict[int, int] = {}
            window_step_count = 0
            window_loss_sum = 0.0
            window_loss_sum_tensor: Optional[torch.Tensor] = None
            window_train_total_s = 0.0
            window_to_device_s = 0.0
            window_forward_loss_s = 0.0
            window_backward_s = 0.0
            window_optim_s = 0.0
            window_start_step = total_step + 1
            window_wall_start = time.perf_counter()

            for step, batch in enumerate(self.train_loader):
                if self.log_dataset_timestamp_stats and epoch == 1:
                    epoch_timestamp_range = self._merge_timestamp_range(
                        epoch_timestamp_range,
                        self._batch_timestamp_range(batch),
                    )
                    self._merge_day_counts_from_batch(epoch_day_counts, batch)
                if self.profile_train_timing:
                    step_stats = self._train_step_profiled(batch)
                    loss = step_stats['loss']
                    window_train_total_s += step_stats['batch_total_s']
                    window_to_device_s += step_stats['to_device_s']
                    window_forward_loss_s += step_stats['forward_loss_s']
                    window_backward_s += step_stats['backward_s']
                    window_optim_s += step_stats['optim_s']
                else:
                    loss_tensor = self._train_step(batch)
                    loss_sum_tensor = (
                        loss_tensor if loss_sum_tensor is None
                        else loss_sum_tensor + loss_tensor
                    )
                    window_loss_sum_tensor = (
                        loss_tensor if window_loss_sum_tensor is None
                        else window_loss_sum_tensor + loss_tensor
                    )
                total_step += 1
                window_step_count += 1
                if self.profile_train_timing:
                    loss_sum += loss
                    window_loss_sum += loss

                should_log_train_scalar = (
                    self.writer
                    and self.train_scalar_log_interval > 0
                    and total_step % self.train_scalar_log_interval == 0
                )
                if should_log_train_scalar:
                    if self.profile_train_timing:
                        self.writer.add_scalar('Loss/train', loss, total_step)
                    else:
                        self.writer.add_scalar(
                            'Loss/train',
                            float(loss_tensor.detach().float().cpu().item()),
                            total_step,
                        )

                if window_step_count >= profile_window_steps:
                    if self.profile_train_timing:
                        avg_window_loss = window_loss_sum / window_step_count
                        logging.info(
                            f"Train timing steps {window_start_step}-{total_step}: "
                            f"steps={window_step_count}, "
                            f"avg_loss={avg_window_loss:.6f}, "
                            f"total={window_train_total_s:.2f}s, "
                            f"to_device={window_to_device_s:.2f}s ({self._fmt_pct(window_to_device_s, window_train_total_s):.1f}%), "
                            f"forward+loss={window_forward_loss_s:.2f}s ({self._fmt_pct(window_forward_loss_s, window_train_total_s):.1f}%), "
                            f"backward={window_backward_s:.2f}s ({self._fmt_pct(window_backward_s, window_train_total_s):.1f}%), "
                            f"optim={window_optim_s:.2f}s ({self._fmt_pct(window_optim_s, window_train_total_s):.1f}%), "
                            f"avg_step={window_train_total_s / window_step_count:.4f}s"
                        )
                    else:
                        window_wall_s = time.perf_counter() - window_wall_start
                        avg_window_loss = (
                            float(window_loss_sum_tensor.detach().float().cpu().item())
                            / window_step_count
                            if window_loss_sum_tensor is not None
                            else 0.0
                        )
                        logging.info(
                            f"Train steps {window_start_step}-{total_step}: "
                            f"steps={window_step_count}, "
                            f"avg_loss={avg_window_loss:.6f}, "
                            f"wall={window_wall_s:.2f}s, "
                            f"avg_step={window_wall_s / window_step_count:.4f}s"
                        )
                    window_step_count = 0
                    window_loss_sum = 0.0
                    window_loss_sum_tensor = None
                    window_train_total_s = 0.0
                    window_to_device_s = 0.0
                    window_forward_loss_s = 0.0
                    window_backward_s = 0.0
                    window_optim_s = 0.0
                    window_start_step = total_step + 1
                    window_wall_start = time.perf_counter()

                # Step-level validation (only when eval_every_n_steps > 0).
                if self.eval_every_n_steps > 0 and total_step % self.eval_every_n_steps == 0:
                    logging.info(f"Evaluating at step {total_step}")
                    val_auc, val_logloss, eval_timing = self.evaluate_with_timing(epoch=epoch)
                    self.model.train()
                    if self.clear_cuda_cache_after_eval:
                        torch.cuda.empty_cache()

                    logging.info(f"Step {total_step} Validation | AUC: {val_auc}, LogLoss: {val_logloss}")
                    logging.info(
                        f"Eval timing @step {total_step}: total={eval_timing['eval_total_s']:.2f}s, "
                        f"step_loop={eval_timing['eval_step_loop_s']:.2f}s, "
                        f"avg_step={eval_timing['eval_avg_step_s']:.4f}s"
                    )

                    if self.writer:
                        self.writer.add_scalar('AUC/valid', val_auc, total_step)
                        self.writer.add_scalar('LogLoss/valid', val_logloss, total_step)

                    self._handle_validation_result(total_step, val_auc, val_logloss)

                    if self.early_stopping.early_stop:
                        logging.info(f"Early stopping at step {total_step}")
                        return

            if self.profile_train_timing:
                epoch_avg_loss = loss_sum / len(self.train_loader)
            else:
                epoch_avg_loss = (
                    float(loss_sum_tensor.detach().float().cpu().item()) / len(self.train_loader)
                    if loss_sum_tensor is not None
                    else 0.0
                )
            logging.info(f"Epoch {epoch}, Average Loss: {epoch_avg_loss}")
            if self.log_dataset_timestamp_stats and epoch == 1:
                logging.info(
                    "Training dataset timestamp range: "
                    f"{self._format_timestamp_range(epoch_timestamp_range)}"
                )
                logging.info(
                    "Training dataset day counts: "
                    f"{self._format_day_counts(epoch_day_counts)}"
                )
            if window_step_count > 0:
                if self.profile_train_timing:
                    avg_window_loss = window_loss_sum / window_step_count
                    logging.info(
                        f"Train timing steps {window_start_step}-{total_step} (partial): "
                        f"steps={window_step_count}, "
                        f"avg_loss={avg_window_loss:.6f}, "
                        f"total={window_train_total_s:.2f}s, "
                        f"to_device={window_to_device_s:.2f}s ({self._fmt_pct(window_to_device_s, window_train_total_s):.1f}%), "
                        f"forward+loss={window_forward_loss_s:.2f}s ({self._fmt_pct(window_forward_loss_s, window_train_total_s):.1f}%), "
                        f"backward={window_backward_s:.2f}s ({self._fmt_pct(window_backward_s, window_train_total_s):.1f}%), "
                        f"optim={window_optim_s:.2f}s ({self._fmt_pct(window_optim_s, window_train_total_s):.1f}%), "
                        f"avg_step={window_train_total_s / window_step_count:.4f}s"
                    )
                else:
                    window_wall_s = time.perf_counter() - window_wall_start
                    avg_window_loss = (
                        float(window_loss_sum_tensor.detach().float().cpu().item())
                        / window_step_count
                        if window_loss_sum_tensor is not None
                        else 0.0
                    )
                    logging.info(
                        f"Train steps {window_start_step}-{total_step} (partial): "
                        f"steps={window_step_count}, "
                        f"avg_loss={avg_window_loss:.6f}, "
                        f"wall={window_wall_s:.2f}s, "
                        f"avg_step={window_wall_s / window_step_count:.4f}s"
                    )

            val_auc, val_logloss, eval_timing = self.evaluate_with_timing(epoch=epoch)
            self.model.train()
            if self.clear_cuda_cache_after_eval:
                torch.cuda.empty_cache()

            logging.info(f"Epoch {epoch} Validation | AUC: {val_auc}, LogLoss: {val_logloss}")
            logging.info(
                f"Epoch {epoch} eval timing: total={eval_timing['eval_total_s']:.2f}s, "
                f"step_loop={eval_timing['eval_step_loop_s']:.2f}s, "
                f"avg_step={eval_timing['eval_avg_step_s']:.4f}s"
            )

            if self.writer:
                self.writer.add_scalar('AUC/valid', val_auc, total_step)
                self.writer.add_scalar('LogLoss/valid', val_logloss, total_step)

            self._handle_validation_result(total_step, val_auc, val_logloss)

            if self.early_stopping.early_stop:
                logging.info(f"Early stopping at epoch {epoch}")
                break

            # Reinitialize high-cardinality sparse params (Embeddings) as a
            # form of cold restart to reduce overfit.
            # Reference: KuaiShou Tech., "MultiEpoch: Reusing Training Data
            # for Click-Through Rate Prediction",
            # https://arxiv.org/pdf/2305.19531
            if self.reinit_sparse_epochs is None:
                should_reinit_epoch = epoch >= self.reinit_sparse_after_epoch
            else:
                should_reinit_epoch = epoch in self.reinit_sparse_epochs
            should_reinit_sparse = (
                should_reinit_epoch
                and self.sparse_optimizer is not None
            )
            if should_reinit_sparse:
                # Snapshot Adagrad state per parameter via data_ptr, so state
                # of low-cardinality embeddings can be preserved across rebuild.
                old_state: Dict[int, Any] = {}
                for group in self.sparse_optimizer.param_groups:
                    for p in group['params']:
                        if p.data_ptr() in self.sparse_optimizer.state:
                            old_state[p.data_ptr()] = self.sparse_optimizer.state[p]

                reinit_ptrs = self.raw_model.reinit_high_cardinality_params(self.reinit_cardinality_threshold)
                sparse_params = self.raw_model.get_sparse_params()
                self.sparse_optimizer = torch.optim.Adagrad(
                    sparse_params, lr=self.sparse_lr, weight_decay=self.sparse_weight_decay
                )
                # Restore optimizer state for low-cardinality embeddings only.
                restored = 0
                for p in sparse_params:
                    if p.data_ptr() not in reinit_ptrs and p.data_ptr() in old_state:
                        self.sparse_optimizer.state[p] = old_state[p.data_ptr()]
                        restored += 1
                logging.info(f"Rebuilt Adagrad optimizer after epoch {epoch}, "
                             f"restored optimizer state for {restored} low-cardinality params")
                # Re-sync EMA shadow for re-initialized parameters.
                if self.ema is not None:
                    self.ema.resync(self.raw_model, reinit_ptrs)

    def _make_model_input(self, device_batch: Dict[str, Any]) -> ModelInput:
        """Construct a ``ModelInput`` NamedTuple from a device_batch dict."""
        seq_domains = device_batch['_seq_domains']
        seq_data: Dict[str, torch.Tensor] = {}
        seq_lens: Dict[str, torch.Tensor] = {}
        seq_time_buckets: Dict[str, torch.Tensor] = {}
        seq_timestamps: Dict[str, torch.Tensor] = {}
        for domain in seq_domains:
            seq_data[domain] = device_batch[domain]
            seq_lens[domain] = device_batch[f'{domain}_len']
            B = device_batch[domain].shape[0]
            L = device_batch[domain].shape[2]
            seq_time_buckets[domain] = device_batch.get(
                f'{domain}_time_bucket',
                torch.zeros(B, L, dtype=torch.long, device=self.device))
            seq_timestamps[domain] = device_batch.get(
                f'{domain}_timestamp',
                torch.zeros(B, L, dtype=torch.long, device=self.device))
        return ModelInput(
            user_int_feats=device_batch['user_int_feats'],
            item_int_feats=device_batch['item_int_feats'],
            user_dense_feats=device_batch['user_dense_feats'],
            item_dense_feats=device_batch['item_dense_feats'],
            item_timestamps=device_batch.get(
                'timestamp',
                torch.zeros(
                    device_batch['item_int_feats'].shape[0],
                    dtype=torch.long,
                    device=self.device)),
            seq_data=seq_data,
            seq_lens=seq_lens,
            seq_time_buckets=seq_time_buckets,
            seq_timestamps=seq_timestamps,
        )

    def _train_step(self, batch: Dict[str, Any]) -> torch.Tensor:
        """Run one training step and return a detached loss scalar tensor."""
        device_batch = self._batch_to_device(batch)
        label = device_batch['label'].float()

        # Label smoothing: y' = y*(1-ε) + 0.5*ε
        if self.label_smoothing > 0:
            label = label * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing

        self.dense_optimizer.zero_grad()
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.zero_grad()

        model_input = self._make_model_input(device_batch)
        sample_weight = device_batch.get('sample_weight')
        with self._amp_context():
            logits = self.model(model_input)  # (B, 1)
            logits = logits.squeeze(-1)  # (B,)
            loss = self._compute_loss(logits, label, sample_weight)
        loss.backward()
        # foreach=False: avoids a PyTorch _foreach_norm CUDA kernel bug observed
        # with certain tensor shapes in this project.
        torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), max_norm=1.0, foreach=False)

        self.dense_optimizer.step()
        if self.dense_lr_scheduler is not None:
            self.dense_lr_scheduler.step()
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.step()

        # EMA update
        if self.ema is not None:
            self.ema.update(self.raw_model)

        return loss.detach()

    def _mean_temporal_weighted_loss(
        self,
        per_sample: torch.Tensor,
        sample_weight: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if sample_weight is None:
            return per_sample.mean()
        w = sample_weight.to(per_sample.device, dtype=per_sample.dtype)
        if per_sample.dim() > 1:
            w = w.reshape(-1, *([1] * (per_sample.dim() - 1)))
        return (per_sample * w).mean()

    def _batch_pairwise_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Batch-internal pairwise ranking loss for AUC-oriented training."""
        pos_logits = logits[labels > 0.5]
        neg_logits = logits[labels <= 0.5]
        if pos_logits.numel() == 0 or neg_logits.numel() == 0:
            return logits.new_zeros(())
        diffs = pos_logits.unsqueeze(1) - neg_logits.unsqueeze(0)
        return F.softplus(-diffs).mean()

    def _compute_loss(
        self,
        logits: torch.Tensor,
        label: torch.Tensor,
        sample_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.loss_type == 'focal':
            focal = sigmoid_focal_loss(
                logits, label,
                alpha=self.focal_alpha,
                gamma=self.focal_gamma,
                reduction='none',
            )
            return self._mean_temporal_weighted_loss(focal, sample_weight)
        if self.loss_type == 'bce_weighted':
            if logits.dim() == 1:
                pos_w = torch.tensor(
                    self.bce_pos_weight,
                    device=logits.device,
                    dtype=logits.dtype,
                )
            else:
                c = logits.shape[-1]
                pos_w = torch.full(
                    (c,),
                    self.bce_pos_weight,
                    device=logits.device,
                    dtype=logits.dtype,
                )
            per = F.binary_cross_entropy_with_logits(
                logits, label, pos_weight=pos_w, reduction='none')
            return self._mean_temporal_weighted_loss(per, sample_weight)
        if self.loss_type == 'bce_pairwise':
            bce = F.binary_cross_entropy_with_logits(logits, label, reduction='none')
            bce_loss = self._mean_temporal_weighted_loss(bce, sample_weight)
            pairwise_loss = self._batch_pairwise_loss(logits, label)
            return bce_loss + self.pairwise_lambda * pairwise_loss
        per = F.binary_cross_entropy_with_logits(logits, label, reduction='none')
        return self._mean_temporal_weighted_loss(per, sample_weight)

    def _train_step_profiled(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Run one train step and return timing stats for platform logs."""
        self._sync_device()
        t0 = time.perf_counter()
        device_batch = self._batch_to_device(batch)
        self._sync_device()
        t1 = time.perf_counter()
        label = device_batch['label'].float()

        self.dense_optimizer.zero_grad()
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.zero_grad()

        model_input = self._make_model_input(device_batch)
        sample_weight = device_batch.get('sample_weight')
        with self._amp_context():
            logits = self.model(model_input)  # (B, 1)
            logits = logits.squeeze(-1)  # (B,)
            loss = self._compute_loss(logits, label, sample_weight)
        self._sync_device()
        t2 = time.perf_counter()

        loss.backward()
        # foreach=False: avoids a PyTorch _foreach_norm CUDA kernel bug observed
        # with certain tensor shapes in this project.
        torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), max_norm=1.0, foreach=False)
        self._sync_device()
        t3 = time.perf_counter()

        self.dense_optimizer.step()
        if self.dense_lr_scheduler is not None:
            self.dense_lr_scheduler.step()
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.step()
        # EMA update
        if self.ema is not None:
            self.ema.update(self.raw_model)
        self._sync_device()
        t4 = time.perf_counter()

        return {
            'loss': float(loss.item()),
            'batch_total_s': t4 - t0,
            'to_device_s': t1 - t0,
            'forward_loss_s': t2 - t1,
            'backward_s': t3 - t2,
            'optim_s': t4 - t3,
        }

    def evaluate(self, epoch: Optional[int] = None) -> Tuple[float, float]:
        """Run validation over ``self.valid_loader`` and return ``(AUC, logloss)``.

        NaN predictions (which can arise from exploding gradients) are filtered
        out before computing both metrics.
        """
        print("Start Evaluation (PCVRHyFormer) - validation")
        # When EMA is enabled, evaluation uses the smoothed shadow weights.
        if self.ema is not None:
            self.ema.apply_shadow(self.raw_model)
        self.model.eval()
        if not epoch:
            epoch = -1

        all_logits_list = []
        all_labels_list = []
        eval_timestamp_range: Optional[Tuple[int, int]] = None
        eval_day_counts: Dict[int, int] = {}
        eval_start = time.perf_counter()
        eval_log_interval = 50
        try:
            total_eval_steps = len(self.valid_loader)
        except TypeError:
            total_eval_steps = -1
        total_eval_rows = 0
        logging.info(
            "Evaluation loop started"
            + (f": total_steps={total_eval_steps}" if total_eval_steps >= 0 else "")
        )

        with torch.no_grad():
            for step, batch in enumerate(self.valid_loader):
                step_start = time.perf_counter()
                if self.log_dataset_timestamp_stats:
                    eval_timestamp_range = self._merge_timestamp_range(
                        eval_timestamp_range,
                        self._batch_timestamp_range(batch),
                    )
                    self._merge_day_counts_from_batch(eval_day_counts, batch)
                logits, labels = self._evaluate_step(batch)
                total_eval_rows += int(labels.numel())
                all_logits_list.append(logits.detach().float().cpu())
                all_labels_list.append(labels.detach().long().cpu())
                if step == 0 or (step + 1) % eval_log_interval == 0:
                    total_part = f"/{total_eval_steps}" if total_eval_steps >= 0 else ""
                    logging.info(
                        f"Evaluation progress: step={step + 1}{total_part}, "
                        f"rows={total_eval_rows}, "
                        f"last_step_s={time.perf_counter() - step_start:.3f}, "
                        f"elapsed_s={time.perf_counter() - eval_start:.1f}")

        logging.info(
            f"Evaluation loop finished: steps={len(all_logits_list)}, "
            f"rows={total_eval_rows}, elapsed_s={time.perf_counter() - eval_start:.1f}; "
            "concatenating logits/labels")
        all_logits = torch.cat(all_logits_list, dim=0)
        all_labels = torch.cat(all_labels_list, dim=0)
        logging.info(
            f"Evaluation concat done: n={all_labels.numel()}, "
            "computing sigmoid/AUC/logloss")

        # Binary AUC via sklearn.
        probs = torch.sigmoid(all_logits).numpy()
        labels_np = all_labels.numpy()

        # Filter NaN predictions (may appear if gradients explode).
        nan_mask = np.isnan(probs)
        if nan_mask.any():
            n_nan = int(nan_mask.sum())
            logging.warning(f"[Evaluate] {n_nan}/{len(probs)} predictions are NaN, filtering them out")
            valid_mask = ~nan_mask
            probs = probs[valid_mask]
            labels_np = labels_np[valid_mask]

        if len(probs) == 0 or len(np.unique(labels_np)) < 2:
            auc = 0.0
        else:
            auc = float(roc_auc_score(labels_np, probs))

        # Binary logloss (same NaN filtering).
        valid_logits = all_logits[~torch.isnan(all_logits)]
        valid_labels = all_labels[~torch.isnan(all_logits)]
        if len(valid_logits) > 0:
            logloss = F.binary_cross_entropy_with_logits(valid_logits, valid_labels.float()).item()
        else:
            logloss = float('inf')
        logging.info(
            f"Evaluation metrics computed: auc={auc}, logloss={logloss}, "
            f"total_s={time.perf_counter() - eval_start:.1f}")

        if self.log_dataset_timestamp_stats:
            logging.info(
                "Evaluation dataset timestamp range: "
                f"{self._format_timestamp_range(eval_timestamp_range)}"
            )
            logging.info(
                "Evaluation dataset day counts: "
                f"{self._format_day_counts(eval_day_counts)}"
            )

        # Restore training weights after EMA evaluation.
        if self.ema is not None:
            self.ema.restore(self.raw_model)

        return auc, logloss

    def evaluate_with_timing(
        self,
        epoch: Optional[int] = None,
    ) -> Tuple[float, float, Dict[str, float]]:
        """Run validation and return metrics plus timing stats."""
        t0 = time.perf_counter()
        val_auc, val_logloss = self.evaluate(epoch=epoch)
        total_s = time.perf_counter() - t0
        steps = max(1, len(self.valid_loader))
        timing = {
            'eval_total_s': total_s,
            'eval_step_loop_s': total_s,
            'eval_avg_step_s': total_s / steps,
        }
        return val_auc, val_logloss, timing

    def _evaluate_step(
        self, batch: Dict[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run a single validation step and return ``(logits, labels)``."""
        device_batch = self._batch_to_device(batch)
        label = device_batch['label']

        model_input = self._make_model_input(device_batch)
        with self._amp_context():
            logits = self.model(model_input)  # (B, 1)
        logits = logits.squeeze(-1)  # (B,)

        return logits, label

    def finetune(
        self,
        train_loader: DataLoader,
        num_epochs: int,
        lr_mult: float = 0.1,
        patience: int = 2,
        keep_sparse_reinit: bool = False,
        stage_label: str = 'stage2',
    ) -> None:
        """Recent-data fine-tune entrypoint (Stage 2 of two-stage training).

        Replaces ``self.train_loader`` with ``train_loader`` (typically a
        small recent-window loader), scales all current optimizer LRs by
        ``lr_mult``, disables the cosine warmup scheduler (Stage 1 has
        already consumed it), and runs ``num_epochs`` of fine-tuning with
        a fresh EarlyStopping that has its own ``patience``.

        Sparse Embedding re-init is disabled by default — the point of
        Stage 2 is to fine-tune the parameters Stage 1 produced, not to
        cold-restart them. Pass ``keep_sparse_reinit=True`` to keep doing
        end-of-epoch re-init.

        EMA, AMP, gradient clipping, dual-optimizer step ordering, and
        sidecar checkpoint writing are inherited unchanged from
        ``self._train_step`` / ``self._handle_validation_result``.
        """
        old_train_loader = self.train_loader
        old_dense_lr_scheduler = self.dense_lr_scheduler
        old_reinit_after = self.reinit_sparse_after_epoch
        old_reinit_epochs = self.reinit_sparse_epochs
        old_early_stopping = self.early_stopping

        self.train_loader = train_loader
        # Stage 1 has already warmed up; further cosine decay on a different
        # data window would double-warmup and disrupt the fine-tune signal.
        self.dense_lr_scheduler = None
        if not keep_sparse_reinit:
            # A value far greater than num_epochs blocks the after-epoch
            # branch; an empty list blocks the per-epoch-list branch.
            self.reinit_sparse_after_epoch = num_epochs + 1
            self.reinit_sparse_epochs = []

        # Snapshot old LRs so they can be restored after finetune().
        dense_old_lrs = [g['lr'] for g in self.dense_optimizer.param_groups]
        for g in self.dense_optimizer.param_groups:
            g['lr'] = g['lr'] * float(lr_mult)
        if self.sparse_optimizer is not None:
            sparse_old_lrs = [g['lr'] for g in self.sparse_optimizer.param_groups]
            for g in self.sparse_optimizer.param_groups:
                g['lr'] = g['lr'] * float(lr_mult)
        else:
            sparse_old_lrs = None

        new_lrs_dense = [g['lr'] for g in self.dense_optimizer.param_groups]
        new_lrs_sparse = (
            [g['lr'] for g in self.sparse_optimizer.param_groups]
            if self.sparse_optimizer is not None else None)
        logging.info(
            f"[{stage_label}] fine-tune start: epochs={num_epochs}, "
            f"lr_mult={lr_mult}, dense_lrs={new_lrs_dense}, "
            f"sparse_lrs={new_lrs_sparse}, "
            f"keep_sparse_reinit={keep_sparse_reinit}, patience={patience}")

        # Stage 2 gets its own EarlyStopping so its patience counter does
        # not inherit Stage 1's accumulated no-improvement counter, and so
        # checkpoint paths can be tagged with the stage label below.
        stage2_ckpt_dir = os.path.join(self.save_dir, f"{stage_label}_placeholder")
        self.early_stopping = EarlyStopping(
            checkpoint_path=os.path.join(stage2_ckpt_dir, "model.pt"),
            patience=patience,
            label=stage_label,
        )

        # Total step counter local to Stage 2 to keep TensorBoard scalars
        # monotonically increasing without colliding with Stage 1.
        total_step = 0
        try:
            for epoch in range(1, num_epochs + 1):
                self.model.train()
                loss_sum_tensor: Optional[torch.Tensor] = None
                step_count = 0
                for step, batch in enumerate(self.train_loader):
                    loss_tensor = self._train_step(batch)
                    loss_sum_tensor = (
                        loss_tensor if loss_sum_tensor is None
                        else loss_sum_tensor + loss_tensor
                    )
                    step_count += 1
                    total_step += 1
                    if (
                        self.writer
                        and self.train_scalar_log_interval > 0
                        and total_step % self.train_scalar_log_interval == 0
                    ):
                        self.writer.add_scalar(
                            f'Loss/{stage_label}_train',
                            float(loss_tensor.detach().float().cpu().item()),
                            total_step,
                        )

                avg_loss = (
                    float(loss_sum_tensor.detach().float().cpu().item()) / max(1, step_count)
                    if loss_sum_tensor is not None else 0.0
                )
                logging.info(f"[{stage_label}] epoch {epoch}/{num_epochs} avg loss={avg_loss:.6f}")

                val_auc, val_logloss, eval_timing = self.evaluate_with_timing(epoch=epoch)
                self.model.train()
                if self.clear_cuda_cache_after_eval:
                    torch.cuda.empty_cache()
                logging.info(
                    f"[{stage_label}] epoch {epoch} Validation | "
                    f"AUC: {val_auc}, LogLoss: {val_logloss}")
                logging.info(
                    f"[{stage_label}] epoch {epoch} eval timing: "
                    f"total={eval_timing['eval_total_s']:.2f}s, "
                    f"avg_step={eval_timing['eval_avg_step_s']:.4f}s")
                if self.writer:
                    self.writer.add_scalar(f'AUC/{stage_label}_valid', val_auc, total_step)
                    self.writer.add_scalar(f'LogLoss/{stage_label}_valid', val_logloss, total_step)

                self._handle_validation_result(total_step, val_auc, val_logloss)
                if self.early_stopping.early_stop:
                    logging.info(f"[{stage_label}] early stopping at epoch {epoch}")
                    break
        finally:
            # Restore everything we touched so the trainer instance is
            # reusable (e.g. for a second fine-tune call).
            self.train_loader = old_train_loader
            self.dense_lr_scheduler = old_dense_lr_scheduler
            self.reinit_sparse_after_epoch = old_reinit_after
            self.reinit_sparse_epochs = old_reinit_epochs
            for g, lr in zip(self.dense_optimizer.param_groups, dense_old_lrs):
                g['lr'] = lr
            if self.sparse_optimizer is not None and sparse_old_lrs is not None:
                for g, lr in zip(self.sparse_optimizer.param_groups, sparse_old_lrs):
                    g['lr'] = lr
            self.early_stopping = old_early_stopping

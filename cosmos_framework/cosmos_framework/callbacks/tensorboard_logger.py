# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""TensorBoard logging callback (used when W&B is disabled)."""

import math
import os
import time
import zlib

import torch
from cosmos_framework.callbacks.every_n import EveryN
from cosmos_framework.utils import distributed, log

_TB_WRITER = None
# Events buffered by the SummaryWriter before it writes to disk.
_TB_MAX_QUEUE = 100000


def get_tb_writer():
    """Return the shared rank-0 SummaryWriter (or None if TB logging is not active / not rank 0)."""
    return _TB_WRITER


def tb_log_scalars(info: dict, iteration: int, prefix: str = "") -> None:
    """Mirror a wandb-style scalar dict onto the shared rank-0 SummaryWriter."""
    writer = _TB_WRITER
    if writer is None or not info:
        return
    for key, value in info.items():
        scalar = _as_float(value)
        if scalar is None:
            continue
        writer.add_scalar(f"{prefix}{key}", scalar, iteration)


def _as_float(v):
    """Best-effort scalar float from a tensor or number; ``None`` if not convertible."""
    try:
        if isinstance(v, torch.Tensor):
            if v.numel() == 0:
                return None
            return float(v.detach().float().mean().item())
        return float(v)
    except (TypeError, ValueError, RuntimeError):
        return None


_REDUCED_KEYS: tuple[str, ...] = (
    "total",
    "loss_finite",
    "flow_matching_loss_vision",
    "flow_matching_loss_action",
    "flow_matching_loss_sound",
    "aux_loss_und",
    "aux_loss_gen",
    "grad_norm",
    "data_wait_s",
)

_PER_DATASET_KEYS: dict[str, str] = {
    "total": "per_dataset_loss",
    "flow_matching_loss_vision": "per_dataset_vision",
    "flow_matching_loss_action": "per_dataset_action",
    "und_token_length": "per_dataset_tokens_und",
    "vision_token_length": "per_dataset_tokens_vision",
    "action_token_length": "per_dataset_tokens_action",
    "data_wait_s": "per_dataset_data_wait_s",
}

_PD_SEP = "@"


_DATA_KEYS: dict[str, str] = {
    "data_wait_s": "data/wait_s",
}


class _MeanAccumulator:
    """Windowed sum/count per key, accumulated ON DEVICE and reduced across ranks on flush."""

    def __init__(self, keys: tuple[str, ...]) -> None:
        self._keys = keys
        self._idx = {k: i for i, k in enumerate(keys)}
        self._buf: torch.Tensor | None = None

    @staticmethod
    def _device() -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _ensure(self) -> torch.Tensor:
        if self._buf is None:
            self._buf = torch.zeros(
                len(self._keys), 2, dtype=torch.float64, device=self._device()
            )
        return self._buf

    def update_many(self, values: dict[str, object]) -> None:
        """Accumulate a whole step in a handful of kernels, with no host sync."""
        idxs, scalars = [], []
        for key, value in values.items():
            i = self._idx.get(key)
            if i is None or value is None:
                continue
            if isinstance(value, torch.Tensor):
                if value.numel() == 0:
                    continue
                v = value.detach()
                if v.numel() != 1:
                    v = v.mean()
                scalars.append(v.reshape(()).to(torch.float64))
            else:
                f = float(value)
                if not math.isfinite(f):
                    continue
                scalars.append(
                    torch.tensor(f, dtype=torch.float64, device=self._device())
                )
            idxs.append(i)
        if not idxs:
            return
        buf = self._ensure()
        vals = torch.stack(scalars).to(buf.device)
        fin = torch.isfinite(vals)
        safe = torch.where(fin, vals, torch.zeros_like(vals))
        index = torch.as_tensor(idxs, dtype=torch.long, device=buf.device)
        buf[:, 0].index_add_(0, index, safe)
        buf[:, 1].index_add_(0, index, fin.to(torch.float64))

    def update(self, key: str, value) -> None:
        """Single-key convenience; prefer ``update_many`` on the hot path."""
        self.update_many({key: value})

    def flush(self) -> dict[str, float]:
        """All-reduce and reset."""
        buf = self._ensure()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(buf, op=torch.distributed.ReduceOp.SUM)
        host = buf.cpu()
        self._buf = None
        out: dict[str, float] = {}
        for k, i in self._idx.items():
            n = float(host[i, 1])
            if n > 0:
                out[k] = float(host[i, 0]) / n
        return out


class TensorBoardLogger(EveryN):
    """Log loss/lr/iter-speed/GPU-util to TensorBoard under the local run directory."""

    def __init__(
        self,
        *args,
        grad_norm_every_n: int = 50,
        diag_every_n: int = 50,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.name = self.__class__.__name__
        self._optimizer = None
        self._t = None
        self._t_iter = 0
        self._local_tb = ""
        self._acc = _MeanAccumulator(_REDUCED_KEYS)
        self._gn = _MeanAccumulator(("grad_norm",))
        self._per_ds: _MeanAccumulator | None = None
        self._per_ds_names: tuple[str, ...] = ()
        self._my_ds: str = ""
        self._per_ds_checked = False
        self._per_ds_guarded = False
        self._step_wait_s = 0.0
        self._max_wait_s = 0.0
        self._max_wait_rank: int | None = None
        self._last_gn_iter = -1
        self.grad_norm_every_n = int(grad_norm_every_n)
        self.diag_every_n = int(diag_every_n)
        every = self.every_n or 1
        if self.grad_norm_every_n % every != 0:
            log.warning(
                f"[TensorBoardLogger] grad_norm_every_n={self.grad_norm_every_n} is not a multiple "
                f"of every_n={every}; rounding up so the grad-norm flush is reachable."
            )
            self.grad_norm_every_n = ((self.grad_norm_every_n // every) + 1) * every
        if self.diag_every_n % every != 0:
            self.diag_every_n = ((self.diag_every_n // every) + 1) * every

    def on_train_start(self, model, iteration: int = 0) -> None:
        global _TB_WRITER
        if distributed.get_rank() != 0:
            return
        from torch.utils.tensorboard import SummaryWriter

        self._local_tb = f"{self.config.job.path_local}/tb"
        os.makedirs(self._local_tb, exist_ok=True)
        _TB_WRITER = SummaryWriter(
            log_dir=self._local_tb, flush_secs=120, max_queue=_TB_MAX_QUEUE
        )
        log.info(
            f"[TensorBoardLogger] TB events -> {self._local_tb}; max_queue={_TB_MAX_QUEUE}"
        )

    def on_before_optimizer_step(
        self, model, optimizer, scheduler, grad_scaler, iteration: int = 0
    ) -> None:
        self._optimizer = optimizer
        _src = model[0] if isinstance(model, (list, tuple)) and model else model
        published = getattr(_src, "_cosmos_last_grad_norm", None)
        if published is not None and published[0] != self._last_gn_iter:
            self._last_gn_iter = published[0]
            self._gn.update("grad_norm", published[1])

    def _ensure_per_dataset(self) -> None:
        """Build the per-dataset accumulator once, from the loader's own published list."""
        if self._per_ds is not None or self._per_ds_checked:
            return
        self._per_ds_checked = True
        names = [
            n
            for n in os.environ.get("COSMOS_JOINT_DATASETS", "").split(",")
            if n.strip()
        ]
        mine = os.environ.get("COSMOS_RANK_DATASET", "").strip()
        if len(names) < 2:
            return
        if mine not in names:
            log.warning(
                f"[TensorBoardLogger] COSMOS_RANK_DATASET={mine!r} is not in "
                f"COSMOS_JOINT_DATASETS={names}; per-dataset curves disabled on this rank.",
                rank0_only=False,
            )
            return
        self._per_ds_names = tuple(names)
        self._my_ds = mine
        self._per_ds = _MeanAccumulator(
            tuple(
                f"{m}{_PD_SEP}{d}"
                for d in self._per_ds_names
                for m in _PER_DATASET_KEYS
            )
        )
        log.info(
            f"[TensorBoardLogger] per-dataset curves ON: this rank serves {mine!r} of "
            f"{list(self._per_ds_names)} ({len(_PER_DATASET_KEYS)} metrics x "
            f"{len(self._per_ds_names)} datasets)",
            rank0_only=False,
        )

    def _per_dataset_update(self, step: dict, output_batch) -> None:
        """Accumulate this step into THIS rank's dataset slots only."""
        self._ensure_per_dataset()
        if self._per_ds is None:
            return
        ob = output_batch if isinstance(output_batch, dict) else {}
        vals: dict[str, object] = {}
        for key in _PER_DATASET_KEYS:
            v = step.get(key, ob.get(key))
            if v is not None:
                vals[f"{key}{_PD_SEP}{self._my_ds}"] = v
        self._per_ds.update_many(vals)

    def _per_dataset_guard(self) -> None:
        """Once, before the first per-dataset flush: prove every rank packed the SAME key tuple."""
        if self._per_ds_guarded:
            return
        self._per_ds_guarded = True
        if not (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        ):
            return
        keys = self._per_ds._keys if self._per_ds is not None else ()
        crc = zlib.crc32(",".join(keys).encode()) & 0xFFFFFFFF if keys else 0
        probe = torch.tensor(
            [float(len(keys)), float(crc)],
            dtype=torch.float64,
            device=_MeanAccumulator._device(),
        )
        lo, hi = probe.clone(), probe.clone()
        torch.distributed.all_reduce(lo, op=torch.distributed.ReduceOp.MIN)
        torch.distributed.all_reduce(hi, op=torch.distributed.ReduceOp.MAX)
        if not torch.equal(lo, hi):
            raise RuntimeError(
                "[TensorBoardLogger] ranks disagree on the per-dataset key tuple "
                f"(n_keys/crc32 min={lo.tolist()} max={hi.tolist()}; this rank has "
                f"n_keys={len(keys)} crc={crc}, dataset={self._my_ds!r}, "
                f"COSMOS_JOINT_DATASETS={os.environ.get('COSMOS_JOINT_DATASETS')!r}). "
                "Reducing these would DEADLOCK, so it is refused here instead."
            )

    def on_training_step_end(
        self, model, data_batch, output_batch, loss, iteration: int = 0
    ) -> None:
        """Accumulate on EVERY rank at EVERY step, then let EveryN decide when to flush."""
        step = {
            "total": loss,
            "loss_finite": torch.isfinite(loss.detach()).all().to(torch.float64),
        }
        for key in _REDUCED_KEYS:
            if key in output_batch:
                step[key] = output_batch[key]
        step["data_wait_s"] = self._step_wait_s
        self._max_wait_s = max(self._max_wait_s, self._step_wait_s)
        self._step_wait_s = 0.0
        self._acc.update_many(step)
        self._per_dataset_update(step, output_batch)
        super().on_training_step_end(model, data_batch, output_batch, loss, iteration)

    def on_training_step_batch_end(
        self, model, data_batch, output_batch, loss, iteration: int = 0
    ) -> None:
        """Sum the loader wait across the micro-batches of one optimizer step."""
        if isinstance(data_batch, dict):
            w = data_batch.get("_data_wait_s")
            if w is not None:
                self._step_wait_s += float(w)
        parent = getattr(super(), "on_training_step_batch_end", None)
        if parent is not None:
            parent(model, data_batch, output_batch, loss, iteration)

    def _reduce_max_wait(self) -> float | None:
        """Worst per-step loader wait across ALL ranks in the window, then reset."""
        local = self._max_wait_s
        self._max_wait_s = 0.0
        self._max_wait_rank = None
        if not (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        ):
            return local
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        rank = float(torch.distributed.get_rank())
        t = torch.tensor([local, -rank], dtype=torch.float64, device=dev)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
        worst = float(t[0].item())
        mine = -rank if local >= worst else float("-inf")
        r = torch.tensor([mine], dtype=torch.float64, device=dev)
        torch.distributed.all_reduce(r, op=torch.distributed.ReduceOp.MAX)
        self._max_wait_rank = int(-r.item()) if r.item() != float("-inf") else None
        return worst

    def _first_lr(self):
        """Current LR, or None."""
        opt = self._optimizer
        if opt is None:
            return None
        opts = list(opt) if hasattr(opt, "__iter__") else [opt]
        for o in opts:
            param_groups = getattr(o, "param_groups", None)
            if param_groups:
                return float(param_groups[0]["lr"])
        return None

    def _all_lrs(self):
        """LR of every param group across the wrapped optimizers (cosmos OptimizersContainer is iterable)."""
        opt = self._optimizer
        if opt is None:
            return []
        opts = list(opt) if hasattr(opt, "__iter__") else [opt]
        lrs = []
        for o in opts:
            for pg in getattr(o, "param_groups", None) or []:
                lrs.append(float(pg["lr"]))
        return lrs

    def _log_lr(self, writer, iteration: int) -> None:
        lr = self._first_lr()
        if lr is not None:
            writer.add_scalar("train/lr", lr, iteration)
        for i, group_lr in enumerate(self._all_lrs()):
            writer.add_scalar(f"train/lr_group{i}", group_lr, iteration)

    def _log_tokens(self, writer, output_batch, iteration: int) -> None:
        total_tokens = 0.0
        for batch_key, tb_tag in (
            ("und_token_length", "tokens/und"),
            ("vision_token_length", "tokens/vision"),
            ("action_token_length", "tokens/action"),
            ("sound_token_length", "tokens/sound"),
        ):
            n = _as_float(output_batch.get(batch_key, 0))
            if n:
                writer.add_scalar(tb_tag, n, iteration)
                total_tokens += n
        if total_tokens:
            writer.add_scalar("tokens/total", total_tokens, iteration)

    def _log_perf(self, writer, iteration: int) -> None:
        now = time.time()
        if self._t is not None:
            elapsed_iters = max(1, iteration - self._t_iter)
            writer.add_scalar(
                "perf/iter_speed_s",
                (now - self._t) / elapsed_iters / self.step_size,
                iteration,
            )
        self._t = now
        self._t_iter = iteration
        try:
            writer.add_scalar(
                "perf/gpu_util_pct", float(torch.cuda.utilization()), iteration
            )
        except Exception:
            pass
        try:
            writer.add_scalar(
                "perf/gpu_mem_peak_gb",
                torch.cuda.max_memory_allocated() / 1e9,
                iteration,
            )
            writer.add_scalar(
                "perf/gpu_mem_reserved_gb",
                torch.cuda.memory_reserved() / 1e9,
                iteration,
            )
        except Exception:
            pass

    def every_n_impl(
        self, trainer, model, data_batch, output_batch, loss, iteration: int
    ) -> None:
        reduced = self._acc.flush()
        wait_max = self._reduce_max_wait()
        self._per_dataset_guard()
        per_ds = self._per_ds.flush() if self._per_ds is not None else {}
        gn = None
        if self.grad_norm_every_n and iteration % self.grad_norm_every_n == 0:
            gn = self._gn.flush().get("grad_norm")

        if not distributed.is_rank0():
            return
        writer = _TB_WRITER
        if writer is None:
            return
        if "total" in reduced:
            writer.add_scalar("train/loss", reduced["total"], iteration)
        if "loss_finite" in reduced:
            writer.add_scalar("train/loss_is_finite", reduced["loss_finite"], iteration)
        for key, val in reduced.items():
            if key in ("total", "loss_finite", "grad_norm"):
                continue
            writer.add_scalar(
                _DATA_KEYS.get(key, f"train_detail/{key}"), val, iteration
            )
        for key, val in per_ds.items():
            metric, _, ds = key.partition(_PD_SEP)
            writer.add_scalar(f"{_PER_DATASET_KEYS[metric]}/{ds}", val, iteration)
        if gn is not None:
            writer.add_scalar("train/grad_norm", gn, iteration)
        if wait_max is not None:
            writer.add_scalar("data/wait_s_max", wait_max, iteration)
            if self._max_wait_rank is not None:
                writer.add_scalar(
                    "data/wait_s_max_rank", float(self._max_wait_rank), iteration
                )
        self._log_lr(writer, iteration)
        if self.diag_every_n and iteration % self.diag_every_n == 0:
            self._log_tokens(writer, output_batch, iteration)
            self._log_perf(writer, iteration)
        if self.diag_every_n and iteration % self.diag_every_n == 0:
            writer.flush()

    def on_train_end(self, model, iteration: int = 0) -> None:
        if _TB_WRITER is not None:
            _TB_WRITER.flush()

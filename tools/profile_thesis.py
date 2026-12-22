"""Run the thesis trainer under Nsight Systems instrumentation, without editing it.

Imports scripts/train_baseline.py from the thesis repo, wraps a few of its
functions to add NVTX ranges (forward, backward, optimizer step, epoch,
validation) and optional performance settings, then calls its main().

Run from the thesis repo root, so its relative paths resolve:

  cd ~/projects/eeg-mi-thesis-code
  uv run python ~/projects/thesis-acceleration/tools/profile_thesis.py \
      [--capture-epoch 2] [--amp fp16|bf16] [--tf32 on|off] [--compile default] [--attn math|triton-math|triton|cuda|packed] \
      [--loader-workers 4] -- \
      --config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 \
      --batch-size 64 --epochs 2 --tracking none

--capture-epoch N calls cudaProfilerStart/Stop around epoch N (training and
validation); use it with `nsys profile --capture-range=cudaProfilerApi`.
--loader-workers N overrides the trainer's DataLoader num_workers (it uses 0).
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import sys
from pathlib import Path

import torch
from torch.cuda import nvtx

# Checkpoints and result CSVs of profiling runs, kept apart from thesis results.
SCRATCH = Path(__file__).resolve().parent.parent / "runs"


def gib(n_bytes: int) -> str:
    return f"{n_bytes / 2**30:.2f} GiB"


def print_memory(label: str) -> None:
    print(
        f"[profile] {label}: max_memory_allocated={gib(torch.cuda.max_memory_allocated())}"
        f"  max_memory_reserved={gib(torch.cuda.max_memory_reserved())}",
        flush=True,
    )


def load_train_baseline():
    """Import scripts/train_baseline.py from the current directory as a module."""
    path = Path.cwd() / "scripts" / "train_baseline.py"
    if not path.exists():
        sys.exit("Run this from the eeg-mi-thesis-code directory.")
    sys.path.insert(0, str(Path.cwd()))
    spec = importlib.util.spec_from_file_location("train_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_amp(trainer, epoch: dict, dtype: torch.dtype) -> None:
    """Replace the training epoch with an autocast version; run evaluation under autocast.

    FP16 uses a GradScaler; BF16 has FP32's exponent range and does not need one.
    """
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    stats = {"skipped": 0}

    def train_epoch_amp(model, loader, optimizer, criterion, device, micro_batch=0):
        # Mirrors src/training/trainer.py:train_epoch, without the micro-batch path.
        assert not micro_batch, "--amp does not support micro_batch"
        model.train()
        total_loss, correct, n = 0.0, 0, 0
        use_abs_bias = getattr(model, "use_abs_temporal_bias", False)
        for batch in loader:
            if len(batch) == 3:
                X, y, window_idx = batch
            else:
                X, y = batch
                window_idx = None
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.autocast("cuda", dtype=dtype):
                if use_abs_bias and window_idx is not None:
                    logits = model(X, window_idx=window_idx.to(device))
                else:
                    logits = model(X)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.is_enabled() and scaler.get_scale() < scale_before:  # step skipped
                stats["skipped"] += 1
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        print(f"[profile] epoch {epoch['n']}: GradScaler scale={scaler.get_scale():g}"
              f"  skipped steps so far={stats['skipped']}", flush=True)
        return total_loss / n, correct / n

    trainer.train_epoch = train_epoch_amp

    for name in ("voted_evaluate", "majority_vote_accuracy"):
        original = getattr(trainer, name)

        @functools.wraps(original)
        def under_autocast(*a, _original=original, **kw):
            with torch.autocast("cuda", dtype=dtype):
                return _original(*a, **kw)

        setattr(trainer, name, under_autocast)


def install_loader(trainer, workers: int) -> None:
    """Give the trainer's DataLoaders an NVTX range per batch and, if workers >= 0,
    that many worker processes (kept alive across epochs, batches prefetched)."""
    from torch.utils.data import DataLoader

    class InstrumentedDataLoader(DataLoader):
        def __init__(self, *a, **kw):
            if workers >= 0:
                kw["num_workers"] = workers
                if workers > 0:
                    kw["persistent_workers"] = True
                    kw["prefetch_factor"] = 4
            super().__init__(*a, **kw)

        def __iter__(self):
            it = super().__iter__()
            while True:
                nvtx.range_push("data")
                try:
                    batch = next(it)
                except StopIteration:
                    return
                finally:
                    nvtx.range_pop()
                yield batch

    trainer.DataLoader = InstrumentedDataLoader


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--capture-epoch", type=int, default=0,
                    help="epoch to record with cudaProfilerStart/Stop (0 = off)")
    ap.add_argument("--amp", choices=["none", "fp16", "bf16"], default="none",
                    help="fp16: autocast + GradScaler; bf16: autocast only (Ampere+)")
    ap.add_argument("--tf32", choices=["default", "on", "off"], default="default",
                    help="TF32 for matmuls and cuDNN convolutions (Ampere+); "
                         "default keeps PyTorch's defaults, as in the thesis runs")
    ap.add_argument("--compile", choices=["none", "default", "reduce-overhead", "max-autotune"], default="none",
                    help="torch.compile the model's forward")
    ap.add_argument("--attn", default="sdpa",
                    choices=["sdpa", "math", "math-spatial", "triton-spatial", "triton-math", "triton", "cuda",
                             "packed", "packed-math"],
                    help="attention implementation (tools/attention_patch.py)")
    ap.add_argument("--loader-workers", type=int, default=-1,
                    help="DataLoader worker processes for training and validation (-1 = trainer's 0)")
    ap.add_argument("trainer_args", nargs=argparse.REMAINDER,
                    help="arguments for train_baseline.py, after --")
    args = ap.parse_args()
    trainer_args = [a for a in args.trainer_args if a != "--"]

    if args.tf32 != "default":
        torch.backends.cuda.matmul.allow_tf32 = args.tf32 == "on"
        torch.backends.cudnn.allow_tf32 = args.tf32 == "on"
    print(f"[profile] GPU: {torch.cuda.get_device_name(0)}  amp={args.amp}  compile={args.compile}  attn={args.attn}  "
          f"loader_workers={args.loader_workers}  "
          f"tf32_matmul={torch.backends.cuda.matmul.allow_tf32}  "
          f"tf32_cudnn={torch.backends.cudnn.allow_tf32}  torch={torch.__version__}", flush=True)

    tb = load_train_baseline()
    from src.training import trainer  # the module object train_baseline uses

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import attention_patch
    attention_patch.install(args.attn)

    tb.CHECKPOINT_DIR = SCRATCH / "checkpoints"
    tb._RESULTS_DIR = SCRATCH / "results"
    trainer.AUDIT_DIR = SCRATCH / "leakage_audit"

    install_loader(trainer, args.loader_workers)

    epoch = {"n": 0}

    # Forward: NVTX range via module hooks on the top-level model.
    def add_forward_ranges(model: torch.nn.Module) -> None:
        def pre(mod, inputs):
            nvtx.range_push("forward" if mod.training else "eval_forward")

        def post(mod, inputs, output):
            nvtx.range_pop()

        model.register_forward_pre_hook(pre)
        model.register_forward_hook(post)

    # Backward: the trainer calls loss.backward().
    original_backward = torch.Tensor.backward

    def backward_with_range(self, *a, **kw):
        nvtx.range_push("backward")
        try:
            return original_backward(self, *a, **kw)
        finally:
            nvtx.range_pop()

    torch.Tensor.backward = backward_with_range

    # Optimizer step: global hooks (they must return None).
    from torch.optim.optimizer import (
        register_optimizer_step_post_hook,
        register_optimizer_step_pre_hook,
    )

    def step_pre(opt, a, kw):
        nvtx.range_push("optimizer_step")

    def step_post(opt, a, kw):
        nvtx.range_pop()

    register_optimizer_step_pre_hook(step_pre)
    register_optimizer_step_post_hook(step_post)

    # Phases: the trainer calls these through its module globals.
    def is_validation(a, kw) -> bool:
        # voted_evaluate(model, loader, windowed, base_ds, device, criterion=None):
        # validation passes a criterion, the test pass does not.
        return (kw.get("criterion") if "criterion" in kw else (a[5] if len(a) > 5 else None)) is not None

    def wrap(name: str, label_fn):
        original = getattr(trainer, name)

        @functools.wraps(original)
        def wrapped(*a, **kw):
            nvtx.range_push(label_fn(a, kw))
            try:
                return original(*a, **kw)
            finally:
                torch.cuda.synchronize()  # close the range when the GPU work is done
                nvtx.range_pop()
                after_phase(name, a, kw)

        setattr(trainer, name, wrapped)

    def after_phase(name: str, a: tuple, kw: dict) -> None:
        is_val = name == "voted_evaluate" and is_validation(a, kw)
        if name == "train_epoch" and epoch["n"] == 1:
            print_memory("after epoch 1 training")
        if is_val and epoch["n"] == 1:
            print_memory("after epoch 1 validation")
        if is_val and args.capture_epoch and epoch["n"] == args.capture_epoch:
            torch.cuda.cudart().cudaProfilerStop()
            print(f"[profile] capture stopped after epoch {epoch['n']} validation", flush=True)

    def epoch_label(a, kw):
        epoch["n"] += 1
        if args.capture_epoch and epoch["n"] == args.capture_epoch:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            print(f"[profile] capture started at epoch {epoch['n']}", flush=True)
        return f"train_epoch {epoch['n']}"

    if args.amp != "none":
        install_amp(trainer, epoch, torch.float16 if args.amp == "fp16" else torch.bfloat16)

    wrap("train_epoch", epoch_label)
    wrap("voted_evaluate",
         lambda a, kw: "validation" if is_validation(a, kw) else "sealed_test_eval")
    wrap("majority_vote_accuracy", lambda a, kw: "final_test")

    original_run_training = tb.run_training

    def run_training_with_hooks(train_ds, val_ds, test_ds, model, *a, **kw):
        add_forward_ranges(model)
        if args.compile != "none":
            # Forward only: keeps state_dict keys and the NVTX hooks outside the graph.
            model.forward = torch.compile(model.forward, mode=args.compile, dynamic=False)
            print(f"[profile] torch.compile mode={args.compile} dynamic=False", flush=True)
        torch.cuda.reset_peak_memory_stats()
        return original_run_training(train_ds, val_ds, test_ds, model, *a, **kw)

    tb.run_training = run_training_with_hooks

    sys.argv = ["train_baseline.py", *trainer_args]
    tb.main()
    print_memory("end of run")


if __name__ == "__main__":
    main()

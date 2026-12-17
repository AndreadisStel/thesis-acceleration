"""Run the thesis trainer with NVTX ranges, without editing the thesis repo.

NVTX ("NVIDIA Tools Extension") ranges are named time spans that our code
marks on the timeline. Nsight Systems shows them above the GPU kernels, so
we can see which kernels belong to forward, backward, the optimizer step or
validation. When no profiler is attached they cost almost nothing.

How it works: we import scripts/train_baseline.py as a normal module, swap a
few of its functions for wrapped versions ("monkey-patching"), and then call
its main() with the usual command-line arguments. Nothing in the thesis repo
is changed on disk.

Usage (run from inside the thesis repo, so its relative paths work):

  cd ~/projects/eeg-mi-thesis-code
  uv run python ~/projects/thesis-acceleration/tools/profile_thesis.py \
      [--capture-epoch 2] -- \
      --config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 \
      --batch-size 64 --epochs 2 --tracking none

With --capture-epoch N the script calls cudaProfilerStart() at the start of
epoch N and cudaProfilerStop() after that epoch's evaluation. Run nsys with
`--capture-range=cudaProfilerApi` and it records exactly that one epoch:
steady state, after warm-up, including validation.
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import sys
from pathlib import Path

import torch
from torch.cuda import nvtx

# Where the throwaway outputs of a profiling run go (checkpoint, audit CSV,
# results CSV), so they never mix with real thesis results.
SCRATCH = Path(__file__).resolve().parent.parent / "runs"


def gib(n_bytes: int) -> str:
    return f"{n_bytes / 2**30:.2f} GiB"


def print_memory(label: str) -> None:
    """Peak memory PyTorch used so far.

    allocated = bytes held by live tensors (the real need).
    reserved  = bytes PyTorch's caching allocator took from the driver;
                nvidia-smi shows roughly this plus the CUDA context (~300 MB).
    """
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
    spec.loader.exec_module(module)  # runs the imports, not main()
    return module


def install_amp(trainer, epoch: dict, dtype: torch.dtype) -> None:
    """Swap in a mixed-precision training epoch and autocast evaluation.

    dtype=torch.float16 uses a GradScaler (below). dtype=torch.bfloat16 does
    not need one: BF16 has the same exponent range as FP32, so small
    gradients do not underflow; it only has fewer digits of precision.

    Mixed precision: matmuls, convolutions and attention run in FP16 inside
    torch.autocast; softmax, LayerNorm, sums and the loss stay in FP32 (autocast
    decides per operation). Weights and AdamW state stay FP32. The GradScaler
    multiplies the loss by a scale factor before backward so small gradients do
    not underflow to zero in FP16, divides the gradients back before the step,
    and skips the step (and halves the scale) if any gradient is inf/NaN.
    """
    # enabled=False turns every scaler call into a pass-through (for BF16).
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    stats = {"skipped": 0}

    def train_epoch_amp(model, loader, optimizer, criterion, device, micro_batch=0):
        # Same logic as src/training/trainer.py:train_epoch (no micro-batch path).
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
            if scaler.is_enabled() and scaler.get_scale() < scale_before:  # inf/NaN found: step skipped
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--capture-epoch", type=int, default=0,
                    help="epoch to record with cudaProfilerStart/Stop (0 = off)")
    ap.add_argument("--amp", choices=["none", "fp16", "bf16"], default="none",
                    help="fp16: autocast + GradScaler; bf16: autocast only "
                         "(needs Ampere or newer). The thesis default is FP32.")
    ap.add_argument("--tf32", choices=["default", "on", "off"], default="default",
                    help="TF32 for FP32 matmuls and convolutions (Ampere+ only). "
                         "default = PyTorch's defaults (matmul off, cuDNN on), "
                         "as in the thesis runs")
    ap.add_argument("trainer_args", nargs=argparse.REMAINDER,
                    help="arguments for train_baseline.py, after --")
    args = ap.parse_args()
    trainer_args = [a for a in args.trainer_args if a != "--"]

    # TF32: on Ampere and newer, Tensor Cores can run FP32 matmuls and
    # convolutions with a 10-bit mantissa (like FP16) but FP32's range.
    # PyTorch's defaults: off for matmuls, on for cuDNN convolutions.
    # "default" leaves them as they are; "on"/"off" sets both. No effect on
    # GPUs older than Ampere (the GTX 1660 has no TF32).
    if args.tf32 != "default":
        torch.backends.cuda.matmul.allow_tf32 = args.tf32 == "on"
        torch.backends.cudnn.allow_tf32 = args.tf32 == "on"
    print(f"[profile] GPU: {torch.cuda.get_device_name(0)}  amp={args.amp}  "
          f"tf32_matmul={torch.backends.cuda.matmul.allow_tf32}  "
          f"tf32_cudnn={torch.backends.cudnn.allow_tf32}  torch={torch.__version__}", flush=True)

    tb = load_train_baseline()
    from src.training import trainer  # same module object train_baseline uses

    # 1. Keep profiling outputs out of the thesis outputs/ and results/.
    tb.CHECKPOINT_DIR = SCRATCH / "checkpoints"
    tb._RESULTS_DIR = SCRATCH / "results"
    trainer.AUDIT_DIR = SCRATCH / "leakage_audit"

    epoch = {"n": 0}  # current epoch, shared by the wrappers below

    # 2. Forward pass: a pre-hook opens the range, a post-hook closes it.
    #    Registered on the top-level model only, once run_training receives it.
    def add_forward_ranges(model: torch.nn.Module) -> None:
        def pre(mod, inputs):
            nvtx.range_push("forward" if mod.training else "eval_forward")

        def post(mod, inputs, output):
            nvtx.range_pop()

        model.register_forward_pre_hook(pre)
        model.register_forward_hook(post)

    # 3. Backward pass: wrap Tensor.backward (the trainer calls loss.backward()).
    original_backward = torch.Tensor.backward

    def backward_with_range(self, *a, **kw):
        nvtx.range_push("backward")
        try:
            return original_backward(self, *a, **kw)
        finally:
            nvtx.range_pop()

    torch.Tensor.backward = backward_with_range

    # 4. Optimizer step: PyTorch has global hooks that run around every
    #    optimizer.step() call.
    from torch.optim.optimizer import (
        register_optimizer_step_post_hook,
        register_optimizer_step_pre_hook,
    )
    #    The hooks must return None (a return value would replace the
    #    step's arguments), so they are plain functions, not lambdas.
    def step_pre(opt, a, kw):
        nvtx.range_push("optimizer_step")

    def step_post(opt, a, kw):
        nvtx.range_pop()

    register_optimizer_step_pre_hook(step_pre)
    register_optimizer_step_post_hook(step_post)

    # 5. Whole phases: one range per training epoch, per validation pass and
    #    per (sealed) test pass. The trainer calls these through its own module
    #    globals, so replacing trainer.<name> is enough.
    def is_validation(a, kw) -> bool:
        # voted_evaluate(model, loader, windowed, base_ds, device, criterion=None):
        # validation passes a criterion (6th argument), the sealed test pass does not.
        return (kw.get("criterion") if "criterion" in kw else (a[5] if len(a) > 5 else None)) is not None

    def wrap(name: str, label_fn):
        original = getattr(trainer, name)

        @functools.wraps(original)
        def wrapped(*a, **kw):
            nvtx.range_push(label_fn(a, kw))
            try:
                return original(*a, **kw)
            finally:
                torch.cuda.synchronize()  # let the GPU finish inside the range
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
            # Stop after validation. The sealed test pass that follows is
            # also left out of the capture on purpose: it is the same
            # kernels as validation.
            torch.cuda.cudart().cudaProfilerStop()
            print(f"[profile] capture stopped after epoch {epoch['n']} validation", flush=True)

    def epoch_label(a, kw):
        epoch["n"] += 1
        if args.capture_epoch and epoch["n"] == args.capture_epoch:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            print(f"[profile] capture started at epoch {epoch['n']}", flush=True)
        return f"train_epoch {epoch['n']}"

    # 5b. Optional mixed precision (--amp fp16/bf16). Replaces trainer.train_epoch
    #     with a copy that runs forward + loss under autocast and uses a
    #     GradScaler for backward and the optimizer step. Evaluation also runs
    #     under autocast. Without --amp nothing here is used, so the FP32 path
    #     is the thesis code unchanged.
    if args.amp != "none":
        install_amp(trainer, epoch, torch.float16 if args.amp == "fp16" else torch.bfloat16)

    wrap("train_epoch", epoch_label)
    wrap("voted_evaluate",
         lambda a, kw: "validation" if is_validation(a, kw) else "sealed_test_eval")
    wrap("majority_vote_accuracy", lambda a, kw: "final_test")

    # 6. Hook the model when run_training receives it.
    original_run_training = tb.run_training

    def run_training_with_hooks(train_ds, val_ds, test_ds, model, *a, **kw):
        add_forward_ranges(model)
        torch.cuda.reset_peak_memory_stats()
        return original_run_training(train_ds, val_ds, test_ds, model, *a, **kw)

    tb.run_training = run_training_with_hooks

    sys.argv = ["train_baseline.py", *trainer_args]
    tb.main()
    print_memory("end of run")


if __name__ == "__main__":
    main()

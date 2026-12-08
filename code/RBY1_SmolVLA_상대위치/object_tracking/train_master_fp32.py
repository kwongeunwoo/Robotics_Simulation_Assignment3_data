import os
"""Apply Minjun's fp32-master AdamW to the unchanged LeRobot training entry point.

The constructor and update rule follow 팀원공유/code/train_eye.py's
AdamWMasterFP32. Master values are also checkpointed here for exact recovery.
Run --check for a CPU-only update and LeRobot checkpoint round-trip check.
"""

from dataclasses import asdict
from functools import wraps
from pathlib import Path
import runpy
import sys
import tempfile

import torch


class AdamWMasterFP32(torch.optim.AdamW):
    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self._pairs = []
        for group in self.param_groups:
            parameters = []
            for parameter in group["params"]:
                if parameter.requires_grad and parameter.dtype in (torch.bfloat16, torch.float16):
                    master = parameter.detach().clone().float().requires_grad_(True)
                    self._pairs.append((parameter, master))
                    parameters.append(master)
                else:
                    parameters.append(parameter)
            group["params"] = parameters
        print(f"MASTER_FP32 tensors={len(self._pairs)} parameters="
              f"{sum(master.numel() for _, master in self._pairs):,}", flush=True)

    @torch.no_grad()
    def step(self, closure=None):
        for parameter, master in self._pairs:
            master.grad = None if parameter.grad is None else parameter.grad.float()
            parameter.grad = None
        loss = super().step(closure)
        for parameter, master in self._pairs:
            parameter.copy_(master)
        return loss

    def state_dict(self):
        saved = super().state_dict()
        saved["state"] = {key: dict(value) for key, value in saved["state"].items()}
        masters = {id(master) for _, master in self._pairs}
        for group, stored in zip(self.param_groups, saved["param_groups"], strict=True):
            for parameter, index in zip(group["params"], stored["params"], strict=True):
                if id(parameter) in masters and index in saved["state"]:
                    saved["state"][index]["fp32_master"] = parameter.detach()
        return saved

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for parameter, master in self._pairs:
            state = self.state[master]
            if state:
                value = state.pop("fp32_master", None)
                if value is None:
                    raise ValueError("This fp32 experiment needs a checkpoint containing fp32 master values.")
                master.copy_(value)
            parameter.copy_(master)


def build(self, params):
    settings = asdict(self)
    settings.pop("grad_clip_norm")
    return AdamWMasterFP32(params, **settings)


def checkpoint_training_forward():
    """Recompute training activations, preserving the batch and random-number stream."""
    from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching
    from torch.utils.checkpoint import checkpoint

    original = VLAFlowMatching.forward

    @wraps(original)
    def forward(self, *args, **kwargs):
        if self.training and torch.is_grad_enabled():
            return checkpoint(original, self, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)
        return original(self, *args, **kwargs)

    VLAFlowMatching.forward = forward
    print("ACTIVATION_CHECKPOINTING full training forward; same batch16 and preserved RNG", flush=True)


def check():
    from lerobot.optim.optimizers import load_optimizer_state, save_optimizer_state

    torch.set_num_threads(1)

    def parameters():
        return [torch.nn.Parameter(torch.ones(2, dtype=dtype))
                for dtype in (torch.bfloat16, torch.float32)]

    def advance(optimizer, values, count):
        for _ in range(count):
            for value in values:
                value.grad = torch.ones_like(value)
            optimizer.step()
            optimizer.zero_grad()

    values = parameters()
    optimizer = AdamWMasterFP32(values, lr=.001, weight_decay=0)
    advance(optimizer, values, 4)
    with tempfile.TemporaryDirectory(prefix="rby-fp32-check-") as directory:
        save_optimizer_state(optimizer, Path(directory))
        restored_values = [torch.nn.Parameter(value.detach().clone()) for value in values]
        restored = AdamWMasterFP32(restored_values, lr=.001, weight_decay=0)
        restored = load_optimizer_state(restored, Path(directory))
    advance(optimizer, values, 4)
    advance(restored, restored_values, 4)
    for value, resumed in zip(values, restored_values, strict=True):
        torch.testing.assert_close(value, resumed, atol=0, rtol=0)
    for (_, master), (_, resumed) in zip(optimizer._pairs, restored._pairs, strict=True):
        torch.testing.assert_close(master, resumed, atol=0, rtol=0)
        for name in ("exp_avg", "exp_avg_sq", "step"):
            torch.testing.assert_close(optimizer.state[master][name], restored.state[resumed][name], atol=0, rtol=0)
    plain = parameters()[:1]
    advance(torch.optim.AdamW(plain, lr=.001, weight_decay=0), plain, 8)
    assert torch.all(plain[0] == 1) and torch.all(values[0] < 1)
    assert len(optimizer._pairs) == 1  # Existing fp32 parameters keep the normal AdamW path.
    assert all(value.grad is None for value in values)
    print("PASS: small updates retained, existing fp32 path preserved, exact LeRobot checkpoint recovery; CPU only.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    else:
        from lerobot.optim import optimizers

        optimizers.AdamWConfig.build = build
        checkpoint_training_forward()
        project = Path(os.environ.get("RBY1_TRANSFER_ROOT", Path.home() / "lightwheel_rby1_transfer"))
        runpy.run_path(str(project / "vla_lab/scripts/train_smolvla.py"), run_name="__main__")

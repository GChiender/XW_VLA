"""In-process LeRobot or a separate local Python interpreter over binary stdin/stdout.

The simulator is the only caller. Packets contain current images, joint readings,
instruction and sampled noise. No file, network or robot actions are returned.
"""

from contextlib import redirect_stdout
from io import BytesIO
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import time

import numpy as np
import torch

from evidence.fold_data import SIDES, NAMES, source


def request(state, rgb, tasks, seeds):
    batch = len(state)
    if (
        not 1 <= batch <= 32
        or state.shape != (batch, 16)
        or state.dtype != np.float32
        or not np.isfinite(state).all()
        or rgb.ndim != 5
        or rgb.shape[:2] != (batch, 2)
        or rgb.shape[-1] != 3
        or rgb.dtype != np.uint8
        or min(rgb.shape[2:4]) < 32
        or max(rgb.shape[2:4]) > 640
        or len(tasks) != batch
        or len(seeds) != batch
        or not all(isinstance(s, str) and len(s) <= 256 for s in tasks)
    ):
        raise ValueError("expected one pair of views, instruction and seed per OpenArm state")
    noise = torch.stack(
        [torch.randn((50, 32), generator=torch.Generator().manual_seed(int(s))) for s in seeds]
    )
    return dict(state=state, rgb=rgb, tasks=np.asarray(tasks), noise=noise.numpy())


def verify_import(weights, loaded):
    # Mirror only LeRobot's legacy SigLIP key rename, then compare every tensor.
    mapped = {k.replace("vision_tower.vision_model.", "vision_tower."): v for k, v in weights.items()}
    if len(mapped) != len(weights) or mapped.keys() != loaded.keys():
        raise ValueError("non-bijective mapping between checkpoint and loaded model")
    for name, t in mapped.items():
        if loaded[name].dtype != t.dtype or not torch.equal(loaded[name], t):
            raise ValueError(f"tensor changed on import: {name} {t.dtype} vs {loaded[name].dtype}")


class HandUMI:
    def __init__(self, root):
        from safetensors.torch import load_file
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy, PI05Config
        from lerobot.policies.factory import make_pre_post_processors
        import transformers
        from importlib.metadata import version

        if version("lerobot") != "0.7.1" or transformers.__version__ != "5.22.2":
            raise RuntimeError("unexpected frozen inference backend version")
        if "RTX 4090" not in torch.cuda.get_device_name(0):
            raise RuntimeError("this benchmark requires RTX 4090 on cuda:0")
        path = source(root, "policy")
        cfg = PI05Config.from_pretrained(path, local_files_only=True)
        if (
            cfg.action_feature_names != NAMES
            or cfg.chunk_size != 50
            or cfg.n_action_steps != 25
            or cfg.use_relative_actions
            or cfg.num_inference_steps != 10
            or list(cfg.image_features) != ["observation.images." + s for s in SIDES]
        ):
            raise ValueError("unexpected policy schema, calibration or ordering")
        cfg.gradient_checkpointing = False
        cfg.device = "cpu"
        from transformers.initialization import no_init_weights

        with no_init_weights():
            self.model = PI05Policy(cfg)
        weights = load_file(path / "model.safetensors", device="cpu")
        self.model.load_state_dict(weights, strict=True)
        loaded = self.model.state_dict()
        verify_import(weights, loaded)
        if len(weights) != 813:
            raise ValueError("weights changed on import")
        del weights, loaded
        cfg.device = "cuda"
        self.model.to("cuda").eval()
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=path)
        self.meta = dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            lerobot=version("lerobot"),
            transformers=transformers.__version__,
            device=torch.cuda.get_device_name(0),
            weights=813,
            chunk=50,
        )

    @torch.inference_mode()
    def predict(self, state, rgb, tasks, noise):
        batch = {"task": tasks.tolist(), "observation.state": torch.from_numpy(state)}
        for n, s in enumerate(SIDES):
            batch["observation.images." + s] = (
                torch.from_numpy(rgb[:, n]).permute(0, 3, 1, 2).contiguous().float() / 255
            )
        batch = self.pre(batch)
        z = torch.from_numpy(noise).cuda()
        torch.cuda.synchronize()
        start = time.perf_counter()
        y = self.model.predict_action_chunk(batch, noise=z)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1e3
        decoded = self.post(y).detach().cpu().float().numpy()
        if decoded.shape != (len(tasks), 50, 16) or not np.isfinite(decoded).all():
            raise ValueError("invalid sampled command")
        return dict(
            actions=decoded,
            ms=ms,
            peak_bytes=torch.cuda.max_memory_allocated(),
            tokens=batch["observation.language.tokens"].cpu().numpy(),
        )


def _send(pipe, packet):
    buf = BytesIO()
    np.savez(buf, **packet)
    data = buf.getvalue()
    pipe.write(struct.pack(">Q", len(data)))
    pipe.write(data)
    pipe.flush()


def _receive(pipe):
    size = pipe.read(8)
    if not size:
        return None
    (n,) = struct.unpack(">Q", size)
    if n > 80 * 1024**2:
        raise ValueError("invalid local packet size")
    payload = pipe.read(n)
    if len(payload) != n:
        raise EOFError("incomplete packet")
    with np.load(BytesIO(payload), allow_pickle=False) as content:
        return dict(content)


class Client:
    """One long-lived offline LeRobot process, with no shared package mutation."""

    def __init__(self, root):
        self.root = Path(root).resolve()

    def __enter__(self):
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONPATH=os.environ.get("LEROBOT_PATH", ""),
            PYTHONNOUSERSITE="1",
        )
        self.worker = subprocess.Popen(
            [os.environ["LEROBOT_PYTHON"], "-B", "-m", "evidence.fold_policy", str(self.root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        try:
            init = _receive(self.worker.stdout)
            if not init:
                raise RuntimeError("LeRobot failed to initialize")
            self.meta = {k: v.item() for k, v in init.items()}
        except BaseException:
            self.close()
            raise
        return self

    def predict(self, state, rgb, tasks, seeds):
        _send(self.worker.stdin, request(state, rgb, tasks, seeds))
        res = _receive(self.worker.stdout)
        if res is None:
            raise RuntimeError("policy failed, run incomplete")
        return res

    def close(self):
        self.worker.stdin.close()
        self.worker.stdout.close()
        try:
            self.worker.wait(15)
        except subprocess.TimeoutExpired:
            self.worker.terminate()
            self.worker.wait()

    def __exit__(self, *exc):
        self.close()


def serve():
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        policy = HandUMI(Path(sys.argv[1]))
        _send(out, policy.meta)
        while (packet := _receive(inp)) is not None:
            _send(out, policy.predict(**packet))


if __name__ == "__main__":
    serve()

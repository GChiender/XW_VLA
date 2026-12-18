"""Offline OpenArm V1 kinematics for HandUMI, never a device interface.

Numbers follow the joint tree in murobotics/handumi-towel-openarm-562-640
revision 3e3ba6d1ab3b3490e4a9ced946374e84797d9860, meta/calibrations.
CC BY 4.0. The estimated transform is specific to this dataset.
"""

import math
import torch


def _rotation(axis, angle):
    c, s = angle.cos(), angle.sin()
    o, z = torch.ones_like(c), torch.zeros_like(c)
    rows = ((o, z, z, z, c, -s, z, s, c), (c, z, s, z, o, z, -s, z, c), (c, -s, z, s, c, z, z, z, o))
    return torch.stack(rows[axis], -1).reshape(*angle.shape, 3, 3)


class FoldArm:
    """[..., 16] -> table-frame tips [..., 2, 3] and local-to-table rotations.

    Left seven radians + opening (metres), then right. No clipping in FK.
    Positive table y is away from the robot. The 0.186 m TCP is the URDF
    hand target, distinct from the distal link and a physical contact.
    """

    def _chain(self, state):
        if state.ndim < 1 or state.shape[-1] != 16 or not state.is_floating_point():
            raise ValueError("expected 16 floating point channels")
        q = state.reshape(*state.shape[:-1], 2, 8)
        sign = state.new_tensor([1.0, -1.0])
        tip = state.new_tensor([[-0.031, -0.306, 0.298], [0.031, -0.306, 0.298]])
        rot = _rotation(2, torch.full_like(sign, math.pi / 2)) @ _rotation(0, -sign * 1.5708)
        origins = [
            (0, 0, 0.0625),
            (-0.0301, 0, 0.060),
            (0.0301, 0, 0.06625),
            (0, 0.0315, 0.15375),
            (0, -0.0315, 0.0955),
            (0.0375, 0, 0.1205),
            (-0.0375, 0, 0),
        ]
        axes = (2, 0, 2, 1, 2, 0, 1)
        directions = (1, -1, 1, 1, 1, 1, -sign)
        points, screws = [], []
        for i, (xyz, axis, direction) in enumerate(zip(origins, axes, directions, strict=True)):
            tip = tip + (rot @ state.new_tensor(xyz))
            if i == 1:
                rot = rot @ _rotation(0, -sign * 1.57079632679)
            screws.append(
                rot[..., axis].expand_as(q[..., :3]) * (direction[..., None] if i == 6 else direction)
            )
            points.append(tip.expand_as(q[..., :3]))
            rot = rot @ _rotation(axis, q[..., i] * direction)
        return tip + 0.186 * rot[..., 2], rot, points, screws

    def forward(self, state):
        tip, rotation, _, _ = self._chain(state)
        return tip, rotation

    def bounds(self, ref):
        # radians for seven revolute joints, logical separation in metres
        low = [
            -3.490659,
            -3.3161253267948965,
            -1.570796,
            0.0,
            -1.570796,
            -0.785398,
            -1.570796,
            0.0,
            -1.396263,
            -0.17453267320510335,
            -1.570796,
            0.0,
            -1.570796,
            -0.785398,
            -1.570796,
            0.0,
        ]
        high = [
            1.396263,
            0.17453267320510335,
            1.570796,
            2.443461,
            1.570796,
            0.785398,
            1.570796,
            0.088,
            3.490659,
            3.3161253267948965,
            1.570796,
            2.443461,
            1.570796,
            0.785398,
            1.570796,
            0.088,
        ]
        return ref.new_tensor(low), ref.new_tensor(high)

    def execute(self, state, proposal):
        """Offline kinematic abstraction. No driver, torque or motor parameters."""
        if (
            state.shape != proposal.shape
            or not state.is_floating_point()
            or state.ndim != 2
            or state.shape[1] != 16
            or state.dtype != proposal.dtype
        ):
            raise ValueError("need matching floating [B,16] commands")
        lo, hi = self.bounds(state)
        if not (torch.isfinite(state).all() and (state >= lo).all() and (state <= hi).all()):
            raise ValueError("invalid starting state")
        invalid = ~torch.isfinite(proposal).all(-1)
        raw = torch.where(invalid[:, None], state, proposal)
        limited = raw.clamp(lo, hi)
        # Supplied URDF speed times 1/30 s, capped at replay.max_joint_delta.
        # Hand opening cap of 20 mm/frame is a simulation assumption.
        delta = state.new_tensor([0.35, 0.35, 5.445426 / 30, 5.445426 / 30, 0.35, 0.35, 0.35, 0.020] * 2)
        step = limited - state
        out = torch.where(step.abs() > delta, state + step.clamp(-delta, delta), limited).clamp(lo, hi)
        return out, dict(invalid=invalid, range=(limited != raw).any(-1), slew=(step.abs() > delta).any(-1))

    def inverse(self, reference, target, *, iterations=8, damping=0.025):
        """Damped position-only IK near a reference pose. Residuals can be nonzero.

        J_i = axis_i cross (TCP - joint origin_i). Width is not a joint in J.
        Null-space orientation and obstacle constraints are not solved here.
        """
        if (
            reference.shape[-1] != 16
            or target.shape != (*reference.shape[:-1], 2, 3)
            or reference.dtype != target.dtype
            or reference.device != target.device
            or not torch.isfinite(reference).all()
            or not torch.isfinite(target).all()
            or iterations < 1
            or damping <= 0
        ):
            raise ValueError("wrong IK state or target")
        lo, hi = self.bounds(reference)
        q = reference.clamp(lo, hi)
        identity = torch.eye(3, device=q.device, dtype=q.dtype)
        for _ in range(iterations):
            tip, _, origins, axes = self._chain(q)
            jt = torch.linalg.cross(torch.stack(axes, -2), tip[..., None, :] - torch.stack(origins, -2))
            normal = jt.transpose(-2, -1) @ jt + damping**2 * identity
            task, _ = torch.linalg.solve_ex(normal, (target - tip).unsqueeze(-1))
            delta = (jt @ task).squeeze(-1).clamp(-0.22, 0.22)
            q = (q + torch.nn.functional.pad(delta, (0, 1)).flatten(-2)).clamp(lo, hi)
        if not torch.isfinite(q).all():
            raise ValueError("nonfinite kinematic solution")
        return q

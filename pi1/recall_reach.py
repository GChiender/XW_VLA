"""Paired synthetic reach tests for a frozen two-colour policy."""

import torch

from . import data


def next_target(bits, goal):
    """Pick the missing colour from predicted [red, blue] presence, or -1 if full."""
    if (
        bits.dtype != torch.bool
        or goal.dtype != torch.long
        or goal.ndim != 1
        or bits.shape != (goal.numel(), 2)
    ):
        raise ValueError("expected bool bits[B,2] and long goal[B]")
    if ((goal < 0) | (goal > 1)).any():
        raise ValueError("priority must be red (0) or blue (1)")
    picked = bits.gather(1, goal[:, None]).squeeze(1)
    return (goal ^ picked.long()).masked_fill(bits.all(dim=1), -1)


@torch.no_grad()
def reach(model, bits, goal, *, seed=123, max_ticks=24, first_contact_only=False, precheck=None):
    """Run one CPU reach per predicted memory, rows i and i+N sharing the same scene.

    A touch means a post-step cursor sample within 0.18 of either colour. Only
    touching the requested target stops motion unless first_contact_only is set. -1 denotes no selection/contact.
    All simulation coordinates remain internal; no task labels go to predict().
    """
    target = next_target(bits, goal)
    n = len(goal) // 2
    if not n or not torch.equal(goal[:n], goal[n:]) or max_ticks < 1:
        raise ValueError("expected matching nonempty priority halves and a positive tick budget")

    first_task = torch.full_like(goal, -1)
    first_touch = torch.full_like(goal, -1)
    reached = torch.full_like(goal, -1)
    ticks = torch.zeros_like(goal)
    held = torch.zeros_like(goal)
    rerouted = torch.zeros_like(goal)
    model.eval()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        objects, state, _ = data.scene(n, "cpu")
        # Exclude starts already touching either target, before duplicating the scene.
        while (near := ((state[:, None] - objects).norm(dim=2) <= 0.18).any(dim=1)).any():
            state[near] = torch.rand_like(state[near]) * 1.9 - 0.95
        objects, state = objects.repeat(2, 1, 1), state.repeat(2, 1)

        past = []
        for tick in range(max_ticks):
            stopped = first_touch if first_contact_only else reached
            active = (target >= 0) & (stopped < 0)
            if not active.any():
                break
            frame = data.render(objects, state[:, None])
            if tick == 0:
                past = [frame] * 5
            images = torch.cat([*past, frame], 1)
            if tick % 8 == 0:
                past = past[1:] + [frame]
            # The old policy encodes colour as goal XOR phase. Here the
            # inferred occupancy alone supplies the equivalent phase bit.
            phase = goal[active] ^ target[active]
            obs = data.observe(images[active, :, None], state[active], goal[active], phase)
            noise = torch.randn(n, model.cfg.horizon, model.cfg.action_dim).repeat(2, 1, 1)
            out = model.predict(obs, noise=noise[active])
            if tick == 0:
                first_task[active] = out["task"]
            command = out["actions"][:, 0].clamp(-1, 1)
            if precheck is not None:
                approved = precheck(frame[active, 0], state[active], command, target[active])
                changed = (approved != command).any(1)
                moving = approved.abs().amax(1) > 0
                held[active] += (changed & ~moving).long()
                rerouted[active] += (changed & moving).long()
                command = approved
            state[active] = (state[active] + 0.5 * command).clamp(-1, 1)
            ticks += active.long()

            distance, colour = (state[:, None] - objects).norm(dim=2).min(dim=1)
            hit = active & (distance <= 0.18)
            first_touch = torch.where(hit & (first_touch < 0), colour, first_touch)
            reached = torch.where(hit & (colour == target), colour, reached)

    result = dict(target=target, first_task=first_task, first_touch=first_touch, reached=reached, ticks=ticks)
    if precheck is not None:
        result["held"] = held
        result["rerouted"] = rerouted
    return result

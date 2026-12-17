"""Offline packing simulator. Only the renderer and scorer can see physical counts."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .action_check import check_path, detour, peak_detour, verify_item
from .inventory import Inventory, choose
from .recall import centre_on_rim
from .recall_eval import paired_cases
from .recall_reach import reach


@dataclass(frozen=True)
class Method:
    counter: str = "confirmed"
    repair: bool = True
    precheck: str = "none"
    verify: bool = False


def transfer(actual, operation, touched, failed):
    """Apply a signed, physically possible action and return the visible colour or -1."""
    available = actual.gather(1, touched.clamp_min(0)[:, None]).squeeze(1) > 0
    moved = (touched >= 0) & ~failed & ((operation == 1) | ((operation == -1) & available))
    change = F.one_hot(touched.clamp_min(0), 2) * (moved * operation)[:, None]
    return actual + change, touched.masked_fill(~moved, -1)


def selector_bits(target):
    """Translate the chosen colour (including returns) into the frozen reach interface."""
    return target[:, None] != torch.arange(2)


def render_move(scene, colour, remove):
    # A failed attempt generates only the static lip. No event/colour labels
    # enter the counter. The first frame is shared with the preceding clip.
    frames = scene.clip(colour.clamp_min(0), reverse=remove)
    return torch.where((colour >= 0)[:, None, None, None, None], frames, frames[:, :1])


WAIT_TICKS = 6
SCENARIOS = ("ordinary", "slip", "miss_grasp", "duplicate", "miss_return", "quota", "hidden_slip")


@torch.no_grad()
def simulate(
    memory,
    policy,
    method,
    *,
    pairs,
    seed,
    scenario="ordinary",
    shift=0.0,
    align=False,
    budget=3,
    ideal=False,
    hand_view="normal",
    inventory=Inventory,
    post_camera=None,
    exit_camera=None,
):
    """Run paired trials; every attempted pick or return consumes one reach budget.

    Returns the physical scores alongside per-attempt traces, outside the controller.
    The hidden_slip negative control changes the world with no visual evidence.
    """
    guard = {"none": None, "wait": check_path, "detour": detour, "peak": peak_detour}[method.precheck]
    if scenario not in SCENARIOS or budget <= 0 or pairs < 1:
        raise ValueError("unsupported scenario or nonpositive budget")
    if exit_camera is not None and post_camera is not None:
        raise ValueError("choose one exit camera interface")
    if hand_view not in ("normal", "hidden", "swapped"):
        raise ValueError("unknown camera intervention")
    scene, first, goal, opening, tail = paired_cases(pairs, seed, shift)
    n = 2 * pairs
    tracker = inventory(memory, n, method.counter)
    original = F.one_hot(first, 2)
    actual = original.clone()
    quota = torch.ones_like(actual)
    if scenario == "quota":
        # Same instruction on both sides. Vary the colour that needs two copies.
        quota += F.one_hot(goal, 2)
    blank = tail[:, -1:].expand(-1, WAIT_TICKS, -1, -1, -1)

    def observe(frames):
        tracker.read(centre_on_rim(frames) if align else frames)

    observe(opening)
    if scenario in ("duplicate", "miss_return"):
        actual = actual + original
        observe(opening[:, 1:])
    observe(tail[:, 1:])
    observe(blank)
    done = torch.zeros(n, dtype=torch.bool)
    triggered = torch.zeros_like(done)
    traces = []
    start = dict(priority=goal, quota=quota, actual=actual, estimated=tracker.counts)
    for step in range(budget):
        op, target = choose(tracker.counts, quota, goal, repair=method.repair)
        done |= (op == 0) | tracker.blocked
        if done.all():
            break
        op = op.masked_fill(done, 0)
        target = target.masked_fill(done, -1)
        held = torch.zeros_like(target)
        rerouted = torch.zeros_like(target)
        if ideal:
            touch = target
            ticks = (op != 0).long()
        else:
            move = reach(
                policy,
                selector_bits(target),
                goal,
                seed=seed + 1 + step,
                first_contact_only=True,
                precheck=guard,
            )
            held = move.get("held", held)
            rerouted = move.get("rerouted", rerouted)
            touch = move["first_touch"]
            ticks = move["ticks"]
        # Simulator: attempt the item actually touched; no effect on a miss.
        failed = (
            ((op == 1) & (scenario == "miss_grasp") | (op == -1) & (scenario == "miss_return"))
            & (touch >= 0)
            & (step == 0)
        )
        if scenario == "miss_return":
            # A wrong touch on an empty colour would fail without our intervention.
            available = actual.gather(1, touch.clamp_min(0)[:, None]).squeeze(1) > 0
            failed &= available
        # The simulated hand camera shows the prospective item immediately
        # before crossing. Only its RGB and intended colour enter the verifier.
        proposed, item = transfer(actual, op, touch, failed)
        approved = op != 0
        if method.verify:
            view = render_move(scene, item, op == -1)[:, 2]
            if hand_view == "hidden":
                view = torch.zeros_like(view)
            elif hand_view == "swapped":
                view = view.flip(1)
            approved = verify_item(view, target)
        actual = torch.where(approved[:, None], proposed, actual)
        drawn = item.masked_fill(~approved, -1)
        observe(render_move(scene, drawn, op == -1)[:, 1:])
        slipped = (op == 1) & (drawn >= 0) & ~triggered & (scenario in ("slip", "hidden_slip"))
        exit_trace = {}
        if scenario in ("slip", "hidden_slip") or post_camera is not None or exit_camera is not None:
            slipped &= actual.gather(1, first[:, None]).squeeze(1) > 0
            actual = actual - original * slipped[:, None]
            visible = slipped & (scenario == "slip")
            if exit_camera is not None:
                # The renderer receives world state. The reader receives only RGB and packet timing.
                observation = exit_camera(scene, first, visible, ~done, step)
                exit_trace = {"exit_" + k: v for k, v in tracker.read_views(observation).items()}
            else:
                window = render_move(scene, first.masked_fill(~visible, -1), torch.ones_like(done))
                if post_camera is not None:
                    # A no-slip trial has exactly the same camera duration and intervention.
                    altered = post_camera(window, step)
                    window = torch.where(done[:, None, None, None, None], window, altered)
                observe(window[:, 1:])
        triggered |= slipped | failed
        observe(blank)
        traces.append(
            dict(
                operation=op,
                target=target,
                touched=touch,
                held_ticks=held,
                rerouted_ticks=rerouted,
                item=item,
                approved=approved,
                drawn=drawn,
                failed=failed,
                slipped=slipped,
                ticks=ticks,
                actual=actual,
                estimated=tracker.counts,
                **exit_trace,
            )
        )
    final_op, _ = choose(tracker.counts, quota, goal, repair=method.repair)
    stopped = ((final_op == 0) | done) & ~tracker.blocked
    exact = (actual == quota).all(1)
    scores = dict(
        success=stopped & exact,
        duplicate=(actual > quota).any(1),
        incomplete=(actual < quota).any(1),
        wrong_stop=stopped & ~exact,
        not_stopped=~stopped,
        triggered=triggered,
        recovered=triggered & stopped & exact,
        memory_exact=(tracker.counts == actual).all(1),
        conflict=tracker.conflict,
        rejected_updates=tracker.rejected,
    )
    if post_camera is not None or exit_camera is not None:
        scores["unresolved"] = tracker.blocked & ~tracker.conflict
    return start, traces, scores

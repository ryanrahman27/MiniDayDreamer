"""Calibrated approach objective and noise choice for the frozen RGB flow."""

import torch


def noise_menu(device="cpu"):
    """The same four-coordinate noise is repeated over a three-command chunk."""
    options = [(0, 0, 0, 0)]
    directions = [(1, 0), (0, 1), (-1, 0), (0, -1),
                  (0.71, 0.71), (-0.71, 0.71), (0.71, -0.71), (-0.71, -0.71)]
    for size in (1.4, 3.5, 6.0):
        options.extend((size*x, size*y, 0, 0) for x, y in directions)
        options.extend((0, 0, size*z, 0) for z in (-1, 1))
    for size in (2.8, 5.0):
        options.extend((size*x, size*y, size*z, 0)
                       for x, y in directions for z in (-0.70, 0.55))
    for jaw in (-10, -5, 5, 10):
        options.extend((0, 0, z, jaw) for z in (-2.8, 0, 2))
        options.extend((3*x, 3*y, -1.5, jaw) for x, y in directions[:4])
    return torch.tensor(options, device=device)


def geometry(position):
    """Horizontal separation, excess stack height, and soft seating score (mm)."""
    gap = position[:, :2].norm(dim=1)
    height = position[:, 2]
    seated = torch.sigmoid((10 - gap) / 2.2) * torch.sigmoid((7 - height.abs()) / 1.8)
    return gap, height, seated


@torch.no_grad()
def imagined_advantages(model, posterior, pose_history, candidate_chunks):
    """Score the first candidate chunk followed by five predicted nominal chunks.

    candidate_chunks has shape (starts, noise choices, 3 ticks, 4 commands).
    Choice zero is the frozen flow at zero noise. The calibrated recurrent model
    starts from an RGB posterior and three recent camera-derived pose estimates.
    Its step returns the hidden state, three predicted poses and the next nominal
    action chunk. Each candidate branches from exactly the same initial estimate.
    """
    starts, choices = candidate_chunks.shape[:2]
    nominal = candidate_chunks[:, 0]
    position = model.observed(posterior, pose_history, nominal).repeat_interleave(choices, 0)
    state = model.start(posterior, pose_history, nominal).repeat_interleave(choices, 0)
    nominal = nominal.repeat_interleave(choices, 0)
    opened = torch.zeros(len(position), dtype=torch.bool, device=position.device)
    totals = position.new_zeros(len(position), 3)
    weights = torch.zeros_like(totals)

    for chunk in range(6):
        commands = candidate_chunks.flatten(0, 1) if chunk == 0 else nominal
        state, path, nominal = model.step(state, position, nominal, commands)
        for tick in range(3):
            following = path[:, tick]
            gap, height, seated = geometry(following)
            old_gap, old_height, old_seated = geometry(position)
            motion = (following - position).norm(dim=1)
            jaw_open = commands[:, tick, 3] <= 0
            first_open = jaw_open & ~opened
            alignment_cost = torch.log1p((gap / 6).square())
            height_cost = torch.log1p(((height - 0.8) / 5).square())
            tracking = 1.2 * seated - 0.53 * alignment_cost - 0.32 * height_cost
            release = (2.75 * old_seated - 0.58 * torch.log1p((old_gap / 6).square())
                       - 0.48 * torch.log1p(((old_height - 0.8) / 5).square()) - 0.09 * motion)
            stable = (1.85 * seated - 0.27 * alignment_cost - 0.18 * height_cost
                      - 0.09 * motion - 0.65 * (~jaw_open))
            event_score = torch.where(first_open, release, torch.where(opened, stable, tracking))
            time_weight = torch.full_like(gap, 0.45 + 0.10 * (3 * chunk + tick))
            event_weight = 0.38 + 2.0 * first_open + 0.65 * opened
            weight = torch.stack((time_weight, event_weight, time_weight), dim=1)
            totals += weight * torch.stack((tracking, event_score, stable), dim=1)
            weights += weight
            opened = opened | jaw_open
            position = following

    values = (totals / weights.clamp_min(0.01)).reshape(starts, choices, 3)
    return values - values[:, :1]


def choose_approach_noise(position, candidate_chunks, original_values, calibrated_values):
    """Select the initial noise index for each eligible, pre-opening approach.

    Both value networks score the same candidate chunks. The caller applies the
    existing phase gate and budget. Index zero sends zero noise to the frozen flow.
    """
    gap = position[:, :2].norm(dim=1)
    weight = 0.72 * torch.sigmoid((gap - 7) / 2) + 0.10
    old = original_values - original_values[:, :1]
    new = calibrated_values - calibrated_values[:, :1]
    old_score = 0.20 * old[..., 0] + 0.80 * old[..., 1]
    new_score = 0.33 * new[..., 0] + 0.67 * new[..., 1]
    score = weight[:, None] * new_score + (1 - weight[:, None]) * old_score

    displacement = 25 * (candidate_chunks[..., :3] - candidate_chunks[:, :1, :, :3])
    near_nominal = ((displacement[..., :2].norm(dim=3).sum(dim=2) < 16)
                    & (displacement[..., 2].abs().sum(dim=2) < 10))
    opens = (candidate_chunks[..., 3] <= 0).any(dim=2)
    introduces_opening = opens & ~opens[:, :1]
    can_release = (gap < 10) & (position[:, 2].abs() < 7)
    eligible = near_nominal & (~introduces_opening | can_release[:, None])
    gain, choice = score.masked_fill(~eligible, -1e8).max(dim=1)
    return torch.where(gain > 0.12, choice, 0)

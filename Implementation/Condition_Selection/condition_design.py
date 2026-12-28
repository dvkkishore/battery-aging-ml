"""C04A. Compare new-condition designs under a common delayed acquisition ledger."""

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from Implementation.Condition_Selection.replicate_pools import FACTORS, PLANNED_DAYS, SEED


POLICIES = ("random", "fixed_maximin", "gpr_ivr")
SETUPS = 8
INITIAL_RUNS = 10
MAX_RUNS = 34
BATCH_SIZE = 4
REPORT_DELAYS = (0, 7)
NOISE = 0.05
LENGTHS = (0.45, 0.9, 1.8)
FOLDS = 4
REPETITIONS = 8


def geometry(settings):
    minimum = np.array([0, .33, .33, 2.5, 4.092])
    span = np.array([40, 1.34, .67, .749, .108])
    return (settings[FACTORS].to_numpy() - minimum) / span


def covariance(points, length):
    distance = np.sqrt(3) * cdist(points, points) / length
    return (1 + distance) * np.exp(-distance)


def factor(kernel, observed):
    return cho_factor(kernel[np.ix_(observed, observed)] + NOISE * np.eye(len(observed)), lower=True)


def posterior(kernel, observed, query):
    k = kernel[np.ix_(query, observed)]
    return kernel[np.ix_(query, query)] - k @ cho_solve(factor(kernel, observed), k.T)


def choose_kernel(points, observed, targets):
    scale = max(float(np.std(targets, ddof=1)), 1.0)
    centered = (targets - np.mean(targets)) / scale
    candidates = []
    for length in LENGTHS:
        kernel = covariance(points, length)
        fitted = factor(kernel, observed)
        likelihood_loss = (0.5 * centered @ cho_solve(fitted, centered)
                           + np.log(np.diag(fitted[0])).sum())
        candidates.append((likelihood_loss, length, kernel))
    _, length, kernel = min(candidates, key=lambda x: x[0])
    return kernel, length, scale


def maximin_order(points, candidates):
    coordinates = points[candidates]
    center = coordinates.mean(axis=0, keepdims=True)
    remaining = list(range(len(candidates)))
    chosen = [int(np.argmin(cdist(coordinates, center).ravel()))]
    remaining.remove(chosen[0])
    distances = cdist(coordinates, coordinates)
    while remaining:
        index = int(np.argmax(distances[np.ix_(remaining, chosen)].min(axis=1)))
        chosen.append(remaining.pop(index))
    return np.asarray(candidates)[chosen]


def choose_batch(policy, kernel, available_sites, acquisition_sites, priority, size):
    available = [int(i) for i in acquisition_sites if i not in available_sites]
    if policy != "gpr_ivr":
        return [(int(i), np.nan) for i in priority if i in available][:size]
    chosen = []
    positions = {site: pos for pos, site in enumerate(acquisition_sites)}
    for _ in range(size):
        conditioning = available_sites + [i for i, _ in chosen]
        cov = posterior(kernel, conditioning, acquisition_sites)
        loc = [positions[i] for i in available]
        gain = (cov[:, loc] ** 2).mean(axis=0) / (np.diag(cov)[loc] + NOISE)
        pos = int(np.argmax(gain))
        chosen.append((available.pop(pos), float(gain[pos])))
    return chosen


def compare_at(actions, day, kernel, scale, acquisition, held, target, info):
    released = [action for action in actions if action["release_day"] <= day + 1e-10]
    observed = [action["site"] for action in released]
    y = np.array([action["observed_retention_pp"] for action in released])
    if not observed:
        raise ValueError("The matched warm-up must finish before assessment")
    mean = y.mean()
    pred = mean + kernel[np.ix_(held, observed)] @ cho_solve(factor(kernel, observed), y - mean)
    variance = max(0.0, np.diag(posterior(kernel, observed, acquisition)).mean())
    error = pred - target
    stats = {
        **info, "committed_runs": len(actions), "committed_conditions": len({a["site"] for a in actions}),
        "released_runs": len(released), "released_conditions": len(set(observed)),
        "pending_runs": len(actions) - len(released), "assessment_day": day,
        "planned_channel_days": len(actions) * PLANNED_DAYS, "held_conditions": len(held),
        "mae_pp": np.abs(error).mean(), "rmse_pp": np.sqrt(np.square(error).mean()), "bias_pp": error.mean(),
        "latent_variance_pp2": variance * scale**2, "fraction_prior_variance_removed": 1 - variance,
    }
    return stats, pred


def run_policy(policy, kernel, scale, length, seed_info, names, sample, delays, targets,
               acquisition, held, order, random_order):
    lag = seed_info["report_delay_days"]
    actions, scores, predictions = [], [], []

    def launch(site, replicate, wave, day, active, pending, gain=np.nan):
        row = sample[site][replicate]
        actions.append({
            **seed_info, "policy": policy, "sequence": len(actions) + 1, "wave": wave,
            "site": site, "condition": names[site], "specimen": row.specimen, "launch_day": day,
            "release_day": day + delays[row.specimen] + lag, "label_delay_days": delays[row.specimen] + lag,
            "released_before_wave": active, "pending_before_commit": pending,
            "pending_including_this_commit": pending + 1,
            "planned_channel_days": PLANNED_DAYS, "kernel_length": length,
            "acquisition_gain_pp2": gain * scale**2, "observed_retention_pp": row.target_retention_pp,
        })

    def score(phase, day):
        info = {**seed_info, "policy": policy, "snapshot": phase, "kernel_length": length}
        stats, pred = compare_at(actions, day, kernel, scale, acquisition, held, targets, info)
        scores.append(stats)
        if phase == "completed_budget":
            predictions.extend({
                **info, "committed_runs": len(actions), "condition": names[site],
                "assessment_day": day, "reserved_mean_pp": truth, "prediction_pp": value,
            } for site, truth, value in zip(held, targets, pred))

    for site in order[:SETUPS]:
        launch(int(site), 0, 0, 0, 0, len(actions))
    for site in order[:2]:
        launch(int(site), 1, 0, 0, 0, len(actions))
    day = float(np.ceil(max(action["release_day"] for action in actions)))
    score("completed_budget", max(action["release_day"] for action in actions))
    while len(actions) < MAX_RUNS:
        pending = [a["release_day"] for a in actions if a["release_day"] > day]
        while len(pending) + BATCH_SIZE > 8:
            day = float(np.ceil(min(pending)))
            pending = [a["release_day"] for a in actions if a["release_day"] > day]
        active = len(actions) - len(pending)
        wave = (len(actions) - INITIAL_RUNS) // BATCH_SIZE + 1
        priority = random_order if policy == "random" else order
        # Committed sites include pending runs, with no pending outcomes passed to the design.
        used = [action["site"] for action in actions]
        for j, (site, gain) in enumerate(choose_batch(policy, kernel, used, acquisition, priority, BATCH_SIZE)):
            launch(site, 0, wave, day, active, len(pending) + j, gain)
        score("decision", day)
        score("completed_budget", max(action["release_day"] for action in actions))
        day += 14
    return actions, scores, predictions


def split_by_temperature(settings, rng):
    membership = np.empty(len(settings), dtype=int)
    offset = 0
    for indices in settings.groupby("nominal_temp_c", sort=True).indices.values():
        ids = rng.permutation(indices)
        membership[ids] = (offset + np.arange(len(ids))) % FOLDS
        offset += len(ids)
    return membership


def run(kit, out):
    full = kit.loc[kit.complete_triplicate].copy()
    settings = full.groupby("condition").first().sort_index()
    points = geometry(settings)
    names = settings.index.to_numpy()
    groups = {c: list(g.itertuples(index=False)) for c, g in full.groupby("condition")}
    durations = full.set_index("specimen").release_age_days.to_dict()
    truth = full.groupby("condition").target_retention_pp.mean().reindex(names).to_numpy()
    logs, scores, predictions, roles = [], [], [], []
    for repetition in range(REPETITIONS):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, repetition]))
        division = split_by_temperature(settings, rng)
        for fold in range(FOLDS):
            held, candidates = np.flatnonzero(division == fold), np.flatnonzero(division != fold)
            sample = {i: [groups[names[i]][j] for j in rng.permutation(3)] for i in range(len(names))}
            order = maximin_order(points, candidates)
            random_order = rng.permutation(candidates)
            initial = list(order[:SETUPS]) + list(order[:2])
            y0 = [sample[i][0].target_retention_pp for i in initial[:SETUPS]]
            y0.extend(sample[i][1].target_retention_pp for i in initial[SETUPS:])
            kernel, length, scale = choose_kernel(points, initial, y0)
            roles.extend({
                "replay": repetition, "holdout_fold": fold, "condition": names[site], "specimen": row.specimen,
                "pool_role": "reserved" if division[site] == fold else "acquisition",
                "specimen_draw_order": j, "initial_run": division[site] != fold and (
                    (j == 0 and site in order[:SETUPS]) or (j == 1 and site in order[:2])),
            } for site, items in sample.items() for j, row in enumerate(items))
            for delay in REPORT_DELAYS:
                context = {"replay": repetition, "holdout_fold": fold, "report_delay_days": delay}
                for policy in POLICIES:
                    a, b, c = run_policy(policy, kernel, scale, length, context, names, sample, durations,
                                         truth[held], candidates, held, order, random_order)
                    logs.extend(a)
                    scores.extend(b)
                    predictions.extend(c)
    for name, result in (("allocation_manifest", logs), ("pool_manifest", roles),
                         ("scores", scores), ("predictions", predictions)):
        pd.DataFrame(result).to_csv(out / f"f3_{name}.csv", index=False)

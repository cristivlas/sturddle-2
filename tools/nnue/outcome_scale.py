#!/usr/bin/env python3
import argparse
import json
import os

import h5py
import numpy as np

FEATURE_COUNT = 13
FILES_EFGH = np.uint64(0xF0F0F0F0F0F0F0F0)

KING_LABELS = ["QQ", "QK", "KQ", "KK"]  # white side / black side of the board
OUTCOME_SIDE_KEYS = ("outcome_scale_wtm", "outcome_scale_btm")  # per-side profile keys, as train_torch
Z95 = 1.96
RETRY_GROWTH = 2  # --strict: sample and --max-rows growth per retry
FIT_TOL = 1e-12  # Newton stop: relative step in beta
FIT_EPS = 10  # but no tighter than this many eps of the input dtype (float32 bottoms out near 1e-7)


def popcount(bb):
    bb = bb.astype(np.uint64)
    bb = bb - ((bb >> np.uint64(1)) & np.uint64(0x5555555555555555))
    bb = (bb & np.uint64(0x3333333333333333)) + ((bb >> np.uint64(2)) & np.uint64(0x3333333333333333))
    bb = (bb + (bb >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((bb * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)


def bucket_ids(x):
    """x: (batch, 13) uint64. Columns: 0=black king, 1=white king, 2/3=pawns."""
    pawns = popcount(x[:, 2]) + popcount(x[:, 3])
    pawn_id = np.where(pawns <= 4, 0, np.minimum((pawns - 1) // 4, 3))

    wk_right = (x[:, 1] & FILES_EFGH) != 0
    bk_right = (x[:, 0] & FILES_EFGH) != 0
    king_id = wk_right.astype(np.int64) * 2 + bk_right.astype(np.int64)

    return pawn_id * 4 + king_id


def load_ratios(path):
    """Per-bucket eval-scale ratios from a sidecar, or None if it carries no ratios
    (e.g. an outcome_scale-only sidecar this tool wrote). A ratio-less sidecar must
    not shadow the container's ratios."""
    with open(path) as f:
        profile = json.load(f)
    ratios = profile.get("ratios") if isinstance(profile, dict) else profile
    if ratios is None:
        return None
    ratios = np.asarray(ratios, dtype=np.float32)
    assert ratios.shape == (16,) and np.all(ratios > 0.0), f"{path}: expected 16 positive ratios"
    return ratios


def load_engine(path):
    with open(path) as f:
        profile = json.load(f)
    return profile.get("engine") if isinstance(profile, dict) else None


def find_sidecar(path, alt_dir):
    if alt_dir:
        alt = os.path.join(alt_dir, os.path.basename(path) + ".profile.json")
        if os.path.exists(alt):
            return alt
    return path + ".profile.json"


def member_profile_table(data, filepath, alt_dir):
    """Member start rows, ratios (members x 16), member paths, and the engine behind each member's ratios.
    Sidecars resolve as in the trainers: the member's own, else the container's, else all ones. One level."""
    if data.is_virtual:
        # HDF5 resolves relative member paths against the container's directory
        base = os.path.dirname(os.path.abspath(filepath))
        members = sorted((vs.vspace.get_select_bounds()[0][0], vs.file_name) for vs in data.virtual_sources())
        members = [
            (start, filepath if path == "." else (path if os.path.isabs(path) else os.path.join(base, path)))
            for start, path in members
        ]
    else:
        members = [(0, filepath)]
    assert members[0][0] == 0, "first member must start at row 0"

    default, default_engine = np.ones(16, dtype=np.float32), None
    own_sidecar = find_sidecar(filepath, alt_dir)
    if os.path.exists(own_sidecar):
        container = load_ratios(own_sidecar)
        if container is not None:
            default, default_engine = container, load_engine(own_sidecar)

    cache = {}
    owners = {own_sidecar: filepath}
    matched = 0
    profiles, engines = [], []
    for _, path in members:
        sidecar = find_sidecar(path, alt_dir)
        if owners.setdefault(sidecar, path) != path:
            raise ValueError(f"{sidecar}: ambiguous, matches {owners[sidecar]} and {path}")
        if sidecar not in cache:
            own = load_ratios(sidecar) if (path != filepath and os.path.exists(sidecar)) else None
            # A member sidecar without ratios (e.g. an outcome_scale-only file this tool wrote)
            # must NOT shadow the container ratios used for scale normalization.
            if own is not None:
                cache[sidecar] = (own, load_engine(sidecar))
                matched += 1
            else:
                cache[sidecar] = (default, default_engine)
        profiles.append(cache[sidecar][0])
        engines.append(cache[sidecar][1])
    print(f"{filepath}: {len(members)} member(s), {matched} with own profile")
    return np.array([m[0] for m in members], dtype=np.int64), np.stack(profiles), [m[1] for m in members], engines


def fit_scale(cp, y, beta=1.0 / 400.0):
    """Newton's method on beta = 1/S; the 1-D logistic BCE is convex in beta."""
    tol = max(FIT_TOL, FIT_EPS * np.finfo(np.result_type(cp, y, np.float32)).eps)
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-np.clip(beta * cp, -30.0, 30.0)))
        grad = np.dot(p - y, cp)
        hess = np.dot(p * (1.0 - p), cp * cp)
        if hess <= 0.0:
            return float("nan")
        step = grad / hess
        beta -= step
        if abs(step) < tol * max(abs(beta), 1e-12):
            break
    # beta <= 0 (curve inverts) or a non-positive/absurd S means the fit didn't converge.
    if beta <= 0.0:
        return float("nan")
    s = 1.0 / beta
    return s if 1.0 <= s <= 100000.0 else float("nan")


def fit_ci(cp, y, cluster):
    """(S, 95% CI half-width of S), the CI clustered by read batch since a batch shares games."""
    s = fit_scale(cp, y)
    if not np.isfinite(s):
        return s, float("nan")
    beta = 1.0 / s
    p = 1.0 / (1.0 + np.exp(-np.clip(beta * cp, -30.0, 30.0)))
    hess = np.dot(p * (1.0 - p), cp * cp)
    ids, inverse = np.unique(cluster, return_inverse=True)
    if len(ids) < 2:
        return s, float("nan")
    g = np.bincount(inverse, weights=(p - y) * cp)
    var = np.sum(g * g) * len(ids) / (len(ids) - 1)  # small-cluster correction
    return s, Z95 * np.sqrt(var) / hess / beta**2


def fit_columns(cp, y, cluster, sels):
    """S and CI% table columns, one pair per row selection."""
    cols = ""
    for sel in sels:
        sb, ci = fit_ci(cp[sel], y[sel], cluster[sel])
        cols += f" {sb:>7.1f} {100.0 * ci / sb:>5.1f}"
    return cols


def strict_fits(cp, y, cluster, member_ids, buckets, wtm, num_members, max_ci):
    """Per member {profile key: S per bucket}, and the fits wider than max_ci * S."""
    keys = ("outcome_scale",) + OUTCOME_SIDE_KEYS
    fits, loose = [], []
    for m in range(num_members):
        fits.append({k: [] for k in keys})
        for b in range(16):
            sel = (member_ids == m) & (buckets == b)
            for k, ssel in zip(keys, (sel, sel & wtm, sel & ~wtm)):
                sb, ci = fit_ci(cp[ssel], y[ssel], cluster[ssel])
                fits[m][k].append(round(float(sb), 1))
                if not ci <= max_ci * sb:
                    loose.append((m, b, k, int(ssel.sum()), sb, ci))
    return fits, loose


def read_rows(args):
    """Sampled rows of args.input with ratios applied, member info, and whether --max-rows thinned them."""
    cp_parts, y_parts, bucket_parts, member_parts, stm_parts, cluster_parts = [], [], [], [], [], []
    member_paths = []
    for path in args.input:
        with h5py.File(path, "r") as hf:
            data = hf["data"]
            if args.raw:
                member_starts = np.zeros(1, dtype=np.int64)
                member_profiles = np.ones((1, 16), dtype=np.float32)
                member_paths, member_engines = [path], [None]
            else:
                member_starts, member_profiles, member_paths, member_engines = member_profile_table(
                    data, path, args.alt_profile_dir
                )
            num_batches = max(1, len(data) // args.batch_size)
            indices = np.arange(num_batches)
            if args.sample:
                k = max(1, int(num_batches * args.sample))
                indices = np.random.choice(num_batches, k, replace=False)
                indices.sort()  # sequential reads are faster in h5
            print(f"{path}: {len(data):,} rows, using {len(indices)} of {num_batches} batches of {args.batch_size}")
            for n, i in enumerate(indices):
                start = i * args.batch_size
                block = data[start : start + args.batch_size, : FEATURE_COUNT + 2]
                cp = block[:, FEATURE_COUNT].astype(np.int64)  # STM POV
                y = block[:, FEATURE_COUNT + 1].astype(np.float32) / 2.0  # STM POV: 0=loss, 0.5=draw, 1=win
                mask = np.abs(cp) < args.filter if args.filter else np.ones(len(cp), dtype=bool)
                buckets = bucket_ids(block[:, :FEATURE_COUNT])[mask]
                member_ids = (
                    np.searchsorted(member_starts, np.arange(start, start + len(block))[mask], side="right") - 1
                )
                cp_parts.append(cp[mask].astype(np.float32) / member_profiles[member_ids, buckets])
                y_parts.append(y[mask])
                bucket_parts.append(buckets)
                member_parts.append(member_ids)
                stm_parts.append(block[:, 12][mask] == 1)
                cluster_parts.append(np.full(int(mask.sum()), len(cluster_parts)))
                if (n + 1) % 50 == 0 or n + 1 == len(indices):
                    print(f"\r{n + 1}/{len(indices)} batches", end="", flush=True)
            print()

    cp = np.concatenate(cp_parts)
    y = np.concatenate(y_parts)
    buckets = np.concatenate(bucket_parts)
    member_ids = np.concatenate(member_parts)
    wtm = np.concatenate(stm_parts)
    cluster = np.concatenate(cluster_parts)
    thinned = bool(args.max_rows) and len(cp) > args.max_rows
    if thinned:
        keep = np.random.choice(len(cp), args.max_rows, replace=False)
        cp, y, buckets, member_ids = cp[keep], y[keep], buckets[keep], member_ids[keep]
        wtm, cluster = wtm[keep], cluster[keep]
    return cp, y, buckets, member_ids, wtm, cluster, member_paths, member_profiles, member_engines, thinned


def main(args):
    while True:
        rows = read_rows(args)
        cp, y, buckets, member_ids, wtm, cluster, member_paths, member_profiles, member_engines, thinned = rows
        if not args.strict:
            break
        fits, loose = strict_fits(cp, y, cluster, member_ids, buckets, wtm, len(member_paths), args.max_ci)
        if not loose:
            break
        for m, b, k, n, sb, ci in loose:
            print(f"{member_paths[m]}: bucket {b} {k}: {n:,} rows, S {sb:.1f} +-{ci:.1f}, max +-{args.max_ci:.0%}")
        if (not args.sample or args.sample >= 1.0) and not thinned:
            raise SystemExit("--strict: fits above still too wide or failed, with all of the data")
        if args.sample:
            args.sample = min(1.0, args.sample * RETRY_GROWTH)
        if args.max_rows:
            args.max_rows *= RETRY_GROWTH
        print(f"--strict: retrying with --sample {args.sample} --max-rows {args.max_rows}")

    print(
        f"{'bucket':>6} {'pawns':>7} {'kings':>5} {'n':>12} {'n.wtm':>12} {'n.btm':>12} {'draw%':>6} {'|cp|':>6}"
        f" {'S':>7} {'ci%':>5} {'S.wtm':>7} {'ci%':>5} {'S.btm':>7} {'ci%':>5}"
    )
    for b in range(16):
        sel = buckets == b
        n = int(sel.sum())
        pawn_id, king_id = divmod(b, 4)
        pawns = "0-4" if pawn_id == 0 else f"{pawn_id * 4 + 1}-{pawn_id * 4 + 4}"
        row = f"{b:>6} {pawns:>7} {KING_LABELS[king_id]:>5} {n:>12,}"
        row += f" {int((sel & wtm).sum()):>12,} {int((sel & ~wtm).sum()):>12,}"
        if n:
            row += f" {100.0 * np.mean(y[sel] == 0.5):>6.2f} {np.mean(np.abs(cp[sel])):>6.0f}"
            row += fit_columns(cp, y, cluster, (sel, sel & wtm, sel & ~wtm))
        print(row)

    print(
        f"{'overall':>20} {len(cp):>12,} {int(wtm.sum()):>12,} {int((~wtm).sum()):>12,}"
        f" {100.0 * np.mean(y == 0.5):>6.2f} {np.mean(np.abs(cp)):>6.0f}"
        + fit_columns(cp, y, cluster, (slice(None), wtm, ~wtm))
    )
    s = fit_scale(cp, y)

    if args.update_profile:
        # Fit each member on its own rows and write its sidecar (without --strict: thin buckets -> member overall)
        sidecars = [mpath + ".profile.json" for mpath in member_paths]
        if args.alt_profile_dir:
            sidecars = [os.path.join(args.alt_profile_dir, os.path.basename(s)) for s in sidecars]
            container = args.input[0]
            owners = {os.path.join(args.alt_profile_dir, os.path.basename(container) + ".profile.json"): container}
            for sidecar, mpath in zip(sidecars, member_paths):
                if owners.setdefault(sidecar, mpath) != mpath:
                    raise ValueError(f"{sidecar}: ambiguous, matches {owners[sidecar]} and {mpath}")
            os.makedirs(args.alt_profile_dir, exist_ok=True)
        for m, mpath in enumerate(member_paths):
            msel = member_ids == m
            if not msel.any():
                print(f"{mpath}: no sampled rows, skipped")
                continue
            ms = fit_scale(cp[msel], y[msel])
            if not np.isfinite(ms):
                ms = s  # degenerate member (labels uncorrelated with outcomes): global fit
            if not np.isfinite(ms):
                print(f"{mpath}: fit diverged, skipped")
                continue
            if args.strict:
                scales, sides = fits[m]["outcome_scale"], {k: fits[m][k] for k in OUTCOME_SIDE_KEYS}
            else:
                scales, sides = [], {k: [] for k in OUTCOME_SIDE_KEYS}
                for b in range(16):
                    sel = msel & (buckets == b)
                    sb = fit_scale(cp[sel], y[sel]) if sel.sum() >= args.min_n else float("nan")
                    scales.append(round(float(sb if np.isfinite(sb) else ms), 1))
                    for k, side in zip(OUTCOME_SIDE_KEYS, (wtm, ~wtm)):  # thin side: the bucket's pooled S
                        ss = sel & side
                        s_side = fit_scale(cp[ss], y[ss]) if ss.sum() >= args.min_n else float("nan")
                        sides[k].append(round(float(s_side if np.isfinite(s_side) else scales[-1]), 1))
            sidecar = sidecars[m]
            profile = {}
            if os.path.exists(sidecar):
                with open(sidecar) as f:
                    profile = json.load(f)
            # Write the effective ratios used for the fit, making the sidecar self-contained
            # (usable standalone as a training member); shadowing the container is then harmless
            # because the shadowing values are the correct ones.
            profile["ratios"] = [round(float(r), 3) for r in member_profiles[m]]
            if member_engines[m]:  # tag with the engine behind the ratios
                profile["engine"] = member_engines[m]
            else:
                profile.pop("engine", None)
            profile["outcome_scale"] = scales
            profile.update(sides)
            with open(sidecar, "w") as f:
                json.dump(profile, f, indent=2)
            print(f"{sidecar}: overall S {ms:.1f}")

    # Empirical calibration: actual mean score per eval bin vs the fitted sigmoid.
    print(f"\n{'eval bin':>16} {'n':>12} {'score%':>7} {'fit%':>7}")
    edges = [0, 25, 50, 100, 150, 200, 300, 400, 600, 800, 1200, 10**9]
    signed_y = np.where(cp < 0, 1.0 - y, y)  # fold to positive evals
    acp = np.abs(cp)
    for lo, hi in zip(edges, edges[1:]):
        sel = (acp >= lo) & (acp < hi)
        n = int(sel.sum())
        if not n:
            continue
        mid = np.mean(acp[sel])
        fit = 100.0 / (1.0 + np.exp(-mid / s))
        label = f"{lo}-{hi if hi < 10**9 else ''}"
        print(f"{label:>16} {n:>12,} {100.0 * np.mean(signed_y[sel]):>7.2f} {fit:>7.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fit the outcome sigmoid scale S from game results, per bucket, after applying sidecar ratios.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", nargs="+", help="h5 data file(s); the fit pools all of them")
    parser.add_argument("-b", "--batch-size", type=int, default=16384)
    parser.add_argument("--sample", type=float, help="sampling ratio, same as the trainers")
    parser.add_argument("--filter", type=int, help="drop rows with |raw eval| >= this, like the trainers' -F")
    parser.add_argument("--max-rows", type=int, default=20_000_000, help="cap on pooled rows (random thinning)")
    parser.add_argument("--raw", action="store_true", help="ignore sidecar profiles, fit on raw labels")
    parser.add_argument("--alt-profile-dir", help="read <file>.profile.json here first, else next to data; write here")
    parser.add_argument(
        "--update-profile",
        action="store_true",
        help="fit each VDS member separately and write outcome_scale into its sidecar",
    )
    parser.add_argument("--min-n", type=int, default=50_000, help="no --strict: thinner buckets use the overall S")
    parser.add_argument("--strict", action=argparse.BooleanOptionalAction, help="no fallback: resample, else fail")
    parser.add_argument("--max-ci", type=float, default=0.05, help="--strict: max 95%% CI of S, fraction of S")
    args = parser.parse_args()

    if args.update_profile and (args.raw or len(args.input) != 1):
        parser.error("--update-profile requires a single input file and no --raw (S must be in corrected domain)")
    if args.strict and not args.update_profile:
        parser.error("--strict requires --update-profile")
    if args.alt_profile_dir and not args.update_profile and not os.path.isdir(args.alt_profile_dir):
        parser.error(f"--alt-profile-dir: {args.alt_profile_dir} not found")

    if args.sample:
        args.sample = max(1e-3, min(1.0, args.sample))

    main(args)

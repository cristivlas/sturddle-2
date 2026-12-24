#!/usr/bin/env python3
"""
PyTorch trainer for the Sturddle Chess engine's NNUE.
Copyright (c) 2023 - 2026 Cristian Vlasceanu.
"""

import argparse
import contextlib
import json
import logging
import math
import os
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Architecture constants (keep in sync with nnue.h / model.h)
ACTIVE_INPUTS = 768
MAX_PIECES = 32
MOVE_FROM_COL = 13  # model input column of the move's from-square, with --move-grad
ACCUMULATOR_SIZE = 1024  # per perspective
L1_INPUTS = ACCUMULATOR_SIZE  # 2 views x half the accumulator
KING_BLOCKS = 32  # king bucket x opponent queen
PROFILE_BUCKETS = 16  # pawn count x king side
OUTCOME_SIDE_KEYS = ("outcome_scale_wtm", "outcome_scale_btm")  # per side, white to move first
STACKS = 32  # piece count x queens (mover, other)
HIDDEN_2 = 32
HIDDEN_3 = 32

# black-view feature index: color swap (64) + rank flip (56)
PERSPECTIVE_XOR = 120

Q_SCALE = 1024
# 32 pieces + bias == 33 terms; floor(32767 / 33) LSB so the bound is exact
Q_MAX_A = 992 / Q_SCALE

# activation: bytes 0..127 at scale 128
ACT_CLAMP = 1023 / Q_SCALE
Q_ACT = 128
ACT_MAX = 127 / Q_ACT

# hidden_2: s8 weights at scale 128, int32 bias at the product scale
# |w| <= 64: two 4-byte blocks summed in int16 cannot saturate (AVX2 without VNNI)
Q_W2 = 128
Q_MAX_W2 = 64 / Q_W2
Q_B2 = Q_ACT * Q_W2

SCALE = 100.0

OUTCOME_SCALE_CI = 0.02  # fitted outcome scale: 95% CI as a fraction of S
OUTCOME_SCALE_START = 400.0  # Newton start, cp
FIT_READ_SLICES = 256  # slices per read while fitting
# --schedule: min relative improvement, as a multiple of the learn rate
SCHED_THRESHOLD_ADAM = 10.0
SCHED_THRESHOLD_SGD = 1.0


# ---------------------------------------------------------------------------
# Feature unpacking and bucketing
# ---------------------------------------------------------------------------
def unpack_bits(packed):
    """packed: (B, 13) int64 [12 bitboards + turn] -> (B, 768) float32 white-view features.

    Feature index idx within a 64-block holds bitboard bit (63 - idx)."""
    bitboards = packed[:, :12]  # (B, 12) int64
    shifts = torch.arange(63, -1, -1, device=packed.device, dtype=torch.int64)
    bits = (bitboards.unsqueeze(-1) >> shifts) & 1  # (B, 12, 64)
    return bits.reshape(bits.shape[0], 12 * 64).float()  # (B, 768)


_PERSPECTIVE_PERM = torch.arange(ACTIVE_INPUTS) ^ PERSPECTIVE_XOR


def black_view(features):
    """White-view features -> black-view features (colors swapped, ranks flipped)."""
    return features[:, _PERSPECTIVE_PERM.to(features.device)]


# own king square, a1 = 0 -> king bucket
# fmt: off
KING_BUCKETS = [
     0,  1,  2,  3,  3,  2,  1,  0,
     4,  5,  6,  7,  7,  6,  5,  4,
     8,  9, 10, 11, 11, 10,  9,  8,
     8,  9, 10, 11, 11, 10,  9,  8,
    12, 12, 13, 13, 13, 13, 12, 12,
    12, 12, 13, 13, 13, 13, 12, 12,
    14, 14, 15, 15, 15, 15, 14, 14,
    14, 14, 15, 15, 15, 15, 14, 14,
]
# fmt: on

_KING_BUCKETS = torch.tensor(KING_BUCKETS)
_MIRROR_PERM = torch.arange(ACTIVE_INPUTS) ^ 7


def king_block(features):
    """(B, 768) view -> (hidden_1a block, mirrored) per row, from own king and opponent queens."""
    sq = 63 - features[:, 64:128].argmax(dim=1)
    mirrored = sq % 8 >= 4
    queen = features[:, 640:704].any(dim=1).long()
    return _KING_BUCKETS.to(features.device)[torch.where(mirrored, sq ^ 7, sq)] * 2 + queen, mirrored


def mirror_files(features, mirrored):
    features[mirrored] = features[mirrored][:, _MIRROR_PERM.to(features.device)]
    return features


def stack_index(packed):
    pieces = unpack_bits(packed).sum(dim=1).long()
    wtm = packed[:, 12] == 1
    black_q, white_q = packed[:, 10] != 0, packed[:, 11] != 0
    mover_q = torch.where(wtm, white_q, black_q).long()
    other_q = torch.where(wtm, black_q, white_q).long()
    return (pieces - 1) // 4 * 4 + mover_q * 2 + other_q


def king_blocks(packed):
    white = unpack_bits(packed)
    return king_block(torch.cat([white, black_view(white)], dim=0))[0]


# buckets the engine counts (NNUE_COUNTS): name -> (ids function, bucket count)
# king_blocks returns ids for the white views of all rows, then the black views
PARTITIONS = {"stack": (stack_index, STACKS), "block": (king_blocks, KING_BLOCKS)}


def pairwise(acc):
    lo, hi = torch.clamp(acc, 0.0, ACT_CLAMP).chunk(2, dim=1)
    return lo * hi


def round_half_away(x):
    """Round ties away from zero, like the engine loader's std::round."""
    return torch.sign(x) * torch.floor(torch.abs(x) + 0.5)


def fake_quant(x, scale):
    """Round to 1/scale in the forward pass; straight-through gradient."""
    return x + (round_half_away(x * scale) / scale - x).detach()


def fake_floor(x, scale):
    """Floor to 1/scale in the forward pass (the engine's >> 3); straight-through gradient."""
    return x + (torch.floor(x * scale) / scale - x).detach()


def exact_fp32(device, quant):
    """Keep integer-grid math in fp32 under autocast; float runs stay mixed precision."""
    return torch.autocast(device_type=device.type, enabled=False) if quant else contextlib.nullcontext()


class BucketedDense(nn.Module):
    """hidden_1a: per-row block selects a (ACTIVE_INPUTS, units) weight block.

    Kernel stored as one (num_blocks * ACTIVE_INPUTS, units) tensor, block-major,
    matching the C++ inference convention base = block * ACTIVE_INPUTS and the flat
    weights.bin layout. Returns the linear accumulator (no activation)."""

    def __init__(self, num_blocks, in_features, units):
        super().__init__()
        self.in_features = in_features
        # weight laid out (num_blocks * in_features, units) to match .bin (in, out)
        self.weight = nn.Parameter(torch.empty(num_blocks * in_features, units))
        self.bias = nn.Parameter(torch.zeros(units))
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")

    def forward(self, features, block, quant):
        w, b = self.weight, self.bias
        if quant:
            w, b = fake_quant(w, Q_SCALE), fake_quant(b, Q_SCALE)
        present, inputs = features.topk(MAX_PIECES, dim=1)
        rows = block.unsqueeze(1) * self.in_features + inputs
        return F.embedding_bag(rows, w, mode="sum", per_sample_weights=present) + b


class Stacked(nn.Module):
    """STACKS independent dense layers; each row uses the one its stack index selects.

    Weight (STACKS, in, out) matches the .bin (in, out) layout per stack. All stacks
    run as one matmul (no per-sample weight gather), then rows are selected."""

    def __init__(self, in_features, units, init_std=None):
        super().__init__()
        self.units = units
        bound = 1.0 / math.sqrt(in_features)
        self.weight = nn.Parameter(torch.empty(STACKS, in_features, units))
        self.bias = nn.Parameter(torch.empty(STACKS, units).uniform_(-bound, bound))
        if init_std is None:
            nn.init.uniform_(self.weight, -bound, bound)
        else:
            nn.init.normal_(self.weight, std=init_std)

    def forward(self, x, stack, w=None, b=None):
        w = self.weight if w is None else w
        b = self.bias if b is None else b
        w_cat = w.permute(1, 0, 2).reshape(w.shape[1], STACKS * self.units)  # (in, STACKS * out)
        y = (x @ w_cat).view(-1, STACKS, self.units) + b
        return y[torch.arange(y.shape[0], device=y.device), stack]


class NNUE(nn.Module):
    def __init__(self, qat=False):
        super().__init__()
        self.qat = qat  # fake-quant in training; always on in eval()
        self.hidden_1a = BucketedDense(KING_BLOCKS, ACTIVE_INPUTS, ACCUMULATOR_SIZE)
        self.hidden_2 = Stacked(L1_INPUTS, HIDDEN_2, init_std=math.sqrt(2.0 / L1_INPUTS))
        self.hidden_3 = Stacked(HIDDEN_2, HIDDEN_3, init_std=math.sqrt(2.0 / HIDDEN_2))
        self.out = Stacked(HIDDEN_3, 1)
        self.move_grad = 0.0  # --move-grad

    def accumulator(self, packed, quant):
        """Linear accumulator halves (white view, black view), each (B, ACCUMULATOR_SIZE)."""
        white = unpack_bits(packed)
        views = torch.cat([white, black_view(white)], dim=0)
        block, mirrored = king_block(views)
        with exact_fp32(packed.device, quant):
            both = self.hidden_1a(mirror_files(views, mirrored), block, quant)
            if self.training and self.move_grad and packed.shape[1] > MOVE_FROM_COL:
                both = both + self.move_grad * self.moved_piece_grad(packed, block, mirrored)
        n = packed.shape[0]
        return both[:n], both[n:]

    def moved_piece_grad(self, packed, block, mirrored):
        """Zero in the forward pass; backward adds the gradient of the moved piece's hidden_1a row."""
        from_sq = packed[:, MOVE_FROM_COL:]
        white = unpack_bits(packed & (torch.ones_like(from_sq) << from_sq))
        views = mirror_files(torch.cat([white, black_view(white)], dim=0), mirrored)
        rows = block * self.hidden_1a.in_features + views.argmax(dim=1)
        e = self.hidden_1a.weight[rows] * views.any(dim=1, keepdim=True)
        return e - e.detach()

    def forward(self, packed, with_act=False):
        """with_act: also return the hidden_2 inputs, (B, L1_INPUTS), for --sparsity."""
        quant = self.qat or not self.training
        stack = stack_index(packed)

        with exact_fp32(packed.device, quant):
            acc_w, acc_b = self.accumulator(packed, quant)
            pw_w, pw_b = pairwise(acc_w), pairwise(acc_b)
            wtm = packed[:, 12:13] == 1
            a = torch.cat([torch.where(wtm, pw_w, pw_b), torch.where(wtm, pw_b, pw_w)], dim=1)
            w2, b2 = self.hidden_2.weight, self.hidden_2.bias
            if quant:
                a = fake_floor(a, Q_ACT)
                w2, b2 = fake_quant(w2, Q_W2), fake_quant(b2, Q_B2)
            x = F.relu(self.hidden_2(a, stack, w2, b2))

        x = F.relu(self.hidden_3(x, stack))
        out = self.out(x, stack)  # (B, 1)
        return (out, a) if with_act else out


# ---------------------------------------------------------------------------
# Clamp latent weights in place after each optimizer step
# ---------------------------------------------------------------------------
def _core(model):
    """Unwrap nn.DataParallel to reach the real NNUE layers."""
    return model.module if isinstance(model, nn.DataParallel) else model


@torch.no_grad()
def apply_constraints(model):
    model = _core(model)
    model.hidden_1a.weight.clamp_(-Q_MAX_A, Q_MAX_A)
    model.hidden_1a.bias.clamp_(-Q_MAX_A, Q_MAX_A)
    model.hidden_2.weight.clamp_(-Q_MAX_W2, Q_MAX_W2)


# ---------------------------------------------------------------------------
# Flat weights.bin load / save (C++-compatible: kernel (in, out) then bias)
# ---------------------------------------------------------------------------
# (name, in, out, bias count); BucketedDense uses num_blocks*in as the stored row count.
# Stacked layers are named "<layer>.<stack>".
_EXPORT = [("hidden_1a", KING_BLOCKS * ACTIVE_INPUTS, ACCUMULATOR_SIZE, ACCUMULATOR_SIZE)] + [
    (f"{name}.{s}", i, o, o)
    for s in range(STACKS)
    for name, i, o in (("hidden_2", L1_INPUTS, HIDDEN_2), ("hidden_3", HIDDEN_2, HIDDEN_3), ("out", HIDDEN_3, 1))
]

# on-grid export: (kernel scale, bias scale, kernel clamp, bias clamp)
_QUANT = {
    "hidden_1a": (Q_SCALE, Q_SCALE, Q_MAX_A, Q_MAX_A),
    "hidden_2": (Q_W2, Q_B2, Q_MAX_W2, None),
}


def _layer_params(model, name):
    """(kernel (in, out), bias (out,)) parameter views for an _EXPORT entry."""
    model = _core(model)
    if name == "hidden_1a":
        return model.hidden_1a.weight, model.hidden_1a.bias
    layer, s = name.split(".")
    m = getattr(model, layer)
    return m.weight[int(s)], m.bias[int(s)]


def _on_grid(a, scale, qmax):
    # + 0.0 drops -0.0, so re-export is byte-identical
    a = np.sign(a) * np.floor(np.abs(a * scale) + 0.5) / scale + 0.0
    return a if qmax is None else np.clip(a, -qmax, qmax)


@torch.no_grad()
def save_bin(model, path, quantize_round=False):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        for name, _, _, _ in _EXPORT:
            k, b = (p.detach().cpu().numpy().astype(np.float32) for p in _layer_params(model, name))
            q = _QUANT.get(name.split(".")[0])
            if quantize_round and q:
                k, b = _on_grid(k, q[0], q[2]), _on_grid(b, q[1], q[3])
            k.tofile(f)
            b.tofile(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)  # atomic
    print(f"Wrote weights to {path}")


@torch.no_grad()
def load_bin(model, path, count=-1):
    data = np.fromfile(path, dtype=np.float32, count=count)
    expected = sum(i * o + bn for _, i, o, bn in _EXPORT)
    if data.size != expected:
        raise ValueError(f"{path}: expected {expected} floats, got {data.size}")
    off = 0
    for name, i, o, bn in _EXPORT:
        k, b = _layer_params(model, name)
        k.copy_(torch.from_numpy(data[off : off + i * o].reshape(i, o).copy()))
        off += i * o
        b.copy_(torch.from_numpy(data[off : off + bn].copy()))
        off += bn
    print(f"Loaded weights from {path}")


# ---------------------------------------------------------------------------
# Loss: combine eval (Huber on raw domain) with WDL outcome (BCE on prob domain)
# ---------------------------------------------------------------------------
def combined_loss(y_pred, y_true, args):
    eval_target = y_true[:, 0:1] / y_true[:, 2:3]  # normalize label scale per bucket
    outcome_target = y_true[:, 1:2]
    outcome_scale = y_true[:, 3:4]  # per-row (member x bucket), from profile or --outcome-scale

    if args.clip_eval:
        cv = args.clip_eval / SCALE
        clipped = torch.clamp(eval_target, -cv, cv)
        eval_target = clipped + 0.1 * (eval_target - clipped)  # soft clip

    # BCE on logits: F.binary_cross_entropy is not allowed under autocast
    # and hits log(0) at saturation. Targets use the per-row S. Predictions
    # use the global --outcome-scale, except --loss-blend, which uses the
    # per-row S to keep the outcome term on the Huber term's cp scale.
    pred_scale = outcome_scale if args.loss_blend else args.outcome_scale
    logits = y_pred * SCALE / pred_scale
    wdl_pred = torch.sigmoid(logits)
    wdl_target = torch.sigmoid(eval_target * SCALE / outcome_scale)

    if args.loss_mae:
        loss_eval = (wdl_pred - wdl_target).abs()
        loss_outcome = (wdl_pred - outcome_target).abs()
    elif args.loss_bce:
        loss_eval = F.binary_cross_entropy_with_logits(logits, wdl_target, reduction="none")
        loss_outcome = F.binary_cross_entropy_with_logits(logits, outcome_target, reduction="none")
    elif args.loss_blend:
        d = args.huber_delta
        err = y_pred - eval_target
        a = err.abs()
        loss_eval = torch.where(a <= d, 0.5 * err * err, d * (a - 0.5 * d))
        loss_outcome = F.binary_cross_entropy_with_logits(logits, outcome_target, reduction="none")
    else:
        loss_eval = (wdl_pred - wdl_target).abs() ** args.loss_power
        loss_outcome = (wdl_pred - outcome_target).abs() ** args.loss_power

    if args.focal_gamma:
        # focal loss with soft targets: weight the outcome term by |error|^gamma;
        # epsilon avoids an inf gradient at error 0 when 0 < gamma < 1
        loss_outcome = loss_outcome * ((wdl_pred - outcome_target).abs() + 1e-6) ** args.focal_gamma

    w = args.outcome_weight
    loss = loss_eval * (1.0 - w) + loss_outcome * w
    return loss.mean()


# ---------------------------------------------------------------------------
# H5 dataset: yields batches of random slices, shuffled / sampled.
# ---------------------------------------------------------------------------
class H5Batches(torch.utils.data.Dataset):
    def __init__(
        self,
        path,
        batch_size,
        slice_rows,
        alt_profile_dir,
        sample=None,
        smoothing=0.025,
        filter=None,
        no_capture=False,
        profile_ratios=None,
        outcome_scale=400.0,
    ):
        self.path = path
        self.sample = sample
        self.smoothing = smoothing
        self.filter = filter
        self.no_capture = no_capture
        print(f"Loading dataset {path}")
        with h5py.File(path, "r") as hf:
            n = hf["data"].shape[0]
            self.cols = hf["data"].shape[1]
            self.member_starts, self.member_profiles, self.member_oscales = member_profile_table(
                hf["data"], path, profile_ratios, outcome_scale, alt_profile_dir
            )
        self.set_default_outcome_scale(outcome_scale)
        print(f"{n:,} rows.")
        logging.info("dataset %s: %s rows", path, f"{n:,}")
        self.feature_count = 13
        self.slice_rows = slice_rows
        self.slices_per_batch = batch_size // slice_rows
        self.num_offsets = slice_rows if slice_rows < batch_size else 1  # 1 slice/batch: aligned
        self.num_slices = (n - self.num_offsets + 1) // slice_rows
        self.num_batches = self.num_slices // self.slices_per_batch
        if self.num_batches < 1:
            raise ValueError(f"{path}: {n:,} rows, less than one batch")
        print(f"{self.slices_per_batch} slice(s) of {slice_rows} rows per batch")
        self.indices = np.empty((0, self.slices_per_batch), dtype=np.int64)  # until reshuffle()
        self.offset = 0
        self.invalid = 0  # rows read without one king per side, per process
        self.move_from = False  # append the move's from-square to x (--move-grad)
        self.hf = None  # lazy per-worker

    def set_default_outcome_scale(self, s):
        """Outcome scale for members without one in their profile (NaN until known)."""
        self.member_oscales[np.isnan(self.member_oscales)] = s
        self.trivial_profiles = bool(np.all(self.member_profiles == 1.0)) and bool(
            np.all(self.member_oscales == self.member_oscales.flat[0])
        )

    def reshuffle(self, device):
        k = max(1, int(self.num_batches * self.sample)) if self.sample else self.num_batches
        dtype = torch.int32 if self.num_slices <= torch.iinfo(torch.int32).max else torch.int64
        slices = torch.randperm(self.num_slices, device=device, dtype=dtype)[: k * self.slices_per_batch]
        self.indices = slices.cpu().numpy().reshape(k, self.slices_per_batch)
        self.offset = np.random.randint(self.num_offsets)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        starts = np.sort(self.indices[idx]).astype(np.int64) * self.slice_rows + self.offset
        x, y, _ = self.read_slices(starts)
        return torch.from_numpy(x), torch.from_numpy(y)

    def read_slices(self, starts):
        """(x, y, keep) for slices at sorted offsets starts; keep: valid rows passing filters."""
        assert np.all(np.diff(starts) >= self.slice_rows), "starts must be sorted and disjoint"
        if self.hf is None:  # open inside worker
            self.hf = h5py.File(self.path, "r")
        data = self.hf["data"]
        # one read for all slices: a VDS walks every mapping per read call
        space = data.id.get_space()
        space.select_none()
        for s in starts:
            space.select_hyperslab((int(s), 0), (self.slice_rows, self.cols), op=h5py.h5s.SELECT_OR)
        rows = np.empty((len(starts) * self.slice_rows, self.cols), dtype=data.dtype)  # uint64
        data.id.read(h5py.h5s.create_simple(rows.shape), space, rows)

        x = rows[:, : self.feature_count].astype(np.int64)
        if self.move_from:
            from_sq = rows[:, self.feature_count + 2 : self.feature_count + 3].astype(np.int64)
            x = np.concatenate([x, from_sq], axis=1)

        # Member (source file) of each row, for per-member label-scale profiles
        member_ids = None
        if not self.trivial_profiles:
            positions = (starts[:, np.newaxis] + np.arange(self.slice_rows)).ravel()
            member_ids = np.searchsorted(self.member_starts, positions, side="right") - 1

        y_eval = rows[:, self.feature_count].astype(np.int64).astype(np.float32) / SCALE
        y_out = rows[:, self.feature_count + 1].astype(np.float32) / 2.0  # loss, draw, win
        s_ = self.smoothing
        y_out = y_out * (1 - s_) + 0.5 * s_

        keep = None
        if self.filter:
            keep = np.abs(y_eval) < (self.filter / SCALE)

        if self.no_capture and rows.shape[1] > self.feature_count + 3:
            to_square = rows[:, self.feature_count + 3]
            black_occ = np.bitwise_or.reduce(rows[:, 0:12:2], axis=1)
            white_occ = np.bitwise_or.reduce(rows[:, 1:12:2], axis=1)
            opp_occ = np.where(rows[:, 12] == 1, black_occ, white_occ)
            is_capture = (opp_occ & np.left_shift(np.uint64(1), to_square)) != 0
            keep = ~is_capture if keep is None else (keep & ~is_capture)

        valid = (popcount(rows[:, 0]) == 1) & (popcount(rows[:, 1]) == 1)  # one king per side
        if not valid.all():
            if not self.invalid:
                logging.warning("%s: dropping rows without one king per side", self.path)
            self.invalid += int((~valid).sum())
        keep = valid if keep is None else (keep & valid)

        x, y_eval, y_out = x[keep], y_eval[keep], y_out[keep]
        if member_ids is not None:
            member_ids = member_ids[keep]

        if self.trivial_profiles:
            label_scale = np.ones(x.shape[0], dtype=np.float32)
            outcome_scale = np.full(x.shape[0], self.member_oscales.flat[0], dtype=np.float32)
        else:
            b = profile_buckets(x)
            label_scale = self.member_profiles[member_ids, b]
            side = np.where(x[:, 12] == 1, 0, 1)  # 0: white to move, 1: black
            outcome_scale = self.member_oscales[member_ids, side, b]

        y = np.stack([y_eval, y_out, label_scale, outcome_scale], axis=1).astype(np.float32)
        return x, y, keep


def fit_outcome_scale(ds):
    """(S, 95% CI half-width) for outcome ~ sigmoid(cp / S), fitted on random slices.
    Doubles the sample until the CI is within OUTCOME_SCALE_CI of S."""
    rng = np.random.default_rng()
    cp, out, cluster = [], [], []
    num, s, ci = FIT_READ_SLICES, math.nan, math.inf
    while math.isnan(s) or ci > OUTCOME_SCALE_CI * s:
        slices = np.sort(rng.choice(ds.num_slices, min(num, ds.num_slices), replace=False)).astype(np.int64)
        for group in np.array_split(slices, -(-len(slices) // FIT_READ_SLICES)):
            _, y, keep = ds.read_slices(group * ds.slice_rows)
            cp.append(y[:, 0] / y[:, 2] * SCALE)
            out.append((y[:, 1] - 0.5 * ds.smoothing) / (1.0 - ds.smoothing))  # unsmoothed
            cluster.append(np.repeat(group, ds.slice_rows)[keep])
        c, o, k = np.concatenate(cp), np.concatenate(out), np.concatenate(cluster)
        beta = 1.0 / OUTCOME_SCALE_START
        for _ in range(100):  # Newton; the 1-D logistic loss is convex in beta
            p = 1.0 / (1.0 + np.exp(-np.clip(beta * c, -30.0, 30.0)))
            hess = np.dot(p * (1.0 - p), c * c)
            if not hess > 0:
                raise ValueError(f"{ds.path}: outcome scale fit: no eval signal")
            step = np.dot(p - o, c) / hess
            beta -= step
            if abs(step) < 1e-12 * abs(beta):
                break
        if not beta > 0:
            raise ValueError(f"{ds.path}: outcome scale fit failed (beta {beta})")
        g = np.bincount(np.unique(k, return_inverse=True)[1], weights=(p - o) * c)  # per slice
        # sandwich SE, delta method
        s, ci = 1.0 / beta, 1.96 * math.sqrt(np.sum(g * g)) / hess / beta**2
        if num >= ds.num_slices:
            break
        num *= 2
    if ds.hf is not None:  # no open h5 handle across a fork
        ds.hf.close()
        ds.hf = None
    return s, ci


def vertical_mirror(bb):
    """Mirror bitboards vertically (rank 1 <-> rank 8). uint64 array in/out."""
    b = bb.astype(np.uint64)
    return (
        ((b >> np.uint64(56)) & np.uint64(0x00000000000000FF))
        | ((b >> np.uint64(40)) & np.uint64(0x000000000000FF00))
        | ((b >> np.uint64(24)) & np.uint64(0x0000000000FF0000))
        | ((b >> np.uint64(8)) & np.uint64(0x00000000FF000000))
        | ((b << np.uint64(8)) & np.uint64(0x000000FF00000000))
        | ((b << np.uint64(24)) & np.uint64(0x0000FF0000000000))
        | ((b << np.uint64(40)) & np.uint64(0x00FF000000000000))
        | ((b << np.uint64(56)) & np.uint64(0xFF00000000000000))
    )


def flip_position(x):
    """Swap colors, mirror ranks, flip side to move. x: (B, 13)."""
    flipped = np.empty_like(x)
    for i in range(6):  # bitboards are [black, white] per piece
        flipped[:, i * 2] = vertical_mirror(x[:, i * 2 + 1]).astype(x.dtype)
        flipped[:, i * 2 + 1] = vertical_mirror(x[:, i * 2]).astype(x.dtype)
    flipped[:, 12] = x[:, 12] ^ 1
    return flipped


if hasattr(np, "bitwise_count"):

    def popcount(bb):
        return np.bitwise_count(bb.astype(np.uint64)).astype(np.float32)

else:

    def popcount(bb):
        bb = bb.astype(np.uint64)
        bb = bb - ((bb >> np.uint64(1)) & np.uint64(0x5555555555555555))
        bb = (bb & np.uint64(0x3333333333333333)) + ((bb >> np.uint64(2)) & np.uint64(0x3333333333333333))
        bb = (bb + (bb >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return ((bb * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.float32)


# Squares on files e-h, for king-side profile buckets
FILES_EFGH = np.uint64(0xF0F0F0F0F0F0F0F0)


def profile_buckets(x):
    """Per-sample pawn x king-side profile bucket ids from raw bitboards."""
    xu = x.astype(np.uint64)
    pawns = popcount(xu[:, 2]) + popcount(xu[:, 3])
    pawn_id = np.where(pawns <= 4, 0, np.minimum((pawns - 1) // 4, 3))
    wk_right = (xu[:, 1] & FILES_EFGH) != 0
    bk_right = (xu[:, 0] & FILES_EFGH) != 0
    return (pawn_id * 4 + wk_right * 2 + bk_right).astype(np.int64)


def load_profile(path):
    """Load per-bucket label scale ratios (dataset profile); eval labels are divided by these."""
    with open(path) as f:
        profile = json.load(f)
    ratios = profile["ratios"] if isinstance(profile, dict) else profile
    if not isinstance(ratios, list) or len(ratios) != PROFILE_BUCKETS:
        raise ValueError(f"{path}: expected a list of {PROFILE_BUCKETS} bucket ratios")
    ratios = np.array(ratios, dtype=np.float32)
    if not np.all(np.isfinite(ratios)) or np.any(ratios <= 0):
        raise ValueError(f"{path}: ratios must be positive and finite")
    logging.info("profile %s: %s", path, " ".join(f"{r:.3f}" for r in ratios))
    return ratios


def load_outcome_scale(path, default):
    """Outcome scales (sides, buckets) from a profile sidecar, white to move first.
    Falls back to the pooled outcome_scale, then to default."""
    with open(path) as f:
        profile = json.load(f)
    if not isinstance(profile, dict):
        profile = {}
    pooled = profile.get("outcome_scale")
    sides = [profile.get(k, pooled) for k in OUTCOME_SIDE_KEYS]
    if all(s is None for s in sides):
        return np.full((len(OUTCOME_SIDE_KEYS), PROFILE_BUCKETS), default, dtype=np.float32)
    if any(s is None for s in sides):
        raise ValueError(f"{path}: needs both {' and '.join(OUTCOME_SIDE_KEYS)}, or outcome_scale")
    scales = np.array(sides, dtype=np.float32)
    shape = (len(OUTCOME_SIDE_KEYS), PROFILE_BUCKETS)
    if scales.shape != shape or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError(f"{path}: outcome scales must be {PROFILE_BUCKETS} positive values per side")
    for k, s in zip(OUTCOME_SIDE_KEYS, scales):
        logging.info("%s %s: %s", k, path, " ".join(f"{v:.0f}" for v in s))
    return scales


def load_engine(path):
    """Engine a profile sidecar was calibrated with; None for legacy (untagged) profiles."""
    with open(path) as f:
        profile = json.load(f)
    return profile.get("engine") if isinstance(profile, dict) else None


def find_sidecar(path, alt_dir):
    if alt_dir:
        alt = os.path.join(alt_dir, os.path.basename(path) + ".profile.json")
        if os.path.exists(alt):
            return alt
    return path + ".profile.json"


def member_profile_table(data, filepath, profile_ratios, outcome_scale, alt_dir):
    """Per-member start rows, ratios (members, buckets), outcome scales (members, sides, buckets).

    An explicit profile applies to all members, with --outcome-scale. Otherwise each
    member (or the file itself, if not virtual) uses its <member>.profile.json, from
    alt_dir first, then next to the member, then the container's sidecar, then
    defaults. Not recursive.
    All sidecars in use must come from the same engine, or all be untagged.
    """
    default_os = np.full((len(OUTCOME_SIDE_KEYS), PROFILE_BUCKETS), outcome_scale, dtype=np.float32)
    if profile_ratios is not None:
        return np.zeros(1, dtype=np.int64), profile_ratios[np.newaxis, :], default_os[np.newaxis, :]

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

    default = np.ones(PROFILE_BUCKETS, dtype=np.float32)
    own_sidecar = find_sidecar(filepath, alt_dir)
    if os.path.exists(own_sidecar):
        default = load_profile(own_sidecar)
        default_os = load_outcome_scale(own_sidecar, outcome_scale)
        default_engine = load_engine(own_sidecar)
        print(f"{filepath}: default profile {own_sidecar}")

    cache = {}
    owners = {own_sidecar: filepath}
    engines = {}  # engines in use (None for legacy), each with one sidecar for the error message
    matched = 0
    profiles, oscales = [], []
    for start, path in members:
        sidecar = find_sidecar(path, alt_dir)
        if owners.setdefault(sidecar, path) != path:
            raise ValueError(f"{sidecar}: ambiguous, matches {owners[sidecar]} and {path}")
        if sidecar not in cache:
            if path != filepath and os.path.exists(sidecar):
                cache[sidecar] = (load_profile(sidecar), load_outcome_scale(sidecar, outcome_scale), True)
                engines.setdefault(load_engine(sidecar), sidecar)
                print(f"{path}: using profile {sidecar}")
            else:
                cache[sidecar] = (default, default_os, False)
                if os.path.exists(own_sidecar):
                    engines.setdefault(default_engine, own_sidecar)
        r, o, own = cache[sidecar]
        matched += own
        profiles.append(r)
        oscales.append(o)

    if len(engines) > 1:
        raise ValueError(
            f"{filepath}: profiles from different engines: "
            + ", ".join(f"{e or 'legacy (untagged)'} ({s})" for e, s in engines.items())
        )
    engine = f", engine {next(iter(engines)) or 'legacy (untagged)'}" if engines else ""
    print(f"{len(members)} member(s) from {len(cache)} file(s), {matched} with own profile{engine}")
    return np.array([m[0] for m in members], dtype=np.int64), np.stack(profiles), np.stack(oscales)


def summary(model, layers):
    if layers:
        print(f'{"layer":<12}{"shape (in, out)":<22}{"params":>12}')
        print("-" * 46)
    total = 0
    for name, _, _, _ in _EXPORT:
        k, b = _layer_params(model, name)
        n = k.numel() + b.numel()
        total += n
        if layers:
            print(f"{name:<12}{str(tuple(k.shape)):<22}{n:>12,}")
    if layers:
        print("-" * 46)
        print(f'{"total":<34}{total:>12,}')
    else:
        print(f"total params: {total:,}")


@torch.no_grad()
def metrics(pred, y, outcome_scale):
    """accuracy = 1 - MAE(sigmoid(cp/scale), outcome); mae = MAE(eval) * SCALE/100."""
    eval_t, out_t = y[:, 0:1] / y[:, 2:3], y[:, 1:2]
    probs = torch.sigmoid(pred * SCALE / outcome_scale)
    acc = 1.0 - (probs - out_t).abs().mean().item()
    mae = (pred - eval_t).abs().mean().item() * SCALE / 100
    return acc, mae


def main(args):
    logging.basicConfig(filename=args.logfile, level=logging.INFO, format="%(asctime)s;%(levelname)s;%(message)s")
    device = torch.device("cuda" if (args.gpu and torch.cuda.is_available()) else "cpu")
    print(f"device: {device}")

    # Devices actually used: all visible under DataParallel, else just device 0.
    use_dp = device.type == "cuda" and not args.no_data_parallel and torch.cuda.device_count() > 1
    used_devices = list(range(torch.cuda.device_count())) if use_dp else ([0] if device.type == "cuda" else [])

    if args.mem_limit and used_devices:
        for i in used_devices:
            total = torch.cuda.get_device_properties(i).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_limit * 1024 * 1024 / total), device=i)

    model = NNUE(qat=args.quant_round).to(device)
    model.move_grad = args.move_grad
    src = args.import_file or (args.model if args.model and os.path.exists(args.model) else None)
    if src:
        load_bin(model, src)

    if args.export:
        save_bin(model, args.export, quantize_round=args.quant_round)
        return

    print(f"QAT {'on' if args.quant_round else 'off (float run)'}")

    # Multi-GPU: split each global batch across all visible GPUs
    if use_dp:
        model = nn.DataParallel(model)
        print(f"DataParallel over {torch.cuda.device_count()} GPUs")

    if args.optimizer == "sgd":
        opt = torch.optim.SGD(
            model.parameters(),
            lr=args.learn_rate,
            momentum=args.momentum,
            nesterov=args.nesterov,
            weight_decay=args.decay or 0.0,
        )
    else:
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=args.learn_rate,
            betas=(0.99, 0.995),
            amsgrad=(args.optimizer == "amsgrad"),
            weight_decay=args.decay or 0.0,
        )

    sched = None
    if args.schedule:
        if args.sched_threshold is None:
            sched_scale = SCHED_THRESHOLD_SGD if args.optimizer == "sgd" else SCHED_THRESHOLD_ADAM
            threshold = sched_scale * args.learn_rate
        else:
            threshold = args.sched_threshold
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=0.5, patience=args.patience, threshold=threshold
        )

    use_amp = args.mixed_precision and device.type == "cuda"
    if use_amp:
        # fp16 needs Tensor Cores (compute capability 7.0+) on every GPU in use
        caps = [torch.cuda.get_device_capability(i) for i in used_devices]
        if min(c[0] for c in caps) < 7:
            use_amp = False
            print(f"mixed precision disabled (no Tensor Cores; compute capabilities {caps})")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        autocast = lambda: torch.amp.autocast("cuda", enabled=use_amp)
    except (AttributeError, TypeError):  # older torch
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        autocast = lambda: torch.cuda.amp.autocast(enabled=use_amp)
    if use_amp:
        print("mixed precision enabled")

    profile_ratios = None
    if args.profile:
        profile_ratios = load_profile(args.profile)
        print(f"Loaded profile {args.profile}")

    ds = H5Batches(
        args.input,
        args.batch_size,
        args.slice_rows,
        alt_profile_dir=args.alt_profile_dir,
        sample=args.sample,
        smoothing=args.outcome_smoothing,
        filter=args.filter,
        no_capture=args.no_capture,
        profile_ratios=profile_ratios,
        outcome_scale=math.nan if args.outcome_scale is None else args.outcome_scale,
    )
    if args.move_grad:
        if ds.cols <= ds.feature_count + 2:
            raise SystemExit(f"{args.input}: no move columns for --move-grad")
        ds.move_from = True
    if args.outcome_scale is None:
        args.outcome_scale, ci = fit_outcome_scale(ds)
        ds.set_default_outcome_scale(args.outcome_scale)
        print(f"outcome scale {args.outcome_scale:.1f} +/-{ci:.1f} (fitted)")
        logging.info("outcome scale %.1f +-%.1f (fitted)", args.outcome_scale, ci)
    pin = device.type == "cuda"
    # non-persistent workers: re-forked each epoch, so they see reshuffle()
    loader = torch.utils.data.DataLoader(
        ds, batch_size=None, num_workers=args.workers, shuffle=False, pin_memory=pin, persistent_workers=False
    )

    summary(model, args.show_layers)

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None
        print("*" * 64, file=sys.stderr)
        print("*  WARNING: tqdm is not installed -- no live progress bar.", file=sys.stderr)
        print(f"*  Falling back to a status line every {args.log_every}s.", file=sys.stderr)
        print("*  Install it for a proper bar:  pip install tqdm", file=sys.stderr)
        print("*" * 64, file=sys.stderr)

    best = math.inf
    bar = None
    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            total, count = 0.0, 0
            acc_sum, mae_sum, zero_sum = 0.0, 0.0, 0.0
            ema_loss, ema_acc, ema_mae = 0.0, 0.0, 0.0  # display: EMA with --ema batch horizon
            ds.reshuffle(device)
            bar = (
                tqdm(
                    loader,
                    desc=f"epoch {epoch}/{args.epochs}",
                    total=len(ds),
                    ncols=(args.ncols or None),
                )
                if tqdm
                else loader
            )
            t0 = t_last = time.time()
            for i, (x, y) in enumerate(bar):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad()
                with autocast():
                    if args.sparsity:
                        pred, a = model(x, with_act=True)
                        loss = combined_loss(pred, y, args)
                        objective = loss + args.sparsity * a.float().mean()
                        zero_sum += (a < 1.0 / Q_ACT).float().mean()  # engine byte is 0
                    else:
                        pred = model(x)
                        loss = objective = combined_loss(pred, y, args)
                scaler.scale(objective).backward()
                if args.clip_norm:
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
                scaler.step(opt)
                scaler.update()
                apply_constraints(model)
                step_loss = loss.item()  # without the --sparsity penalty
                total += step_loss
                count += 1
                acc, mae = metrics(pred, y, args.outcome_scale)
                acc_sum += acc
                mae_sum += mae
                # running mean for the first --ema batches, then EMA
                alpha = max(1.0 / count, 1.0 / (args.ema or count))
                ema_loss += alpha * (step_loss - ema_loss)
                ema_acc += alpha * (acc - ema_acc)
                ema_mae += alpha * (mae - ema_mae)
                if tqdm:
                    post = dict(loss=f"{ema_loss:.4f}", acc=f"{ema_acc:.4f}", mae=f"{ema_mae:.4f}")
                    if use_amp and args.show_scale:
                        post["scale"] = f"{scaler.get_scale():.0f}"
                    bar.set_postfix(**post)
                elif time.time() - t_last >= args.log_every:
                    t_last = time.time()
                    rate = count / max(t_last - t0, 1e-9)
                    print(
                        f"epoch {epoch}/{args.epochs} step {i+1}/{len(ds)} "
                        f"loss {ema_loss:.4f} acc {ema_acc:.4f} mae {ema_mae:.4f} {rate:.2f} it/s"
                    )
            avg = total / max(count, 1)
            avg_acc = acc_sum / max(count, 1)
            avg_mae = mae_sum / max(count, 1)
            if sched:
                if args.sched_threshold is None:
                    sched.threshold = sched_scale * opt.param_groups[0]["lr"]
                sched.step(avg)
            lr = opt.param_groups[0]["lr"]
            print(f"epoch {epoch} loss {avg:.6f} acc {avg_acc:.4f} mae {avg_mae:.4f} lr {lr:.2e}")
            # format compatible with tools/nnue/plot.py
            hyperparam = {
                "learn rate": f"{lr:.2e}",
                "batch size": args.batch_size,
                "slice rows": args.slice_rows,
                "profile": args.profile,
                "sampling ratio": args.sample,
            }
            logging.info(f"epoch={epoch} loss={avg:.6f} hyperparam={hyperparam}")
            logging.info(f"epoch={epoch} accuracy={avg_acc:.6f}")
            logging.info(f"epoch={epoch} mae={avg_mae:.6f}")
            if args.sparsity:
                zeros = float(zero_sum) / max(count, 1)
                print(f"epoch {epoch} zeros {zeros:.1%}")
                logging.info(f"epoch={epoch} zeros={zeros:.6f}")
            if args.model and (args.sample or avg < best):  # sampled loss: not comparable
                best = avg
                save_bin(model, args.model)  # latents, so a resume keeps sub-LSB progress
    except KeyboardInterrupt:
        if tqdm and bar is not None:
            bar.close()
        print("\nStopping")
        sys.exit(130 if os.name != "nt" else 1)  # 130 = 128 + SIGINT


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", nargs="?", help="h5 dataset path")
    p.add_argument("-b", "--batch-size", type=int, default=16384)
    p.add_argument("--slice-rows", type=int, default=64, help="rows per random batch slice")
    p.add_argument("-e", "--epochs", type=int, default=100)
    p.add_argument("-m", "--model", help="output weights.bin checkpoint path (best loss)")
    # Defaults below are tuned for SGD (--optimizer sgd). For adam/amsgrad use a
    # much smaller --learn-rate (e.g. 1e-4) and lower --momentum (~0.5).
    p.add_argument("-r", "--learn-rate", type=float, default=1e-2)
    p.add_argument("-o", "--export", help="export weights.bin and exit")
    p.add_argument("-q", "--quant-round", action="store_true", help="QAT, on-grid export")
    p.add_argument("-s", "--outcome-smoothing", type=float, default=0.025)
    p.add_argument("-d", "--decay", type=float)
    p.add_argument("--sparsity", type=float, default=0.0, help="L1 penalty weight on activations (0 = off)")
    p.add_argument("--move-grad", type=float, default=0.0, help="extra gradient on the moved piece's inputs (0 = off)")
    p.add_argument("-L", "--logfile", default="train_torch.log")
    p.add_argument("--import-file", help="load weights.bin to continue training")
    p.add_argument("--optimizer", choices=["sgd", "adam", "amsgrad"], default="sgd")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--nesterov", action="store_true")
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--clip-eval", type=int)
    p.add_argument("--outcome-weight", type=float, default=0.1)
    p.add_argument("--outcome-scale", type=float, help="pred-side sigmoid scale (default: fitted), targets use sidecar S")
    p.add_argument("--loss-mae", action="store_true")
    p.add_argument("--loss-bce", action="store_true")
    p.add_argument("--loss-blend", action="store_true")
    p.add_argument("--loss-power", type=float, default=2.0, help="error exponent of the default loss")
    p.add_argument("--huber-delta", type=float, default=1.5)
    p.add_argument("--focal-gamma", type=float, default=0.0, help="focal modulation of the outcome loss term (0 = off)")
    p.add_argument("--profile", help="JSON dataset profile with per-bucket label scale ratios")
    p.add_argument("--alt-profile-dir", help="read <file>.profile.json here first, else next to data")
    p.add_argument("--sample", type=float)
    p.add_argument("-F", "--filter", type=int, help="drop positions with |eval| >= this (centipawns)")
    p.add_argument("--no-capture", action="store_true", help="exclude positions whose move is a capture")
    p.add_argument("--mem-limit", type=int, default=0, help="GPU memory limit in MB (0 = unlimited)")
    p.add_argument("--schedule", action="store_true")
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--sched-threshold", type=float, help="min relative improvement (default: from learn rate)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ncols", type=int, default=120, help="progress bar width (0 = auto/full terminal)")
    p.add_argument("--log-every", type=float, default=30, help="seconds between status lines when tqdm is missing")
    p.add_argument("--ema", type=int, default=0, help="progress display EMA horizon, in batches (0 = epoch average)")
    p.add_argument("--gpu", dest="gpu", action="store_true", default=True)
    p.add_argument("--no-gpu", dest="gpu", action="store_false")
    p.add_argument("--no-data-parallel", action="store_true", help="use a single GPU even if several are visible")
    p.add_argument("--mixed-precision", dest="mixed_precision", action="store_true", default=True)
    p.add_argument("--no-mixed-precision", dest="mixed_precision", action="store_false")
    p.add_argument("--show-scale", action="store_true", help="show AMP GradScaler scale in progress bar")
    p.add_argument("--show-layers", action="store_true", help="print per-layer shapes and parameter counts")
    args = p.parse_args()

    if not args.input and not args.export:
        p.error("input dataset required (or use --export)")
    if args.focal_gamma < 0:
        p.error("--focal-gamma must be >= 0")
    if args.loss_power < 1:
        p.error("--loss-power must be >= 1")
    if args.sparsity < 0:
        p.error("--sparsity must be >= 0")
    if args.move_grad < 0:
        p.error("--move-grad must be >= 0")
    if not 0 < args.slice_rows <= args.batch_size or args.batch_size % args.slice_rows:
        p.error("--slice-rows must divide --batch-size")
    if args.ema < 0:
        p.error("--ema must be >= 0")
    if sum((args.loss_mae, args.loss_bce, args.loss_blend)) > 1:
        p.error("--loss-mae, --loss-bce and --loss-blend are mutually exclusive")
    if args.alt_profile_dir and not os.path.isdir(args.alt_profile_dir):
        p.error(f"--alt-profile-dir: {args.alt_profile_dir} not found")
    main(args)

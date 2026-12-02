#!/usr/bin/env python3
import argparse

import h5py
import numpy as np
import torch

import train_torch as tt

HALF = tt.ACCUMULATOR_SIZE // 2
BLOCK = 4  # bytes per int32 block in the engine's sparse dot
SEED = 0   # rows are sampled uniformly; fixed seed keeps the output reproducible


def load_rows(path, n):
    with h5py.File(path, "r") as hf:
        data = hf["data"]
        if data.shape[0] <= n:
            return data[:, :13].astype(np.int64)
        idx = np.sort(np.random.default_rng(SEED).choice(data.shape[0], n, replace=False))
        # one read per row: h5py fancy indexing is superlinear in the index count
        return np.stack([data[i, :13] for i in idx]).astype(np.int64)


@torch.no_grad()
def zero_products(model, rows, batch_size=4096):
    """
    Run the positions (rows) through the accumulator, for both the white and black views.
    Build the pairwise product bytes per view (the bytes the engine packs into blocks).
    Return a boolean table: one row per pos. per view, one column per product, True where that byte is 0.
    """
    zeros = []
    for i in range(0, len(rows), batch_size):
        acc_w, acc_b = model.accumulator(torch.from_numpy(rows[i : i + batch_size]), quant=True)
        for acc in (acc_w, acc_b):
            zeros.append((tt.fake_floor(tt.pairwise(acc), tt.Q_ACT) == 0).numpy())
    return np.concatenate(zeros)


# swap neurons between blocks, best swap first, while the all-zero block count grows
@torch.no_grad()
def refine(z):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Z = torch.from_numpy(z).to(dev, torch.float32)
    n = z.shape[1]
    slot = torch.arange(n, device=dev)
    P = slot.clone()
    same = slot[:, None] // BLOCK == slot[None, :] // BLOCK
    others = torch.tensor([[k for k in range(BLOCK) if k != j] for j in range(BLOCK)], device=dev)

    # G[s, x]: samples where the other slots in s's block and neuron x are all zero
    def gains(blocks):
        cols = Z[:, P.view(-1, BLOCK)[blocks]]
        return cols[:, :, others].prod(3).flatten(1).T @ Z

    G = gains(slot[: n // BLOCK])
    while True:
        H = G[:, P]
        d = H.diagonal()
        delta = (H + H.T - d[:, None] - d[None, :]).masked_fill(same, -1)
        u, v = divmod(int(delta.argmax()), n)
        if delta[u, v] <= 0:
            return P.cpu().numpy()
        P[[u, v]] = P[[v, u]]
        blocks = torch.tensor([u // BLOCK, v // BLOCK], device=dev)
        G[(blocks[:, None] * BLOCK + slot[:BLOCK]).flatten()] = gains(blocks)


def zero_blocks(z):
    return z.reshape(len(z), -1, BLOCK).all(axis=2).mean()


@torch.no_grad()
def permute(model, perm):
    cols = torch.from_numpy(np.concatenate([perm, perm + HALF]))
    w, b = model.hidden_1a.weight, model.hidden_1a.bias
    w.copy_(w[:, cols])
    b.copy_(b[cols])
    w2 = model.hidden_2.weight
    w2.copy_(w2[:, cols, :])


def main():
    p = argparse.ArgumentParser(
        description=f"Reorder the accumulator neurons so that zero activations share {BLOCK}-byte blocks"
    )
    p.add_argument("input", help="weights.bin")
    p.add_argument("data", help="h5 dataset to sample positions from")
    p.add_argument("output", help="reordered weights.bin")
    p.add_argument("-n", "--rows", type=int, default=65536)
    args = p.parse_args()

    model = tt.NNUE()
    tt.load_bin(model, args.input)
    model.eval()

    rows = load_rows(args.data, args.rows)
    z = zero_products(model, rows)

    perm = refine(z)
    assert sorted(perm) == list(range(HALF))
    print(f"all-zero {BLOCK}-byte blocks: {zero_blocks(z):.1%} before, {zero_blocks(z[:, perm]):.1%} after")

    sample = torch.from_numpy(rows[:4096])
    with torch.no_grad():
        ref = model(sample)
    permute(model, perm)
    with torch.no_grad():
        assert torch.equal(model(sample), ref), "eval changed"
    tt.save_bin(model, args.output)


if __name__ == "__main__":
    main()

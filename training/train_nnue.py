"""
Trains the NNUE evaluator.

Network ("NNU2"):
    feature transformer: king-bucketed piece-square inputs -> H, shared weights,
        evaluated from the side to move's and the opponent's perspective. Each
        perspective sees the board with its own king; if that king is on files e-h
        the board is mirrored left-right, and the king's square picks one of
        `n_kb` input buckets (KB_LAYOUT), so the same piece placement can mean
        different things depending on where the king stands.
    output: SCReLU(concat(us, them)) -> 1, with one of 8 output buckets chosen by
        the number of pieces on the board (opening / middlegame / endgame get their
        own final layer).
    `--arch v1` gives the original 768 -> 2x512 -> 1 net (1 bucket, no mirroring);
    `--arch ob` is v1 plus the 8 material output buckets (no king buckets, no mirroring).
    `--arch mirror` is ob plus horizontal mirroring (still one king bucket);
    `--arch kb` is mirror plus the 6 king buckets of the v2 layout, trained with a factoriser.

Targets: sigmoid(stockfish_cp / 400), blended with the game result where known
(positions from real games, see label_fens.py):  t = L * eval + (1 - L) * result.

The dataset lives in host RAM (~37 bytes per position); a loader thread gathers each
shuffled batch into pinned memory and copies it to the GPU. Only the validation slice
is kept on the GPU.

Loss: |sigmoid(pred) - target| ** power (power 2 = squared error).

Usage:  python training/train_nnue.py --epochs 30
Writes: data/nnue_ckpt.pt (resumable) and assets/nnue.bin (quantized, for C++)
"""

import argparse
import math
import os
import queue
import struct
import threading
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCALE = 400.0
QA = 255          # feature transformer quantization
CLIP = 1.98       # keeps quantized accumulators far from int16 overflow

# King-bucket layout over the 32 squares a1-d8 (after mirroring), index = rank * 4 + file.
KB_LAYOUTS = {
    "v1": [0] * 32,
    "v2": [0, 0, 1, 1,          # rank 1: castled-queenside side | centre
           2, 2, 3, 3,          # rank 2
           4, 4, 4, 4, 4, 4, 4, 4,          # ranks 3-4
           5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],  # ranks 5-8
}


class NNUE(torch.nn.Module):
    """With `factor`, the table has 768 extra shared rows (the factoriser) that every
    piece-square feature also activates, whatever the king bucket, so rarely seen buckets
    still learn from all positions. The export folds them into each bucket's rows."""

    def __init__(self, hidden, n_kb, n_ob, factor=False):
        super().__init__()
        self.n_kb = n_kb
        self.n_feat = n_kb * 768
        self.factor = factor
        self.pad = self.n_feat + (768 if factor else 0)
        self.ft = torch.nn.EmbeddingBag(self.pad + 1, hidden, mode="sum", padding_idx=self.pad)
        self.ft_bias = torch.nn.Parameter(torch.zeros(hidden))
        self.out = torch.nn.Linear(2 * hidden, n_ob)
        with torch.no_grad():
            self.ft.weight.normal_(0, 0.05)
            if factor:
                self.ft.weight[: self.n_feat].zero_()   # buckets start as the shared weights
            self.ft.weight[self.pad].zero_()

    def forward(self, idx_us, idx_them, obucket):
        us = torch.clamp(self.ft(idx_us) + self.ft_bias, 0, 1) ** 2
        them = torch.clamp(self.ft(idx_them) + self.ft_bias, 0, 1) ** 2
        out = self.out(torch.cat([us, them], dim=1))
        ob = obucket.clamp(max=out.shape[1] - 1)   # 1-bucket (v1) nets: always bucket 0
        return out.gather(1, ob.unsqueeze(1)).squeeze(1)

    def clip(self):
        for p in self.parameters():
            p.data.clamp_(-CLIP, CLIP)
        if self.factor:
            # keep each bucket's exported weight (bucket + shared) inside the clip range
            w = self.ft.weight.data
            fac = w[self.n_feat:self.pad]
            b = w[: self.n_feat].view(self.n_kb, 768, -1)
            b.copy_((b + fac).clamp_(-CLIP, CLIP) - fac)
        self.ft.weight.data[self.pad].zero_()

    def bucket_weights(self):
        """The [n_kb * 768, hidden] feature weights the engine uses (factoriser folded in)."""
        w = self.ft.weight.detach()
        if not self.factor:
            return w[: self.n_feat]
        fac = w[self.n_feat:self.pad]
        return (w[: self.n_feat].view(self.n_kb, 768, -1) + fac).reshape(self.n_feat, -1)


def make_features(packed, stm, layout, mirror, n_feat, factor=False, pad=None):
    """packed [B,32] uint8 on GPU, stm [B] (1 = white). Returns feature indices [B,64]
    ([B,128] with the factoriser: bucket features, then shared ones at n_feat + ...)
    for the side to move and the opponent, and the output bucket per sample."""
    pad = n_feat if pad is None else pad
    lo = (packed & 15).long()
    hi = (packed >> 4).long()
    pc = torch.stack([lo, hi], dim=2).reshape(-1, 64)               # [B,64], a1 = 0
    sq = torch.arange(64, device=packed.device).expand_as(pc)
    occ = pc > 0
    t = (pc - 1).clamp(min=0) % 6
    col = (pc - 1).clamp(min=0) // 6                                # 0 white, 1 black
    wk = (pc == 6).float().argmax(1, keepdim=True)
    bk = (pc == 12).float().argmax(1, keepdim=True)

    def persp(is_white):
        ks = wk if is_white else bk ^ 56
        s = sq if is_white else sq ^ 56
        rel = col if is_white else 1 - col
        if mirror:
            m = ((ks & 7) >= 4).long()
            ks = ks ^ (7 * m)
            s = s ^ (7 * m)
        bucket = layout[(ks >> 3) * 4 + (ks & 3)]   # files e-h only occur unmirrored (1 bucket)
        base = rel * 384 + t * 64 + s
        idx = torch.where(occ, bucket * 768 + base, pad)
        if factor:
            idx = torch.cat([idx, torch.where(occ, n_feat + base, pad)], dim=1)
        return idx

    iw, ib = persp(True), persp(False)
    white = (stm == 1).unsqueeze(1)
    ob = ((occ.sum(1) - 2) // 4).clamp(0, 7)
    return torch.where(white, iw, ib), torch.where(white, ib, iw), ob


def export(model, path, hidden, layout, mirror, n_ob):
    """Little-endian layout read by src/nnue.hpp:
       'NNU2', int32 hidden, int32 n_kb, int32 n_ob, uint8 mirror, uint8 layout[32],
       int16 ft_weight[n_kb*768][hidden] (x QA), int16 ft_bias[hidden] (x QA),
       float out_weight[n_ob][2*hidden], float out_bias[n_ob]."""
    n_kb = max(layout) + 1
    ftw = model.bucket_weights().cpu()
    with open(path, "wb") as f:
        f.write(b"NNU2")
        f.write(struct.pack("<iiiB", hidden, n_kb, n_ob, 1 if mirror else 0))
        f.write(bytes(layout))
        f.write(torch.round(ftw * QA).to(torch.int16).numpy().astype("<i2").tobytes())
        f.write(torch.round(model.ft_bias.detach().cpu() * QA).to(torch.int16).numpy().astype("<i2").tobytes())
        f.write(model.out.weight.detach().cpu().numpy().astype("<f4").tobytes())
        f.write(model.out.bias.detach().cpu().numpy().astype("<f4").tobytes())


def dir_size(d):
    # a generator stopped mid-write can leave the files a record apart: use the common length
    sizes = [os.path.getsize(os.path.join(d, "stm.u8")), os.path.getsize(os.path.join(d, "boards.u8")) // 32,
             os.path.getsize(os.path.join(d, "scores.i16")) // 2]
    rp = os.path.join(d, "results.u8")
    if os.path.exists(rp):
        sizes.append(os.path.getsize(rp))
    return min(sizes)


def read_into(path, out):
    """Fills the numpy array `out` from the start of a file, without a temporary copy."""
    with open(path, "rb") as f:
        f.readinto(memoryview(out).cast("B"))


def load_all(dirs):
    """Reads every source straight into one preallocated array per field (so peak RAM is
    the dataset itself, ~36 bytes per position)."""
    sizes = [dir_size(d) for d in dirs]
    n = sum(sizes)
    boards = np.empty((n, 32), np.uint8)
    scores = np.empty(n, np.int16)
    stm = np.empty(n, np.uint8)
    results = np.full(n, 255, np.uint8)
    at = 0
    for d, k in zip(dirs, sizes):
        read_into(os.path.join(d, "boards.u8"), boards[at:at + k])
        read_into(os.path.join(d, "scores.i16"), scores[at:at + k])
        read_into(os.path.join(d, "stm.u8"), stm[at:at + k])
        rp = os.path.join(d, "results.u8")
        if os.path.exists(rp):
            read_into(rp, results[at:at + k])
        at += k
    return boards, scores, stm, results


class Loader:
    """Gathers shuffled training batches from host RAM on a background thread into a ring of
    pinned buffers and ships them to the GPU asynchronously, so the dataset size is bounded
    by host RAM rather than GPU memory."""

    def __init__(self, boards, stm, target, pool, batch, dev, start_step, total_steps, nbuf=4):
        self.boards, self.stm, self.target = boards, stm, target
        self.pool, self.batch, self.dev = pool, batch, dev
        self.steps_per_epoch = len(pool) // batch
        self.bufs = [(torch.empty((batch, 32), dtype=torch.uint8).pin_memory(),
                      torch.empty(batch, dtype=torch.uint8).pin_memory(),
                      torch.empty(batch, dtype=torch.float32).pin_memory()) for _ in range(nbuf)]
        self.events = [None] * nbuf
        self.free, self.ready = queue.Queue(), queue.Queue()
        for i in range(nbuf):
            self.free.put(i)
        self.thread = threading.Thread(target=self.run, args=(start_step, total_steps), daemon=True)
        self.thread.start()

    def run(self, step, total):
        rng = np.random.default_rng(step)
        order = None
        while step < total:
            k = step % self.steps_per_epoch
            if order is None or k == 0:
                rng.shuffle(self.pool)
                order = torch.from_numpy(self.pool)
            idx = order[k * self.batch:(k + 1) * self.batch]
            i = self.free.get()
            if self.events[i] is not None:
                self.events[i].synchronize()      # the previous copy out of this buffer is done
            b, s, t = self.bufs[i]
            torch.index_select(self.boards, 0, idx, out=b)
            torch.index_select(self.stm, 0, idx, out=s)
            torch.index_select(self.target, 0, idx, out=t)
            self.ready.put(i)
            step += 1

    def next(self):
        i = self.ready.get()
        b, s, t = (x.to(self.dev, non_blocking=True) for x in self.bufs[i])
        ev = torch.cuda.Event()
        ev.record()
        self.events[i] = ev
        self.free.put(i)
        return b, s, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=[os.path.join(ROOT, "data"), os.path.join(ROOT, "data", "games_labeled")])
    ap.add_argument("--arch", choices=["v1", "ob", "mirror", "kb", "v2"], default="v2")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--epochs", type=float, default=30)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wdl", type=float, default=0.3, help="weight of the game result where known")
    ap.add_argument("--power", type=float, default=2.0, help="loss exponent (2 = squared error)")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads for batch gathering")
    ap.add_argument("--val", type=int, default=500_000)
    ap.add_argument("--out", default=os.path.join(ROOT, "assets", "nnue.bin"))
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "data", "nnue_ckpt.pt"))
    args = ap.parse_args()

    dev = torch.device("cuda")
    torch.set_num_threads(args.threads)
    layout_list = KB_LAYOUTS["v2" if args.arch in ("v2", "kb") else "v1"]
    mirror = args.arch in ("mirror", "v2", "kb")
    factor = args.arch == "kb"
    n_ob = 1 if args.arch == "v1" else 8
    n_kb = max(layout_list) + 1
    layout = torch.tensor(layout_list, device=dev)

    dirs = [d for d in args.data if os.path.exists(os.path.join(d, "stm.u8"))]
    boards, scores, stm, results = load_all(dirs)
    n = len(stm)
    print(f"{n:,} positions from {len(dirs)} source(s); {int((results != 255).sum()):,} with game results",
          flush=True)

    # Targets are built in place in chunks (a whole-array np.where would need several
    # temporaries of 4-8 bytes per position).
    target = np.empty(n, np.float32)
    for i in range(0, n, 1 << 24):
        j = min(n, i + (1 << 24))
        white = stm[i:j] == 1
        cp = scores[i:j].astype(np.float32)
        ev = 1 / (1 + np.exp(-np.where(white, cp, -cp) / SCALE))
        res = results[i:j]
        res_stm = np.where(white, res / 2, 1 - res / 2)
        target[i:j] = np.where(res != 255, (1 - args.wdl) * ev + args.wdl * res_stm, ev)
    del results

    # A fixed random validation slice (seed 0) goes to the GPU; the rest is the training pool.
    nv = args.val
    perm = np.random.default_rng(0).permutation(n).astype(np.int32)
    val_idx, pool = np.sort(perm[:nv]), perm[nv:]
    del perm
    train_n = len(pool)
    val_white = stm[val_idx] == 1
    val_cp = np.where(val_white, scores[val_idx], -scores[val_idx].astype(np.int32)).astype(np.float32)
    boards_v = torch.from_numpy(boards[val_idx]).to(dev)
    stm_v = torch.from_numpy(stm[val_idx]).to(dev)
    cp_stm = torch.from_numpy(val_cp).to(dev)
    eval_t = torch.sigmoid(cp_stm / SCALE)
    del scores, val_idx, val_white, val_cp
    boards_c, stm_c, target_c = torch.from_numpy(boards), torch.from_numpy(stm), torch.from_numpy(target)
    model = NNUE(args.hidden, n_kb, n_ob, factor).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps_per_epoch = train_n // args.batch
    total_steps = int(args.epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))

    step = 0
    if os.path.exists(args.ckpt):
        st = torch.load(args.ckpt, map_location=dev)
        if st.get("arch") == args.arch:
            model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
            step = st["step"]
            print(f"resumed at step {step}")

    def validate():
        # always squared error against the eval, whatever --power is, so runs stay comparable
        model.eval()
        tot, mae = 0.0, 0.0
        with torch.no_grad():
            for i in range(0, nv, 65536):
                j = min(nv, i + 65536)
                us, them, ob = make_features(boards_v[i:j], stm_v[i:j], layout, mirror, model.n_feat, factor, model.pad)
                p = model(us, them, ob)
                tot += ((torch.sigmoid(p) - eval_t[i:j]) ** 2).sum().item()
                mae += (p * SCALE - cp_stm[i:j]).clamp(-SCALE * 4, SCALE * 4).abs().sum().item()
        model.train()
        return tot / nv, mae / nv

    print(f"arch {args.arch}: {n_kb} king buckets, {n_ob} output buckets, hidden {args.hidden}; "
          f"{total_steps:,} steps ({args.epochs} epochs of {steps_per_epoch:,}); loss power {args.power}",
          flush=True)
    t0 = time.time()
    run, run_n = 0.0, 0
    loader = Loader(boards_c, stm_c, target_c, pool, args.batch, dev, step, total_steps)
    while step < total_steps:
        b, s, t = loader.next()
        us, them, ob = make_features(b, s, layout, mirror, model.n_feat, factor, model.pad)
        pred = model(us, them, ob)
        loss = (torch.sigmoid(pred) - t).abs().pow(args.power).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        model.clip()
        if step % 100 == 0:
            run += loss.item(); run_n += 1
        step += 1

        if step % 2000 == 0 or step == total_steps:
            vl, err = validate()
            print(f"step {step:,}/{total_steps:,}  epoch {step / steps_per_epoch:.2f}  "
                  f"train {run / max(1, run_n):.5f}  val(eval) {vl:.5f}  |err| {err:.0f}cp  "
                  f"lr {sched.get_last_lr()[0]:.2e}  {(time.time() - t0) / 60:.1f} min", flush=True)
            run, run_n = 0.0, 0
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step, "arch": args.arch}, args.ckpt)
            export(model, args.out, args.hidden, layout_list, mirror, n_ob)

    print(f"done; wrote {args.out}")


if __name__ == "__main__":
    main()

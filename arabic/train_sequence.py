"""Train the continuous spelling model on synthetic sequences (arabic.synth).

    python -m arabic.train_sequence                 # ~30 min on an RTX 4070 laptop
    python -m arabic.train_sequence --style tilawah # Indonesian Quran signing -> spelling_tcn_tilawah.pt

Every batch is generated on the fly from the hands of the training signers, so the model never
sees the same sequence twice. The validation sequences are built from the validation signers'
hands (people never used for training) and pick the best checkpoint; the test signers are kept
for arabic.continuous_eval.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from recognition.common import PROJECT_DIR

from .quran import QURAN_DIR, Quran
from .sequence import MOTION_DIM, SpellingModel, greedy_segments, sequence_features
from .synth import (CACHE_DIR, HandBank, Passages, TilawahPassages, render, render_tilawah, training_signs,
                    training_signs_tilawah)

CKPT_DIR = PROJECT_DIR / "checkpoints" / "arabic"


def generator(cache, quran_dir, part, style):
    """A function rng -> one synthetic training sequence, in the ArSL style (written letters, any
    tempo) or the tilawah style (arabic.tilawah: signs as pronounced, vowels drawn by the arm)."""
    bank = HandBank(cache, part)
    if style == "tilawah":
        passages = TilawahPassages(quran_dir)
        return lambda rng: render_tilawah(training_signs_tilawah(passages, bank.classes, rng), bank, rng)
    passages = Passages(Quran(quran_dir))
    return lambda rng: render(*training_signs(passages, bank.classes, rng), bank, rng)


class SyntheticSequences(IterableDataset):
    def __init__(self, cache, quran_dir, part, seed, style="arsl"):
        self.cache, self.quran_dir, self.part, self.seed, self.style = cache, quran_dir, part, seed, style

    def __iter__(self):
        info = get_worker_info()
        rng = random.Random(self.seed + 1_000_003 * (info.id if info else 0))
        make = generator(self.cache, self.quran_dir, self.part, self.style)
        while True:
            yield make(rng)


def collate(samples):
    T = max(len(s["present"]) for s in samples)
    B = len(samples)
    image, world = np.zeros((B, T, 21, 3), np.float32), np.zeros((B, T, 21, 3), np.float32)
    present = np.zeros((B, T), bool)
    frame_target = np.full((B, T), -100, np.int64)  # -100: padding, ignored
    for b, s in enumerate(samples):
        n = len(s["present"])
        image[b, :n], world[b, :n], present[b, :n] = s["image"], s["world"], s["present"]
        frame_target[b, :n] = s["frame_label"] + 1  # transition (-1) -> blank (0)
    return {"image": torch.from_numpy(image), "world": torch.from_numpy(world), "present": torch.from_numpy(present),
            "frame_target": torch.from_numpy(frame_target),
            "targets": torch.from_numpy(np.concatenate([s["target"] for s in samples]) + 1),
            "target_lengths": torch.tensor([len(s["target"]) for s in samples]),
            "input_lengths": torch.tensor([len(s["present"]) for s in samples]),
            "rate": torch.tensor([s["rate"] for s in samples])}


def edit_distance(a, b):
    a, b = [int(x) for x in a], [int(y) for y in b]
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def fixed_set(cache, quran_dir, part, n, seed, style="arsl"):
    rng = random.Random(seed)
    make = generator(cache, quran_dir, part, style)
    return [make(rng) for _ in range(n)]


@torch.no_grad()
def letter_error_rate(model, samples, device, batch_size=64):
    model.eval()
    errors = total = 0
    for i in range(0, len(samples), batch_size):
        batch = collate(samples[i:i + batch_size])
        feats = sequence_features(batch["image"].to(device), batch["world"].to(device), batch["present"].to(device),
                                  fingers=model.fingers)
        logits = model(feats)
        for b, s in enumerate(samples[i:i + batch_size]):
            n = len(s["present"])
            found = [seg.label for seg in greedy_segments(logits[b, :n])]
            errors += edit_distance(found, list(s["target"]))
            total += len(s["target"])
    model.train()
    return errors / total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", default=str(CACHE_DIR))
    parser.add_argument("--quran", default=str(QURAN_DIR))
    parser.add_argument("--out", default=str(CKPT_DIR))
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--frame-loss", type=float, default=0.3, help="weight of the per-frame loss next to CTC")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--no-transfer", action="store_true", help="start the frame encoder from scratch")
    parser.add_argument("--encoder-lr", type=float, default=0.0,
                        help="learning rate of the frame encoder relative to the rest (0: frozen, the default; "
                             "fine-tuning it overfits the training hands)")
    parser.add_argument("--frame-input", choices=("posteriors", "embedding"), default="posteriors",
                        help="what each frame gives the temporal layers (see arabic.sequence.SpellingModel)")
    parser.add_argument("--gpu-memory", type=float, default=0.6, help="share of the GPU memory this run may use")
    parser.add_argument("--style", choices=("arsl", "tilawah"), default="arsl",
                        help="arsl: written letters at any tempo (spelling_tcn.pt); tilawah: the Indonesian "
                             "Quran sign standard, tempo and vowel movements of real signers "
                             "(spelling_tcn_tilawah.pt, with the finger speed as an extra input)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        # Sequences vary in length, which fragments PyTorch's memory cache. On Windows, a process that
        # outgrows the GPU memory spills into system RAM and slows to a crawl: cap it instead, so the
        # cache is freed and reused.
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory)
    out = Path(args.out)
    mlp = torch.load(out / "landmark_mlp.pt", map_location="cpu")
    classes = list(mlp["classes"])
    assert classes == HandBank(args.cache, "val").classes

    name = "spelling_tcn.pt" if args.style == "arsl" else f"spelling_tcn_{args.style}.pt"
    model = SpellingModel(len(classes), frame_input=args.frame_input,
                          motion_dim=MOTION_DIM + (args.style == "tilawah"))
    if not args.no_transfer:
        model.init_from_mlp(mlp["model"])
    elif args.encoder_lr == 0:
        args.encoder_lr = 1.0  # a random encoder cannot stay frozen
    model.to(device)
    encoder = [p for n, p in model.named_parameters() if n.startswith("frame.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("frame.")]
    if args.encoder_lr > 0:
        groups = [{"params": encoder, "lr": args.lr * args.encoder_lr}, {"params": rest, "lr": args.lr}]
    else:  # frozen: the frame encoder keeps what the static model learned from real photos.
        # Its dropout stays on while training: the static model knows the training hands too well,
        # and the noise makes its outputs closer to what it gives for people it has never seen.
        for p in encoder:
            p.requires_grad_(False)
        groups = [{"params": rest, "lr": args.lr}]
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[g["lr"] for g in groups],
                                                    total_steps=args.steps, pct_start=0.05)

    print("building the validation set (validation signers)...")
    val = fixed_set(args.cache, args.quran, "val", 400, seed=12345, style=args.style)
    loader = DataLoader(SyntheticSequences(args.cache, args.quran, "train", args.seed, args.style),
                        batch_size=args.batch_size,
                        collate_fn=collate, num_workers=args.workers, persistent_workers=args.workers > 0,
                        prefetch_factor=4 if args.workers else None)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters | receptive field "
          f"{model.receptive_field} frames | {device} | val LER before training {letter_error_rate(model, val, device):.1%}")

    best, history, start, running = 1.0, [], time.time(), []
    for step, batch in enumerate(loader, 1):
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        feats = sequence_features(b["image"], b["world"], b["present"], fingers=model.fingers)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(feats)
        logits = logits.float()
        ctc = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1), b["targets"], b["input_lengths"], b["target_lengths"],
                         blank=0, zero_infinity=True)
        frame = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b["frame_target"].reshape(-1),
                                ignore_index=-100, label_smoothing=0.05)
        loss = ctc + args.frame_loss * frame
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        running.append((ctc.item(), frame.item()))
        if step % 250 == 0 and step % args.eval_every:
            print(f"step {step:6d} | ctc {np.mean([r[0] for r in running[-250:]]):.3f} | {time.time() - start:.0f}s",
                  flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ler = letter_error_rate(model, val, device)
            c, f = np.mean(running, 0)
            running = []
            history.append({"step": step, "ctc": float(c), "frame": float(f), "val_ler": ler})
            mark = ""
            if ler < best:
                best, mark = ler, "  *"
                torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "config": model.config, "classes": classes, "val_ler": float(ler), "step": step},
                           out / name)
            print(f"step {step:6d} | ctc {c:.3f} frame {f:.3f} | val letter error rate {ler:.2%}{mark} | "
                  f"{time.time() - start:.0f}s", flush=True)
        if step >= args.steps:
            break

    (out / name.replace("spelling_tcn", "metrics_sequence").replace(".pt", ".json")).write_text(json.dumps({"best_val_ler": best, "history": history,
                                                           "args": vars(args)}, indent=2), encoding="utf-8")
    print(f"best validation letter error rate {best:.2%} -> {out / name}")


if __name__ == "__main__":
    main()

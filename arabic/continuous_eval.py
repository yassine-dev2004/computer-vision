"""Evaluate continuous spelling (no holding) against the no-training baseline.

    python -m arabic.continuous_eval

1. Synthetic sequences from the 12 test signers' hands (never used for training), at fixed speeds:
   letter error rate (edit distance / letters) of
     baseline       the static landmark model on every frame, a letter taken after 3 stable frames
     model          the sequence model (arabic.sequence) on the whole recording
     model+static   its letters, with probabilities averaged with the static model's (what the app uses)
     live           model+static fed frame by frame, as in the webcam app (letters passed on 0.45 s late)
2. The whole revision aid on the surahs of arabic.simulate, with mistakes injected at 0 / 5 / 10 %:
   letters spelled continuously -> model -> corrector. Same counts as arabic.simulate.
3. Semi-real: real KArSL letter clips (signer 2, test clips) chained into the verses of short surahs,
   at their own pace and twice as fast. Real hands, real camera, real detector noise; but the clips
   are cut, so there are no real transitions, and signer 2's photos were used to train the static
   model (not the sequence model). ة and ئ are left out (KArSL signs them with a movement).
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from recognition.common import HAND_MODEL, PROJECT_DIR
from recognition.features import LandmarkMLP, landmark_features

from .corrector import Corrector
from .letters import KARSL_EXCLUDED, KARSL_SIGNS
from .quran import QURAN_DIR, Quran
from .sequence import CORRECTOR_OPTIONS, ContinuousSpeller, load_model, static_segments, transcribe
from .simulate import SURAHS, recite, score, signed_letter, summary
from .synth import CACHE_DIR, HandBank, Passages, render, spell
from .train_sequence import edit_distance

CKPT_DIR = PROJECT_DIR / "checkpoints" / "arabic"
KARSL_DIR = Path.home() / "datasets" / "arabic" / "karsl" / "signer02" / "test"
RATES = (1.5, 2.5, 3.5, 4.5)


class Static:
    """The static landmark MLP applied frame by frame (the baseline)."""

    def __init__(self, path, device):
        ck = torch.load(path, map_location=device)
        self.mlp = LandmarkMLP(**ck["config"]).to(device).eval()
        self.mlp.load_state_dict(ck["model"])
        self.device = device

    @torch.no_grad()
    def probs(self, image, world, present):
        p = self.mlp(landmark_features(torch.as_tensor(image, device=self.device),
                                       torch.as_tensor(world, device=self.device))).softmax(-1).cpu().numpy()
        p[~present] = 0
        return p


def methods(model, static, device):
    """name -> function(sequence) -> letters found (Segments; their probabilities go to the corrector)."""
    return {
        "baseline": lambda s: static_segments(static.probs(s["image"], s["world"], s["present"]), s["present"],
                                              min_frames=3),
        "model": lambda s: transcribe(model, s["image"], s["world"], s["present"], device),
        "model+static": lambda s: transcribe(model, s["image"], s["world"], s["present"], device,
                                             static.probs(s["image"], s["world"], s["present"])),
    }


def read(segments):
    """The letters the corrector will see: the top class of each token."""
    return [int(np.argmax(g.probs)) for g in segments]


def streamed(model, static, s, device):
    """Feed a sequence frame by frame to the live wrapper (with fusion) -> letters (class indices)."""
    speller = ContinuousSpeller(model, device)
    probs = static.probs(s["image"], s["world"], s["present"])
    out = []
    for t in range(len(s["present"])):
        lm = (s["image"][t], s["world"][t], probs[t]) if s["present"][t] else (None, None, None)
        out += speller.update(t / 30, *lm)
    out += speller.flush()
    return [int(np.argmax(p)) for p in out]


def ler(pairs):
    return sum(edit_distance(a, b) for a, b in pairs) / max(1, sum(len(b) for _, b in pairs))


# ---- 1. synthetic, by speed ---------------------------------------------------------------------
def synthetic_by_speed(model, static, bank, passages, device, n, n_live, seed=7):
    rows = []
    for rate in RATES:
        rng = random.Random(seed + int(rate * 10))
        seqs = [render(*spell(passages.sample(rng), rng), bank, rng, rate=rate) for _ in range(n)]
        row = {"letters per second": rate, "letters": int(sum(len(s["target"]) for s in seqs))}
        for name, fn in methods(model, static, device).items():
            row[name] = ler([(read(fn(s)), list(s["target"])) for s in seqs])
        row["live (model+static)"] = ler([(streamed(model, static, s, device), list(s["target"])) for s in seqs[:n_live]])
        rows.append(row)
        print(f"  {rate} letters/s: " + "  ".join(f"{k} {v:.1%}" for k, v in row.items() if isinstance(v, float)
                                                   and k != "letters per second"), flush=True)
    return rows


# ---- 2. whole revision aid ------------------------------------------------------------------------
def variants(fns):
    """(name, method, corrector options): each method with the hold mode's verdicts, plus the app's
    continuous setting (stricter "wrong")."""
    out = [(name, name, {}) for name in fns]
    return out + [("model+static, strict (app)", "model+static", CORRECTOR_OPTIONS)]


def revision_aid(model, static, bank, quran, device, rates, repeats, seed=0):
    letters = [c for c in bank.classes if len(c) == 1]
    fns = methods(model, static, device)
    out = {name: [] for name, _, _ in variants(fns)}
    for rate in rates:
        counts = {name: defaultdict(int) for name in out}
        rng = random.Random(seed)
        for _ in range(repeats):
            for surah in SURAHS:
                for key in quran.verses(surah):
                    slots = quran.slots([key])
                    signs, word_ids, truth, extras = recite(slots, letters, rng, rate)
                    if not signs:
                        continue
                    seq = render(signs, word_ids, bank, rng, rate=rng.uniform(2.0, 4.0))
                    found = {name: fn(seq) for name, fn in fns.items()}
                    for name, method, options in variants(fns):
                        c = Corrector(slots, **options)
                        for seg in found[method]:
                            c.add_sign(seg.probs, bank.classes)
                        score(c, truth, extras, counts[name])
        for name in out:
            out[name].append(summary(counts[name], rate))
        print(f"  mistakes {rate:.0%}: " + " | ".join(
            f"{name}: false alarms {out[name][-1]['false alarms / 100 correct letters']:.2f}/100, "
            f"caught {out[name][-1]['mistakes caught']:.0%} "
            f"(or repeat {out[name][-1]['caught or asked to repeat']:.0%})" for name in out), flush=True)
    return out


# ---- 3. semi-real KArSL ---------------------------------------------------------------------------
def karsl_landmarks(cache_file, letters):
    """Hand landmarks of every frame of the KArSL test clips of `letters` (cached)."""
    cache_file = Path(cache_file)
    data = dict(np.load(cache_file, allow_pickle=True))["clips"].item() if cache_file.exists() else {}
    ids = {v: k for k, v in KARSL_SIGNS.items()}
    todo = [(letter, p) for letter in letters for p in sorted((KARSL_DIR / f"{ids[letter]:04d}").glob("*.mp4"))
            if str(p) not in data]
    if todo:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        from recognition.extract import raised_hand
        print(f"  extracting landmarks from {len(todo)} KArSL clips...", flush=True)
        for letter, path in todo:
            options = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
                                                   running_mode=vision.RunningMode.VIDEO, num_hands=2)
            frames = []
            with vision.HandLandmarker.create_from_options(options) as det:
                cap = cv2.VideoCapture(str(path))
                t = 0
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    bgr = cv2.resize(bgr, (960, 540), interpolation=cv2.INTER_AREA)
                    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    res = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), t * 33 + 1)
                    t += 1
                    if res.hand_landmarks:
                        k = raised_hand(res)
                        img = np.array([[p.x * 960, p.y * 540, p.z * 960] for p in res.hand_landmarks[k]], np.float32)
                        wld = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[k]], np.float32)
                        frames.append((img, wld, True))
                    else:
                        frames.append((np.zeros((21, 3), np.float32), np.zeros((21, 3), np.float32), False))
                cap.release()
            data[str(path)] = (letter, np.stack([f[0] for f in frames]), np.stack([f[1] for f in frames]),
                               np.array([f[2] for f in frames]))
        np.savez(cache_file, clips=np.array(data, dtype=object))
    by_letter = defaultdict(list)
    for letter, img, wld, ok in data.values():
        by_letter[letter].append((img, wld, ok))
    return by_letter


def karsl_semi_real(model, static, quran, classes, device, cache_file, surahs=(1, 103, 108, 112, 113, 114), seed=3):
    idx = {c: i for i, c in enumerate(classes)}
    rng = random.Random(seed)
    verses = []
    for surah in surahs:
        for key in quran.verses(surah):
            words = [[s for s in quran.slots([key]) if s.word == w] for w in range(len(quran.words(key)))]
            words = [[s for s in w if s.optional or signed_letter(s) not in KARSL_EXCLUDED] for w in words]
            signs, _ = spell(words, rng)
            verses.append((key, signs))
    needed = sorted({s for _, signs in verses for s in signs})
    clips = karsl_landmarks(cache_file, needed)
    fns = methods(model, static, device)
    rows = []
    for speed in (1, 2):
        pairs = {name: [] for name in fns}
        false_alarms = {name: [0, 0] for name, _, _ in variants(fns)}
        n_frames = n_letters = 0
        for key, signs in verses:
            parts = [clips[s][rng.randrange(len(clips[s]))] for s in signs]
            seq = {"image": np.concatenate([p[0] for p in parts])[::speed],
                   "world": np.concatenate([p[1] for p in parts])[::speed],
                   "present": np.concatenate([p[2] for p in parts])[::speed]}
            target = [idx[s] for s in signs]
            n_frames += len(seq["present"]); n_letters += len(target)
            slots = [s for s in quran.slots([key]) if s.optional or signed_letter(s) not in KARSL_EXCLUDED]
            found = {name: fn(seq) for name, fn in fns.items()}
            for name in fns:
                pairs[name].append((read(found[name]), target))
            for name, method, options in variants(fns):
                c = Corrector(slots, **options)
                for g in found[method]:
                    c.add_sign(g.probs, classes)
                marks = c.marks()
                false_alarms[name][0] += sum(m.status in ("wrong", "missing") for m in marks if m.slot >= 0)
                false_alarms[name][1] += sum(1 for s in slots if not s.optional)
        row = {"speed": f"x{speed}", "letters per second": n_letters / (n_frames / 30), "letters": n_letters}
        for name in fns:
            row[f"{name} LER"] = ler(pairs[name])
        for name in false_alarms:
            row[f"{name} false alarms / 100 letters"] = 100 * false_alarms[name][0] / false_alarms[name][1]
        rows.append(row)
        print("  " + "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", default=str(CACHE_DIR))
    parser.add_argument("--ckpt", default=str(CKPT_DIR))
    parser.add_argument("--quran", default=str(QURAN_DIR))
    parser.add_argument("--n", type=int, default=300, help="synthetic sequences per speed")
    parser.add_argument("--n-live", type=int, default=60, help="of which also streamed frame by frame")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--skip-karsl", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = Path(args.ckpt)
    model, classes = load_model(ckpt / "spelling_tcn.pt", device)
    static = Static(ckpt / "landmark_mlp.pt", device)
    quran = Quran(args.quran)
    bank = HandBank(args.cache, "test")
    assert bank.classes == classes
    results = {}
    print("1. synthetic sequences, test signers: letter error rate")
    results["synthetic_by_speed"] = synthetic_by_speed(model, static, bank, Passages(quran), device, args.n, args.n_live)
    print("2. revision aid (corrector) on continuous spelling, test signers")
    results["revision_aid"] = revision_aid(model, static, bank, quran, device, (0.0, 0.05, 0.1), args.repeats)
    if not args.skip_karsl:
        print("3. semi-real: KArSL clips chained into verses")
        results["karsl_semi_real"] = karsl_semi_real(model, static, quran, classes, device,
                                                     Path(args.cache) / "karsl_test_clips.npz")
    (ckpt / "continuous_eval.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {ckpt / 'continuous_eval.json'}")


if __name__ == "__main__":
    main()

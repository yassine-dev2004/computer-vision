"""Synthetic continuous finger spelling ("virtualisation") for the fast Quran mode.

    python -m arabic.synth --demo synth_demo.mp4 --text "قل هو الله احد"   # watch one generated sequence
    python -m arabic.synth --demo tilawah_demo.mp4 --verse 112:1           # tilawah style (arabic.tilawah)

There is no dataset of Arabic letters spelled at normal speed, only photos of held letters. This
module turns any letter sequence into a 30 fps hand-landmark "video", the input the sequence model
(arabic.sequence) sees live from MediaPipe:

  * key poses: one real hand per letter, all from the same person when possible (HandBank);
  * transitions: every bone turns from one pose to the next (slerp of bone directions, lengths
    interpolated, joints rebuilt from the wrist), so fingers keep their length; the timing follows
    a minimum-jerk profile (slow, fast, slow), like human reaching movements;
  * a fluent signer's habits: letters held for 1-8 frames, letters only partly reached at speed,
    a bounce or slide for doubled letters, optional pauses between words, hand drifting and turning;
  * the detector's habits: jitter on every point, frames where the hand is lost (more often while
    it moves fast), hand entering and leaving the view.

The frames between two letters are labelled "transition", so the model learns what a passage
between letters looks like instead of only seeing letters. Training sequences mix correct
recitations, recitations with mistakes (letters and whole words) and random letters, so the model
reports what the hand did and does not learn the Quran by heart.
"""
import argparse
import math
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from recognition.common import split_indices

from .quran import QURAN_DIR, Quran, verse_slots
from .simulate import signed_letter
from .tilawah import Sign, tilawah_signs, uthmani

FPS = 30
CACHE_DIR = Path.home() / "datasets" / "arabic_cache"
PARENT = np.array([-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19])
LIGATURES = ("ال", "لا")
WORLD_SCALE = 0.09  # wrist to middle knuckle in metres, roughly
TRANSITION = -1     # frame label between letters and when no hand is seen


def normalize(points):
    """(N, 21, 3) -> wrist at the origin, wrist-to-middle-knuckle distance = 1 (as recognition.features)."""
    p = points - points[:, :1]
    return p / np.linalg.norm(p[:, 9], axis=-1).clip(1e-6)[:, None, None]


class HandBank:
    """Real hands holding each letter, from one part of the signer split (train / val / test).
    KArSL is left out by default: its videos are kept for the semi-real test."""

    def __init__(self, cache=CACHE_DIR, part="train", exclude_sources=("karsl",)):
        cache = Path(cache)
        index = pd.read_csv(cache / "index.csv", encoding="utf-8")
        lms = np.load(cache / "landmarks.npz")
        self.classes = sorted(index["label"].unique())
        rows = dict(zip(("train", "val", "test"), split_indices(index["group"], cache)))[part]
        rows = rows[~np.isin(index["source"].to_numpy()[rows], list(exclude_sources))]
        self.image = normalize(lms["image"][rows]).astype(np.float32)
        self.world = normalize(lms["world"][rows]).astype(np.float32)
        labels = index["label"].to_numpy()[rows]
        groups = index["group"].to_numpy()[rows]
        self.by_label = {c: np.flatnonzero(labels == c) for c in self.classes}
        self.by_group = {}
        for g in np.unique(groups):
            in_g = groups == g
            self.by_group[g] = {c: np.flatnonzero(in_g & (labels == c)) for c in self.classes}
        names = list(self.by_group)
        weights = np.sqrt([np.sum(groups == g) for g in names])  # many signers, without drowning the big sets
        self.group_names, self.group_p = names, weights / weights.sum()
        missing = [c for c in self.classes if len(self.by_label[c]) == 0]
        assert not missing, f"no hand for {missing} in the {part} part"

    def pick_group(self, rng):
        return self.group_names[np.searchsorted(np.cumsum(self.group_p), rng.random() * 0.999999)]

    def sample(self, letter, group, rng):
        """A hand of `letter`, from the same signer when that signer has one."""
        pool = self.by_group[group][letter]
        if len(pool) == 0:
            pool = self.by_label[letter]
        i = pool[rng.randrange(len(pool))]
        return self.image[i], self.world[i]


# ---- hand motion --------------------------------------------------------------------------------
def bones(points):
    """(..., 21, 3) -> unit bone directions (..., 20, 3), bone lengths (..., 20)."""
    v = points[..., 1:, :] - points[..., PARENT[1:], :]
    length = np.linalg.norm(v, axis=-1)
    return v / length.clip(1e-6)[..., None], length


def joints(directions, lengths):
    """Inverse of `bones`: rebuild the 21 joints from the wrist outwards."""
    p = np.zeros(directions.shape[:-2] + (21, 3), np.float32)
    for c in range(1, 21):
        p[..., c, :] = p[..., PARENT[c], :] + directions[..., c - 1, :] * lengths[..., c - 1, None]
    return p


def slerp(a, b, s):
    """Spherical interpolation of unit vectors a, b (20, 3) at fractions s (T,) -> (T, 20, 3)."""
    s = s[:, None, None]
    dot = np.clip(np.sum(a * b, -1), -1.0, 1.0)[None, :, None]
    omega = np.arccos(dot)
    sin = np.sin(omega)
    safe = sin > 1e-4
    wa = np.where(safe, np.sin((1 - s) * omega) / np.where(safe, sin, 1), 1 - s)
    wb = np.where(safe, np.sin(s * omega) / np.where(safe, sin, 1), s)
    out = wa * a[None] + wb * b[None]
    return out / np.linalg.norm(out, axis=-1, keepdims=True).clip(1e-6)


def interpolate(pose_a, pose_b, s):
    """Hand shapes between two poses (21, 3) at fractions s (T,): each bone turns, lengths blend."""
    (da, la), (db, lb) = bones(pose_a), bones(pose_b)
    return joints(slerp(da, db, s), (1 - s)[:, None] * la + s[:, None] * lb)


def minimum_jerk(n):
    """n fractions strictly between 0 and 1 along a minimum-jerk profile (slow, fast, slow)."""
    t = np.arange(1, n + 1) / (n + 1)
    return 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5


def rotation(yaw, roll):
    """(T,) angles -> (T, 3, 3): turn around the vertical axis, then in the image plane."""
    cy, sy, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(roll), np.sin(roll)
    z, o = np.zeros_like(yaw), np.ones_like(yaw)
    ry = np.stack([np.stack([cy, z, sy], -1), np.stack([z, o, z], -1), np.stack([-sy, z, cy], -1)], -2)
    rr = np.stack([np.stack([cr, -sr, z], -1), np.stack([sr, cr, z], -1), np.stack([z, z, o], -1)], -2)
    return rr @ ry


def smooth_noise(rng, n, scale, cutoff_frames=20):
    """A slow random curve (n,) of roughly unit amplitude times `scale` (sum of a few sines)."""
    t = np.arange(n)
    out = np.zeros(n)
    for _ in range(3):
        period = rng.uniform(cutoff_frames, 6 * cutoff_frames)
        out += rng.uniform(-1, 1) * np.sin(2 * np.pi * t / period + rng.uniform(0, 2 * np.pi))
    return scale * out / 1.7


def render(signs, word_ids, bank, rng, rate=None, classes=None, size_px=None):
    """A sign sequence -> a synthetic landmark video at 30 fps.

    signs     recognizer classes in the order they are signed (ligature signs allowed)
    word_ids  word index of each sign (pauses may follow the end of a word)
    rate      letters per second (default: random, 1.2 to 5)
    -> dict image (T, 21, 3) pixels, world (T, 21, 3) metres, present (T,) bool,
            frame_label (T,) class index or TRANSITION, target (N,) class indices, rate
    """
    classes = classes or bank.classes
    idx = {c: i for i, c in enumerate(classes)}
    nprng = np.random.default_rng(rng.randrange(2 ** 32))
    rate = rate or math.exp(rng.uniform(math.log(1.2), math.log(5.0)))
    period = FPS / rate
    hold_frac = rng.uniform(0.25, 0.6)
    pause_p = rng.uniform(0.0, 0.7)
    undershoot_p = min(0.4, max(0.0, (rate - 2.0) / 6.0))
    group = bank.pick_group(rng)

    shapes_i, shapes_w, labels, step = [], [], [], []  # step: hand shift (in hand sizes) per frame
    prev_i = prev_w = None
    n_lead = rng.randint(0, 12)
    for k, sign in enumerate(signs):
        img, wld = bank.sample(sign, group, rng)
        if prev_i is not None and rng.random() < undershoot_p:  # the hand only partly reaches the letter
            alpha = np.array([rng.uniform(0.75, 0.95)])
            img, wld = interpolate(prev_i, img, alpha)[0], interpolate(prev_w, wld, alpha)[0]
        if prev_i is not None:  # transition from the previous letter
            doubled = signs[k - 1] == sign
            n = max(2, round(period * (1 - hold_frac) * rng.uniform(0.7, 1.3))) + (2 if doubled else 0)
            s = minimum_jerk(n)
            shapes_i.append(interpolate(prev_i, img, s))
            shapes_w.append(interpolate(prev_w, wld, s))
            labels += [TRANSITION] * n
            shift = nprng.normal(0, 0.12, 2)
            if doubled:  # the same letter twice: a small bounce or a slide, so both can be seen
                shift = (np.array([rng.choice([-1, 1]) * rng.uniform(0.4, 0.8), 0.0]) if rng.random() < 0.5
                         else np.zeros(2))
                bounce = np.sin(np.pi * s)[:, None] * np.array([0.0, rng.uniform(0.3, 0.6)])
                step.append(np.diff(np.vstack([[0, 0], s[:, None] * shift + bounce]), axis=0))
            else:
                step.append(np.diff(np.vstack([[0, 0], s[:, None] * shift]), axis=0))
        n_hold = max(1, round(period * hold_frac * rng.uniform(0.6, 1.4)))
        if k + 1 < len(signs) and word_ids[k + 1] != word_ids[k] and rng.random() < pause_p:
            n_hold += rng.randint(2, 10)  # a short pause at the end of a word
        shapes_i.append(np.repeat(img[None], n_hold, 0))
        shapes_w.append(np.repeat(wld[None], n_hold, 0))
        labels += [idx[sign]] * n_hold
        step.append(np.zeros((n_hold, 2)))
        prev_i, prev_w = img, wld

    offset = np.cumsum(np.concatenate(step), 0)  # (T, 2) in hand sizes
    out = place(np.concatenate(shapes_i), np.concatenate(shapes_w), labels, offset, rng, nprng, size_px, n_lead)
    return {**out, "target": np.array([idx[s] for s in signs], np.int64), "rate": rate}


def place(shape_i, shape_w, labels, offset, rng, nprng, size_px=None, n_lead=0, max_tail=12, turn=None,
          jitter=((0.005, 0.03), (0.005, 0.03)), moving_noise=None):
    """Hand shapes (T, 21, 3) + wrist path `offset` (T, 2, hand sizes) -> a landmark video: the hand
    put somewhere in the image, turned, sized, then the detector's jitter, lost frames, entry and exit.
    `turn` (yaw, roll) in degrees per frame: deliberate wrist turns. With `turn` given, the path and
    the turns are mirrored with the hand for a left-handed signer (the movements of a sign language
    are made by the signing hand); without it, the path is the old random drift (left as it was).
    `jitter`: ranges of the detector noise on image and world landmarks, in hand sizes;
    `moving_noise`: range of its factor while the hand changes letter (blur, the tracker lagging)."""
    T = len(shape_i)
    size = (size_px or rng.uniform(35, 120)) * (1 + smooth_noise(nprng, T, 0.08))
    yaw = np.deg2rad(rng.uniform(-20, 20) + smooth_noise(nprng, T, 6))
    roll = np.deg2rad(rng.uniform(-15, 15) + smooth_noise(nprng, T, 5))
    wrist = np.stack([rng.uniform(300, 660) + smooth_noise(nprng, T, 0.3) * size + offset[:, 0] * size,
                      rng.uniform(250, 420) + smooth_noise(nprng, T, 0.2) * size + offset[:, 1] * size], -1)
    if rng.random() < 0.5:  # left-handed signer
        shape_i, shape_w = shape_i * [-1, 1, 1], shape_w * [-1, 1, 1]
        if turn is not None:
            wrist[:, 0] -= 2 * offset[:, 0] * size
            turn = (-turn[0], -turn[1])
    if turn is not None:
        yaw, roll = yaw + np.deg2rad(turn[0]), roll + np.deg2rad(turn[1])
    stretch = [rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1), 1.0]  # other hand proportions / camera
    shape_i, shape_w = shape_i * stretch, shape_w * stretch
    rot = rotation(yaw, roll)
    image = np.einsum("tij,tkj->tki", rot, shape_i) * size[:, None, None]
    image[..., :2] += wrist[:, None]
    world = np.einsum("tij,tkj->tki", rot, shape_w) * WORLD_SCALE

    # the detector: jitter, lost frames, hand entering and leaving
    labels = np.array(labels)
    moving = labels == TRANSITION
    gain = np.ones(T)
    if moving_noise is not None:
        gain = np.where(moving, rng.uniform(*moving_noise), 1.0)
    image += nprng.normal(0, rng.uniform(*jitter[0]), image.shape) * (gain * size)[:, None, None]
    world += nprng.normal(0, rng.uniform(*jitter[1]) * WORLD_SCALE, world.shape) * gain[:, None, None]
    drop_p = rng.uniform(0.0, 0.08)
    present = nprng.random(T) >= np.where(moving, drop_p, drop_p / 4)
    n_tail = rng.randint(0, max_tail)
    image = np.concatenate([np.zeros((n_lead, 21, 3)), image, np.zeros((n_tail, 21, 3))])
    world = np.concatenate([np.zeros((n_lead, 21, 3)), world, np.zeros((n_tail, 21, 3))])
    present = np.concatenate([np.zeros(n_lead, bool), present, np.zeros(n_tail, bool)])
    labels = np.concatenate([np.full(n_lead, TRANSITION), labels, np.full(n_tail, TRANSITION)])
    image[~present], world[~present] = 0, 0
    labels[~present] = TRANSITION
    return {"image": image.astype(np.float32), "world": world.astype(np.float32), "present": present,
            "frame_label": labels.astype(np.int64)}


# ---- tilawah style (Indonesian Quran sign standard, arabic.tilawah) ----------------------------------
# A tilawah signer holds each handshape while the arm draws the vowel, and changes letters fast.
# Every range below covers ALL three signers of the quranisyarat.org dataset, with a margin, so that
# training sees every tempo of a recitation, not one person's. Only timing and movement statistics
# were measured on those videos; no hand from them is used and nothing is trained on them.
# Medians per signer, 30 fps:
#   whole recitation 0.83-1.76 signs per second; change of letter 4-5 frames (90th percentile 11-24);
#   handshape held: sukun 11-14, fathah 12-18, kasrah 11-17, dammah 12-24, long fathah 22-30,
#   long kasrah 32-43, long dammah 32-48 frames, shaddah about 5 more;
#   wrist during the hold (hand sizes): fathah 0.4-0.5 sideways (long 0.7-1.3), kasrah 0.5-1.0 down
#   (long 1.2-1.7), dammah a curve 0.7-1.3 deep, sukun 0.2-0.4 back; shaddah turns the palm 30-70
#   degrees more; MediaPipe noise while a sign is held (10th-90th percentile of the videos): image
#   0.007-0.018 hand sizes, finger speed 0.27-0.51 (the synthetic jitter below gives the same).
HOLD = {"": 12, "a": 15, "i": 13, "u": 17}        # frames, short vowel or none
HOLD_LONG = {"": 12, "a": 26, "i": 37, "u": 40}   # 2 beats (x1.6 for a madd, 4 beats)
MOVE = {"a": (0.6, 1.1), "i": (0.7, 1.9), "u": (1.0, 1.4)}  # vowel stroke in hand sizes, short / long
JITTER = ((0.006, 0.016), (0.0035, 0.0065))  # image, world (independent per point, in hand sizes)
MOVING_NOISE = (1.3, 2.5)  # noise factor while the letter changes (finger speed 0.8-0.9 there, real)
HAMZA_HAND = "ا"  # the index finger draws ء: the alif hand, scored as alif


def tilawah_tempo(rng):
    """One recitation's habits, drawn over the whole range of the real signers (and a bit beyond)."""
    log_uniform = lambda a, b: math.exp(rng.uniform(math.log(a), math.log(b)))  # noqa: E731
    return dict(speed=log_uniform(0.4, 1.4),         # hold length factor (1 = the table above)
                hold_sigma=rng.uniform(0.2, 0.5),     # variation from sign to sign
                transition=log_uniform(3.0, 10.0),    # median frames to change letter
                transition_sigma=rng.uniform(0.5, 1.1),
                amplitude=log_uniform(0.5, 1.6),      # size of the vowel strokes
                back=rng.uniform(0.2, 1.0),           # how far the wrist comes back between signs
                turn=rng.uniform(30, 85), turn_dir=rng.choice((-1, 1)),  # shaddah wrist turn (degrees)
                pause_p=rng.uniform(0.0, 0.5))        # pause after a word


def ease(t, a, b):
    """Minimum-jerk progress from 0 (t <= a) to 1 (t >= b) for fractions t of a hold."""
    s = np.clip((t - a) / max(b - a, 1e-6), 0, 1)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def vowel_path(sign, n, tempo, rng, nprng):
    """What the wrist does while the handshape is held: (n, 2) path in hand sizes (image x to the
    right, y down, for the signing hand as filmed) and (n,) extra roll in degrees."""
    t = (np.arange(n) + 0.5) / n
    amp = tempo["amplitude"] * math.exp(nprng.normal(0, 0.3))
    go = ease(t, rng.uniform(0.0, 0.25), rng.uniform(0.65, 1.0))
    roll = np.zeros(n)
    if sign.vowel == "u":  # dammah: a curve downwards
        depth = MOVE["u"][sign.beats > 1] * amp * rng.uniform(0.7, 1.3)
        p1 = np.array([depth * rng.uniform(-0.3, 0.8), 2 * depth])
        p2 = np.array([depth * rng.uniform(0.0, 0.7), depth * rng.uniform(0.0, 0.6)])
        path = 2 * ((1 - go) * go)[:, None] * p1 + (go ** 2)[:, None] * p2
        roll = rng.choice((-1, 1)) * rng.uniform(10, 30) * np.sin(np.pi * go)
    elif sign.vowel:  # fathah: sideways, kasrah: down
        length = MOVE[sign.vowel][sign.beats > 1] * amp
        way = np.array([1.0, nprng.normal(0, 0.12)]) if sign.vowel == "a" else np.array([nprng.normal(0, 0.12), 1.0])
        path = go[:, None] * way * length
    else:  # sukun: the hand stays, drifting a little
        path = go[:, None] * nprng.normal(0, 0.08, 2)
    if sign.beats >= 4:
        path = path * 1.25
    if rng.random() < 0.4:  # part of the way back before the next letter
        path = path - ease(t, 0.7, 1.0)[:, None] * rng.uniform(0.0, 0.5) * path[-1]
    if sign.letter == "ء":  # the index finger draws the hamza
        path = path + 0.25 * amp * np.stack([np.sin(3 * np.pi * t), 0.5 * np.sin(4 * np.pi * t)], -1)
    return path, roll


def render_tilawah(signs, bank, rng, classes=None, size_px=None, tempo=None):
    """Tilawah signs (arabic.tilawah.Sign) -> a synthetic landmark video, as `render`. Each handshape
    is held for a time set by its vowel, length and shaddah while the wrist draws the vowel; a
    shaddah turns the palm inwards on the way in and outwards during the hold; letters change in a
    few frames. `tempo`: one recitation's habits (default: drawn by tilawah_tempo)."""
    classes = classes or bank.classes
    idx = {c: i for i, c in enumerate(classes)}
    nprng = np.random.default_rng(rng.randrange(2 ** 32))
    tempo = tempo or tilawah_tempo(rng)
    group = bank.pick_group(rng)
    hand = [HAMZA_HAND if s.letter == "ء" else s.letter for s in signs]

    shapes_i, shapes_w, labels, pos, yaw, roll = [], [], [], [], [], []
    here = np.zeros(2)  # wrist, in hand sizes from where it rests
    prev_i = prev_w = None
    n_lead = 0 if rng.random() < 0.5 else rng.randint(1, 40)
    for k, sign in enumerate(signs):
        img, wld = bank.sample(hand[k], group, rng)
        theta = tempo["turn_dir"] * tempo["turn"] * rng.uniform(0.7, 1.3) if sign.shaddah else 0.0
        theta_roll = theta * rng.uniform(-0.3, 0.3)
        back = min(1.0, max(0.0, tempo["back"] + nprng.normal(0, 0.15)))
        start = here * (1 - back) + nprng.normal(0, 0.08, 2)
        if prev_i is not None:  # change of letter
            doubled = hand[k - 1] == hand[k]
            n = int(np.clip(round(tempo["transition"] * math.exp(nprng.normal(0, tempo["transition_sigma"]))), 1, 36))
            n += 3 if doubled else 0
            s = minimum_jerk(n)
            shapes_i.append(interpolate(prev_i, img, s))
            shapes_w.append(interpolate(prev_w, wld, s))
            labels += [TRANSITION] * n
            move = s[:, None] * (start - here)
            if doubled:  # the same letter twice: a small hop, so both can be seen
                move = move + np.sin(np.pi * s)[:, None] * np.array([0.0, -rng.uniform(0.3, 0.6)])
            pos.append(here + move)
            yaw.append(s * theta)
            roll.append(s * theta_roll)
        base = (HOLD_LONG if sign.beats > 1 else HOLD)[sign.vowel] * (1.6 if sign.beats >= 4 else 1.0)
        n_hold = max(2, round((base + 5 * sign.shaddah) * tempo["speed"] * math.exp(nprng.normal(0, tempo["hold_sigma"]))))
        if k + 1 < len(signs) and signs[k + 1].word != sign.word and rng.random() < tempo["pause_p"]:
            n_hold += rng.randint(3, 15)  # a short pause after the word
        path, wobble = vowel_path(sign, n_hold, tempo, rng, nprng)
        shapes_i.append(np.repeat(img[None], n_hold, 0))
        shapes_w.append(np.repeat(wld[None], n_hold, 0))
        labels += [idx[hand[k]]] * n_hold
        settle = ease((np.arange(n_hold) + 0.5) / n_hold, 0.0, 1.0)[:, None] * rng.uniform(0.0, 0.4) * start
        pos.append(start + path - settle)  # the wrist also drifts back towards where it rests
        untwist = 1 - ease((np.arange(n_hold) + 0.5) / n_hold, 0.0, rng.uniform(0.3, 0.7))  # palm turns back out
        yaw.append(theta * untwist)
        roll.append(theta_roll * untwist + wobble)
        here = pos[-1][-1]
        prev_i, prev_w = img, wld

    labels_arr = np.array(labels)
    out = place(np.concatenate(shapes_i), np.concatenate(shapes_w), labels, np.concatenate(pos), rng, nprng, size_px,
                n_lead, max_tail=30, turn=(np.concatenate(yaw), np.concatenate(roll)), jitter=JITTER,
                moving_noise=MOVING_NOISE)
    rate = len(signs) / (len(labels_arr) / FPS)
    return {**out, "target": np.array([idx[h] for h in hand], np.int64), "rate": rate}


# ---- what is signed -----------------------------------------------------------------------------
def spell(words, rng, ligatures=0.5):
    """Words (lists of Slots) -> signs and word index of each sign; ال / لا sometimes as one sign."""
    signs, word_ids = [], []
    for w, slots in enumerate(words):
        letters = [signed_letter(s) for s in slots if not s.optional]
        i = 0
        while i < len(letters):
            pair = letters[i] + (letters[i + 1] if i + 1 < len(letters) else "")
            if pair in LIGATURES and rng.random() < ligatures:
                signs.append(pair); i += 2
            else:
                signs.append(letters[i]); i += 1
            word_ids.append(w)
    return signs, word_ids


class Passages:
    """Random stretches of Quran text, as lists of words (each a list of Slots)."""

    def __init__(self, quran):
        self.q = quran
        self.keys = list(quran.text)
        self._words = {}

    def words(self, key):
        if key not in self._words:
            slots = verse_slots(key, self.q.text[key])
            self._words[key] = [[s for s in slots if s.word == w] for w in range(slots[-1].word + 1)]
        return self._words[key]

    def sample(self, rng, max_letters=40):
        i = rng.randrange(len(self.keys))
        target = rng.randint(3, max_letters)
        out, n = [], 0
        words = self.words(self.keys[i])
        w = rng.randrange(len(words))
        while n < target:
            if w == len(words):  # go on into the next verse
                i += 1
                if i == len(self.keys) or self.keys[i].split(":")[0] != self.keys[i - 1].split(":")[0]:
                    break
                words, w = self.words(self.keys[i]), 0
            out.append(words[w]); n += len(words[w]); w += 1
        return out


def training_signs(passages, classes, rng):
    """What a training sequence spells: a Quran passage, often with mistakes, or random letters.
    The labels are always what was signed: the model must report the hand, not the expected text."""
    letters = [c for c in classes if c not in LIGATURES]
    if rng.random() < 0.15:  # random letters, in random-length "words"
        signs, word_ids, w = [], [], 0
        for _ in range(rng.randint(3, 40)):
            signs.append(rng.choice(classes) if rng.random() < 0.05 else rng.choice(letters))
            word_ids.append(w)
            w += rng.random() < 0.25
        return signs, word_ids
    words = passages.sample(rng)
    rate = rng.choice([0.0, 0.0, rng.uniform(0.0, 0.2)])
    if rate:  # word-level mistakes: skipped, repeated or replaced by a word from elsewhere
        changed = []
        for word in words:
            r = rng.random()
            if r < rate * 0.3:
                continue
            changed.append(word)
            if r < rate * 0.5:
                changed.append(word)
            elif r < rate * 0.6:
                changed[-1] = rng.choice(passages.sample(rng, 8))
        words = changed or words
    signs, word_ids = spell(words, rng, ligatures=rng.uniform(0.0, 1.0))
    if rate:  # letter-level mistakes
        out_s, out_w = [], []
        for s, w in zip(signs, word_ids):
            r = rng.random()
            if r < rate * 0.4:
                out_s.append(rng.choice(letters)); out_w.append(w)   # wrong letter
            elif r < rate * 0.6:
                continue                                              # skipped letter
            elif r < rate * 0.8:
                out_s += [rng.choice(letters), s]; out_w += [w, w]    # extra letter
            else:
                out_s.append(s); out_w.append(w)
        if len(out_s) > 2 and rng.random() < rate:                    # two letters swapped
            k = rng.randrange(len(out_s) - 1)
            out_s[k], out_s[k + 1] = out_s[k + 1], out_s[k]
        signs, word_ids = out_s or signs, out_w or word_ids
    return signs, word_ids


class TilawahPassages:
    """Random stretches of the Quran as a tilawah signer signs them (arabic.tilawah), verse after
    verse: every verse starts afresh (initial alif wasla signed) and ends with a pause (waqf)."""

    def __init__(self, folder=QURAN_DIR):
        self.text = uthmani(folder)
        self.keys = list(self.text)
        self._signs = {}

    def signs(self, key):
        if key not in self._signs:
            self._signs[key] = tilawah_signs(self.text[key])
        return self._signs[key]

    def sample(self, rng, max_signs=40):
        i = rng.randrange(len(self.keys))
        target = rng.randint(3, max_signs)
        signs = self.signs(self.keys[i])
        first = rng.randrange(signs[-1].word + 1) if signs else 0
        out, words = [], 0
        signs = [s for s in signs if s.word >= first]
        while True:
            base = words - (signs[0].word if signs else 0)
            out += [replace(s, word=s.word + base) for s in signs]
            words = out[-1].word + 1 if out else 0
            i += 1
            if len(out) >= target or i == len(self.keys) or \
                    self.keys[i].split(":")[0] != self.keys[i - 1].split(":")[0]:
                break
            signs = self.signs(self.keys[i])
        if len(out) > target:  # stop at the end of a word, sometimes with a pause there
            end = target
            while end < len(out) and out[end].word == out[target - 1].word:
                end += 1
            if end < len(out):
                out = out[:end]
                if rng.random() < 0.5 and out[-1].beats == 1:
                    out[-1] = replace(out[-1], vowel="")
        return out


def random_tilawah_sign(letters, word, rng):
    v = rng.choices(("a", "", "i", "u"), weights=(45, 25, 17, 13))[0]
    beats = rng.choices((1, 2, 4), weights=(75, 21, 4))[0] if v else 1
    return Sign(rng.choice(letters), word, v, beats, bool(v) and rng.random() < 0.1)


def training_signs_tilawah(passages, classes, rng):
    """As `training_signs`, in tilawah signs: a passage, often with mistakes, or random letters with
    random vowels. A wrong letter keeps the movement of the letter it replaces (the vowel is read
    right, the handshape wrong). The labels are what the hand signed."""
    letters = [c for c in classes if c not in LIGATURES and c != "ئ"] + ["ء"]
    if rng.random() < 0.15:
        signs, w = [], 0
        for _ in range(rng.randint(3, 40)):
            signs.append(random_tilawah_sign(letters, w, rng))
            w += rng.random() < 0.3
        return signs
    signs = passages.sample(rng)
    rate = rng.choice([0.0, 0.0, rng.uniform(0.0, 0.2)])
    if not rate:
        return signs
    words = [[s for s in signs if s.word == w] for w in range(signs[-1].word + 1)]
    changed = []
    for word in words:  # word-level mistakes: skipped, repeated or replaced by a word from elsewhere
        r = rng.random()
        if r < rate * 0.3:
            continue
        changed.append(word)
        if r < rate * 0.5:
            changed.append(word)
        elif r < rate * 0.6:
            other = passages.sample(rng, 8)
            changed[-1] = [s for s in other if s.word == other[0].word]
    words = [w for w in changed if w] or words
    out = []
    for w, word in enumerate(words):
        for s in word:  # letter-level mistakes
            r = rng.random()
            if r < rate * 0.4:
                out.append(replace(s, letter=rng.choice(letters), word=w))    # wrong letter
            elif r < rate * 0.6:
                continue                                                       # skipped letter
            elif r < rate * 0.8:
                out += [random_tilawah_sign(letters, w, rng), replace(s, word=w)]  # extra letter
            else:
                out.append(replace(s, word=w))
    if len(out) > 2 and rng.random() < rate:  # two letters swapped (each keeps its place's movement)
        k = rng.randrange(len(out) - 1)
        out[k], out[k + 1] = replace(out[k], letter=out[k + 1].letter), replace(out[k + 1], letter=out[k].letter)
    return out or signs


# ---- demo -------------------------------------------------------------------------------------
def demo(path, text, cache, rate, verse=None):
    import cv2
    from PIL import Image, ImageDraw

    from .live import Arabic, find_font
    from .quran import strip_marks

    rng = random.Random(0)
    bank = HandBank(cache, "test")
    if verse:
        signs = tilawah_signs(uthmani()[verse])
        seq = render_tilawah(signs, bank, rng, size_px=70)
        unit = "signs"
    else:
        words = [[s for s in verse_slots("0:0", w)] for w in strip_marks(text).split()]
        signs, word_ids = spell(words, rng, ligatures=0.0)
        seq = render(signs, word_ids, bank, rng, rate=rate, size_px=110)
        unit = "letters"
    ar = Arabic(find_font())
    edges = [(PARENT[c], c) for c in range(1, 21)]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (960, 540))
    for t in range(len(seq["present"])):
        canvas = np.full((540, 960, 3), 245, np.uint8)
        if seq["present"][t]:
            pts = seq["image"][t, :, :2].astype(int)
            for a, b in edges:
                cv2.line(canvas, tuple(pts[a]), tuple(pts[b]), (60, 60, 60), 3, cv2.LINE_AA)
            for p in pts:
                cv2.circle(canvas, tuple(p), 5, (60, 76, 231), -1, cv2.LINE_AA)
        img = Image.fromarray(canvas)
        d = ImageDraw.Draw(img)
        label = seq["frame_label"][t]
        caption = bank.classes[label] if label >= 0 else "…"
        ar.draw(d, (900, 30), caption, 64, (231, 76, 60) if label >= 0 else (150, 150, 150))
        d.text((30, 500), f"synthetic · {seq['rate']:.1f} {unit}/s · frame {t}", fill=(120, 120, 120))
        out.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
    out.release()
    print(f"{len(signs)} signs, {len(seq['present'])} frames -> {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", default="synth_demo.mp4")
    parser.add_argument("--text", default="قل هو الله احد")
    parser.add_argument("--rate", type=float, default=2.5, help="letters per second")
    parser.add_argument("--verse", help="a verse key (e.g. 112:1): sign it in the tilawah style instead of --text")
    parser.add_argument("--cache", default=str(CACHE_DIR))
    args = parser.parse_args()
    demo(args.demo, args.text, args.cache, args.rate, args.verse)


if __name__ == "__main__":
    main()

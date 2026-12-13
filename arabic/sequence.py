"""Continuous spelling: hand landmarks over time -> the letters signed, without holding each one.

The hold-based mode asks the signer to keep every letter still for 0.7 s. Someone who knows the
surah spells several letters per second, and a letter may last only a few frames. This model reads
the whole stream instead (a "hybrid" design, as in speech recognition):

    frame model     the static landmark MLP, unchanged and frozen: for every frame, its 32 letter
                    log-probabilities (what the hand looks like), plus 4 motion features (wrist
                    velocity, change of hand size, hand seen or not). Letting the temporal layers
                    see more of each hand, or fine-tuning the MLP, made them memorise the training
                    signers (validation error went up after 1,000 steps); with only the letter
                    probabilities they can learn nothing but timing
    temporal convs  6 residual blocks of dilated 1-D convolutions (about 1.9 s of context: the
                    shape of the transitions around a letter tells where it starts and ends)
    CTC head        per frame, a probability for each of the 32 hand shapes and for "blank"
                    (between letters / no hand); trained with the CTC loss, which learns the
                    letter boundaries by itself, plus a small per-frame loss on the synthetic labels

It is trained only on synthetic sequences (arabic.synth, the "virtualisation"): the hand shapes come
from real photos, the movement between them is generated.

Decoding keeps the most likely label of every frame and merges repeats (greedy CTC). Each letter
found becomes one token with the average probabilities of its frames: the same input the corrector
already takes from the hold detector, so alignment, verdicts and verse tracking are unchanged.

Fusion: the sequence model is good at finding *where* the letters are, but on its own it can be
sure of the wrong shape (it learned from synthetic sequences). The token probabilities are
therefore averaged with the static model's probabilities on the same frames (`fuse`), which were
trained on real photos and are better calibrated for the corrector's "wrong" / "unclear" verdicts.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from recognition.features import FEATURE_DIM, landmark_features

FPS = 30
# Continuous mode reads each letter from fewer frames, with the landmark model only: the corrector
# must be surer before it calls a letter wrong (otherwise it asks to repeat). Chosen on synthetic
# sequences of the test signers: false alarms halved, mistakes caught or asked again unchanged.
CORRECTOR_OPTIONS = dict(wrong_confidence=0.85, wrong_below=0.02)
MOTION_DIM = 4
IN_DIM = FEATURE_DIM + MOTION_DIM
BLANK = 0  # CTC blank; class k of the recognizer is output k + 1


# ---- features -----------------------------------------------------------------------------------
CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))


def finger_speed(world_lm, ok, smooth=5):
    """How fast the fingers change shape: mean absolute change per frame of 20 joint angles (bending
    and spread), x10. Angles inside the hand do not change when the whole hand moves or turns, so
    this separates "the next letter is forming" from "the arm draws the vowel". (B, T, 21, 3) -> (B, T)."""
    def angle(u, v):
        cos = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1) + 1e-9)
        return torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
    w = world_lm
    angles = [angle(w[..., c[k - 1], :] - w[..., c[k], :], w[..., c[k + 1], :] - w[..., c[k], :])
              for c in CHAINS for k in range(1, 4)]
    angles += [angle(w[..., a + 1, :] - w[..., a, :], w[..., b + 1, :] - w[..., b, :])
               for a, b in ((1, 5), (5, 9), (9, 13), (13, 17))]
    angles = torch.stack(angles, -1)
    speed = torch.zeros_like(angles[..., 0])
    speed[:, 1:] = (angles[:, 1:] - angles[:, :-1]).abs().mean(-1)
    both = torch.zeros_like(ok)
    both[:, 1:] = ok[:, 1:] & ok[:, :-1]
    speed = torch.where(both, speed, torch.zeros_like(speed))
    kernel = torch.ones(1, 1, smooth, device=speed.device, dtype=speed.dtype) / smooth
    speed = nn.functional.conv1d(speed[:, None], kernel, padding=smooth // 2)[:, 0]
    return (10 * speed).clamp(0, 3)


def sequence_features(image_lm, world_lm, present, fingers=False):
    """(B, T, 21, 3) pixels, (B, T, 21, 3) metres, (B, T) bool -> (B, T, 340) per-frame features
    (341 with `fingers`: the finger speed is added before the "hand seen" flag, which stays last)."""
    B, T = present.shape
    flat = landmark_features(image_lm.reshape(B * T, 21, 3), world_lm.reshape(B * T, 21, 3)).reshape(B, T, -1)
    size = (image_lm[..., 9, :] - image_lm[..., 0, :]).norm(dim=-1)
    ok = present & (size > 1e-3)
    safe = torch.where(ok, size, torch.ones_like(size))
    both = torch.zeros_like(ok)
    both[:, 1:] = ok[:, 1:] & ok[:, :-1]
    wrist = image_lm[..., 0, :2]
    vel = torch.zeros_like(wrist)
    vel[:, 1:] = (wrist[:, 1:] - wrist[:, :-1]) / safe[:, 1:, None]  # in hand sizes per frame
    dscale = torch.zeros_like(size)
    dscale[:, 1:] = torch.log(safe[:, 1:] / safe[:, :-1])
    vel = torch.where(both[..., None], vel, torch.zeros_like(vel)).clamp(-2, 2)
    dscale = torch.where(both, dscale, torch.zeros_like(dscale)).clamp(-1, 1)
    flat = torch.where(ok[..., None], flat, torch.zeros_like(flat))
    motion = [vel, dscale[..., None]] + ([finger_speed(world_lm, ok)[..., None]] if fingers else [])
    return torch.cat([flat] + motion + [ok[..., None].float()], -1)


# ---- model --------------------------------------------------------------------------------------
class Affine(nn.Module):
    """A BatchNorm frozen into scale and shift (batch statistics mean nothing on padded sequences)."""

    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.shift = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return x * self.scale + self.shift

    def load_batchnorm(self, state, prefix, eps=1e-5):
        scale = state[f"{prefix}.weight"] / torch.sqrt(state[f"{prefix}.running_var"] + eps)
        self.scale.data.copy_(scale)
        self.shift.data.copy_(state[f"{prefix}.bias"] - state[f"{prefix}.running_mean"] * scale)


class TemporalBlock(nn.Module):
    def __init__(self, dim, kernel, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(dim, dim, kernel, padding=dilation * (kernel - 1) // 2, dilation=dilation, groups=dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim),
                                nn.Dropout(dropout))

    def forward(self, x):  # (B, T, D)
        y = self.conv(self.norm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.ff(nn.functional.gelu(y))


class SpellingModel(nn.Module):
    """frame_input="posteriors" (default): each frame enters as the static MLP's 32 letter
    log-probabilities (the whole MLP, frozen during training), so the temporal layers only learn
    timing (where letters start and end, transitions, doubled letters) and cannot latch onto the
    training signers' hands. "embedding": the MLP's 512-dim hidden layer instead (overfits)."""

    def __init__(self, num_classes, hidden=256, dilations=(1, 2, 4, 1, 2, 4), kernel=5, dropout=0.15,
                 frame_input="posteriors", motion_dim=MOTION_DIM):
        super().__init__()
        self.config = dict(num_classes=num_classes, hidden=hidden, dilations=tuple(dilations), kernel=kernel,
                           dropout=dropout, frame_input=frame_input, motion_dim=motion_dim)
        self.fingers = motion_dim == MOTION_DIM + 1  # finger speed among the inputs (sequence_features)
        # same layout as LandmarkMLP.net, so its weights load index by index (BatchNorms -> Affine)
        layers = [Affine(FEATURE_DIM), nn.Linear(FEATURE_DIM, 512), Affine(512), nn.GELU(), nn.Dropout(0.3),
                  nn.Linear(512, 512), Affine(512), nn.GELU()]
        if frame_input == "posteriors":
            layers += [nn.Dropout(0.3), nn.Linear(512, 256), Affine(256), nn.GELU(), nn.Dropout(0.3),
                       nn.Linear(256, num_classes)]
        self.frame = nn.Sequential(*layers)
        self.posteriors = frame_input == "posteriors"
        frame_dim = num_classes if self.posteriors else 512
        self.proj = nn.Linear(frame_dim + motion_dim, hidden)
        self.blocks = nn.ModuleList(TemporalBlock(hidden, kernel, d, dropout) for d in dilations)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, num_classes + 1)
        self.receptive_field = 1 + (kernel - 1) * sum(dilations)

    def init_from_mlp(self, state):
        """Start the frame encoder from the static landmark MLP (recognition.features.LandmarkMLP)."""
        for i, layer in enumerate(self.frame):
            if isinstance(layer, Affine):
                layer.load_batchnorm(state, f"net.{i}")
            elif isinstance(layer, nn.Linear):
                layer.load_state_dict({"weight": state[f"net.{i}.weight"], "bias": state[f"net.{i}.bias"]})

    def forward(self, feats):
        """(B, T, 340) -> (B, T, num_classes + 1) logits, blank first."""
        seen = feats[..., -1:]
        x = self.frame(feats[..., :FEATURE_DIM])
        if self.posteriors:
            x = x.log_softmax(-1).clamp_min(-15) / 15 + 1  # log-probabilities scaled to [0, 1]
        x = self.proj(torch.cat([x * seen, feats[..., FEATURE_DIM:]], -1))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    config = {"frame_input": "embedding", **ck["config"]}  # first checkpoints had no frame_input
    model = SpellingModel(**config).to(device).eval()
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    return model, list(ck["classes"])


# ---- decoding -----------------------------------------------------------------------------------
@dataclass
class Segment:
    label: int            # recognizer class index
    start: int            # first and last frame (inclusive)
    end: int
    probs: np.ndarray     # average probabilities over the recognizer classes on these frames


def greedy_segments(logits):
    """(T, C + 1) logits -> letters found (greedy CTC: best label per frame, repeats merged, blanks dropped)."""
    probs = torch.as_tensor(logits).float().softmax(-1).cpu().numpy()
    best = probs.argmax(-1)
    out, t = [], 0
    while t < len(best):
        u = t
        while u + 1 < len(best) and best[u + 1] == best[t]:
            u += 1
        if best[t] != BLANK:
            p = probs[t:u + 1, 1:].mean(0)
            out.append(Segment(int(best[t]) - 1, t, u, p / p.sum()))
        t = u + 1
    return out


def static_segments(probs, present, min_frames=4, threshold=0.5):
    """The no-training baseline: per-frame probabilities of the static model (T, C). A letter is
    taken when it stays on top, above `threshold`, for `min_frames` frames (a very short hold);
    the same letter twice in a row counts once unless something else was taken in between."""
    top, conf = probs.argmax(-1), probs.max(-1)
    label = np.where(present & (conf >= threshold), top, -1)
    out, t = [], 0
    while t < len(label):
        u = t
        while u + 1 < len(label) and label[u + 1] == label[t]:
            u += 1
        if label[t] >= 0 and u - t + 1 >= min_frames and not (out and out[-1].label == label[t]):
            p = probs[t:u + 1].mean(0)
            out.append(Segment(int(label[t]), t, u, p / p.sum()))
        t = u + 1
    return out


def fuse(segments, static_probs, present, weight=0.5):
    """Average each letter's probabilities with the static model's on the frames where it was seen."""
    out = []
    for seg in segments:
        frames = np.arange(seg.start, seg.end + 1)
        frames = frames[present[frames]]
        if len(frames):
            p = (1 - weight) * seg.probs + weight * static_probs[frames].mean(0)
            seg = Segment(seg.label, seg.start, seg.end, p / p.sum())
        out.append(seg)
    return out


@torch.no_grad()
def transcribe(model, image, world, present, device="cpu", static_probs=None):
    """One landmark sequence (numpy, 30 fps) -> letters found (Segments), fused with the static
    model's per-frame probabilities (T, C) when given."""
    feats = sequence_features(torch.as_tensor(image, device=device)[None], torch.as_tensor(world, device=device)[None],
                              torch.as_tensor(present, device=device)[None], fingers=model.fingers)
    segments = greedy_segments(model(feats)[0])
    return segments if static_probs is None else fuse(segments, static_probs, np.asarray(present))


# ---- live ---------------------------------------------------------------------------------------
class ContinuousSpeller:
    """Webcam frames -> letters, as soon as the model is sure they are finished.

    Frames are put on a 30 fps grid (the camera's own rate varies). The model reads the recent
    window each time; a letter is passed on once `lag` seconds have gone by after it, so the frames
    that follow it (the next transition) have confirmed where it ends.
    """

    def __init__(self, model, device="cpu", lag=0.45, window=10.0):
        self.model, self.device = model, device
        self.lag, self.window = round(lag * FPS), round(window * FPS)
        self.context = model.receptive_field
        self.reset()

    def reset(self):
        self.frames, self.base, self.committed = [], 0, 0  # base: grid index of frames[0]
        self.t0 = self.t_prev = self.prev = None
        self.n = 0                                         # grid frames so far

    def _append(self, frame):
        self.frames.append(frame)
        self.n += 1

    def update(self, t, image_lm=None, world_lm=None, static_probs=None):
        """Feed one camera frame (time in seconds, landmarks or None, and optionally the static
        model's probabilities for it, for the fusion) -> list of new letters (probabilities)."""
        cur = None if image_lm is None else (np.asarray(image_lm, np.float32), np.asarray(world_lm, np.float32),
                                             None if static_probs is None else np.asarray(static_probs, np.float32))
        if self.t0 is None:
            self.t0, self.t_prev, self.prev = t, t, cur
        mid = (self.t_prev + t) / 2
        while self.t0 + self.n / FPS <= t + 1e-6:
            g = self.t0 + self.n / FPS
            self._append(cur if g > mid else (None if t - self.t_prev > 0.25 else self.prev))
        self.t_prev, self.prev = t, cur
        return self._decode(final=False)

    def flush(self):
        """End of the stream: pass on the letters still waiting."""
        return self._decode(final=True)

    def _decode(self, final):
        if not self.frames:
            return []
        start = max(self.base, self.committed - self.context, self.n - self.window)
        window = self.frames[start - self.base:]
        present = np.array([f is not None for f in window])
        if not present.any():
            self._trim(start)
            return []
        image = np.stack([f[0] if f is not None else np.zeros((21, 3), np.float32) for f in window])
        world = np.stack([f[1] if f is not None else np.zeros((21, 3), np.float32) for f in window])
        static = None
        if all(f[2] is not None for f in window if f is not None):
            n_cls = self.model.config["num_classes"]
            static = np.stack([f[2] if f is not None else np.zeros(n_cls, np.float32) for f in window])
        segments = self._read(image, world, present, static)
        out, limit = [], self.n if final else self.n - self.lag
        for seg in segments:
            a, b = seg.start + start, seg.end + start
            if a < self.committed:
                continue
            if b >= limit - 1 and not final:  # may still go on: wait
                break
            out.append(seg.probs)
            self.committed = b + 1
        self._trim(start)
        return out

    def _read(self, image, world, present, static):
        """Letters found in a window of frames (arabic.tilawah_live adds its rule here)."""
        return transcribe(self.model, image, world, present, self.device, static)

    def _trim(self, start):
        keep_from = max(self.base, min(start, self.committed - self.context))
        if keep_from > self.base:
            del self.frames[:keep_from - self.base]
            self.base = keep_from


def default_checkpoint():
    from recognition.common import PROJECT_DIR
    return Path(PROJECT_DIR) / "checkpoints" / "arabic" / "spelling_tcn.pt"

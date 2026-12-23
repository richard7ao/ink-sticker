#!/usr/bin/env python3
"""Line art of a photo from a published model, on this Mac: ink_lines.py <photo> <out.png> [--model anime|contour] [--width 1440]

The model is Chan, Durand and Isola, "Learning to generate line drawings that convey geometry and semantics" (CVPR 2022),
MIT, https://github.com/carolineec/informative-drawings, as the ONNX conversion at
https://huggingface.co/x-Liola-x/informative-drawings-onnx (commit f6030b3ad1e84c5ebcf1e508a67b8d4ae697ccda). Both
files were checked on 22 Dec 2026: standard operators only; the anime file's weights are byte for byte the paper
author's; the contour file's origin is unconfirmed, so anime is the default. Only the .onnx is run, by onnxruntime on the CPU.
The files stay out of git, in MODELS below; a file whose sha256 differs is refused.

The network takes exactly 1024 x 1024, so the photo is drawn in overlapping tiles at full size (fine lines) and once whole
(the big shapes), and the two are joined: output is a grey picture, white paper and black line, the photo's size at --width.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# where the checked .onnx lives: $INK_MODELS, else the models/ folder beside this file (setup.sh fills it)
MODELS = Path(os.environ.get("INK_MODELS") or Path(__file__).resolve().parent / "models")
SHA = {"anime": "d3988ac6cdc0c606af45859dd362ac5e6cc2e52e55a9d7ec9ee7d05e857719aa",
       "contour": "e1107f1ad5a5b32a456676d76f6a81e415324971ff60affbd8908d2fbbd0d651"}
TILE = 1024


def session(kind):
    import onnxruntime as ort
    path = MODELS / f"informative-drawings_{kind}_1024x1024.onnx"
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != SHA[kind]:
        sys.exit(f"{path} is missing or isn't the file that was vetted")
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False          # give memory back between tiles: this Mac is shared
    opts.enable_mem_pattern = False
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def one(sess, rgb):
    x = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255
    return sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]


def draw(rgb, kind="anime", step=640):
    """rgb: uint8 HxWx3. Returns (fine, whole), float 0..1 where 1 is paper."""
    sess = session(kind)
    h, w = rgb.shape[:2]
    ph, pw = max(TILE, h), max(TILE, w)
    pad = cv2.copyMakeBorder(rgb, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT)
    acc, wsum = np.zeros((ph, pw), np.float32), np.zeros((ph, pw), np.float32)
    ramp = np.minimum(np.minimum(np.arange(TILE) + 1, TILE - np.arange(TILE)), 192).astype(np.float32) / 192
    win = np.outer(ramp, ramp)
    ys = sorted(set(list(range(0, ph - TILE, step)) + [ph - TILE]))
    xs = sorted(set(list(range(0, pw - TILE, step)) + [pw - TILE]))
    for y in ys:
        for x in xs:
            acc[y:y + TILE, x:x + TILE] += one(sess, pad[y:y + TILE, x:x + TILE]) * win
            wsum[y:y + TILE, x:x + TILE] += win
    fine = (acc / np.maximum(wsum, 1e-6))[:h, :w]
    s = TILE / max(h, w)
    small = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    sq = cv2.copyMakeBorder(small, 0, TILE - small.shape[0], 0, TILE - small.shape[1], cv2.BORDER_REFLECT)
    whole = cv2.resize(one(sess, sq)[:small.shape[0], :small.shape[1]], (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(fine, 0, 1), np.clip(whole, 0, 1)


def draw_fit(rgb, kind="anime", long_side=TILE):
    """The subject's own box drawn once, at the size the model draws best (long side 1024), and scaled back. 1 is paper."""
    h, w = rgb.shape[:2]
    s = min(1.0, long_side / max(h, w))
    small = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    sq = cv2.copyMakeBorder(small, 0, TILE - small.shape[0], 0, TILE - small.shape[1], cv2.BORDER_REFLECT)
    out = one(session(kind), sq)[:small.shape[0], :small.shape[1]]
    return np.clip(cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("out")
    ap.add_argument("--model", default="anime", choices=list(SHA))
    ap.add_argument("--width", type=int, default=1440)
    a = ap.parse_args()
    im = Image.open(a.photo).convert("RGB")
    im = im.resize((a.width, round(im.height * a.width / im.width)), Image.LANCZOS)
    fine, whole = draw(np.asarray(im), a.model)
    out = Path(a.out)
    Image.fromarray((fine * 255).astype(np.uint8)).save(out)
    Image.fromarray((whole * 255).astype(np.uint8)).save(out.with_name(out.stem + "-whole.png"))
    print(out)


if __name__ == "__main__":
    main()

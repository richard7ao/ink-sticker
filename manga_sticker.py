#!/usr/bin/env python3
"""Ink sticker cover: the subject of a photo redrawn in black ink on a paper sticker, the rest of the photo left
exactly as it was. Everything runs on this Mac; no photo is uploaded.

    manga_sticker.py make photo.jpg      everything automatic; exports go to photo-ink/ beside the photo
    manga_sticker.py make spec.json      with settings: title card, chips, doodles, masks, what stays in front
    manga_sticker.py check spec.json     re-run the checks on what make wrote

Format copied from @warmcorner.ai's carousel https://www.instagram.com/p/DhDNR-yEROG/ (slide 1): ink subject,
pale paper edge, small doodles, a title card with a yellow tag and marker, two chips. Their subject is redrawn by
an image model; this draws it from the photo itself with published methods:
  lines                   Chan, Durand, Isola, "Learning to generate line drawings that convey geometry and semantics"
                          (CVPR 2022), through ink_lines.py; a face, a hand or a pet's head is drawn again on its own
  solid blacks            Winnemoeller, Kyprianidis, Olsen, "XDoG" (2012), run along the edge flow as in
                          Kang, Lee, Chui, "Coherent Line Drawing" (2007), kept only where the photo is truly dark
  screentone and hatching tone bands turned into dots and strokes, never grey pixels
The spec is JSON; every position is in pixels of a 1080 x 1920 frame. The fields are listed in the README beside this
file, or in references/manga-sticker.md of the covers skill.
A missing photo or a mask that isn't of this photo stops before anything is written.
"""
import hashlib
import io
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFilter, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MASTER_W = 1440                      # 9:16 at "2K": 1440 x 2560
PHONE = (1080, 1920)
GRID = (0, 240, 1080, 1680)          # the profile grid's 3:4 crop of the phone frame
INK = np.array([31, 28, 26], np.float32)
PAPER = np.array([245, 240, 226], np.float32)
CARD = (255, 254, 247)
YELLOW = (246, 215, 124)
DARK = (58, 52, 49)
GREY = (141, 127, 120)
MALI = "/System/Library/AssetsV2/com_apple_MobileAsset_Font8/ed984fa21d1e6d61a0b6de819d1906dc441a5452.asset/AssetData/Mali.ttc"
FALLBACK = "/System/Library/Fonts/Supplemental/ChalkboardSE.ttc"
WEIGHT = {"regular": 0, "medium": 2, "semibold": 4, "bold": 6}


class Stop(Exception):
    """Raised before any export when the inputs can't make an honest sticker."""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def font(size, weight="medium"):
    try:
        return ImageFont.truetype(MALI, int(round(size)), index=WEIGHT[weight])
    except OSError:
        return ImageFont.truetype(FALLBACK, int(round(size)))


def noise(shape, sigma, seed):
    n = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), sigma)
    return n / (n.std() + 1e-6)


# ---------------------------------------------------------------- masks

def vision_masks(photo, work):
    """Apple Vision's subject and person masks and face boxes for this photo (cached beside the exports)."""
    work.mkdir(parents=True, exist_ok=True)
    stamp = work / "vision.sha"
    if not (stamp.exists() and stamp.read_text() == sha(photo) and (work / "subject.png").exists()):
        r = subprocess.run(["swift", str(HERE / "subject_mask.swift"), str(photo), str(work)], capture_output=True, text=True)
        if r.returncode or not (work / "subject.png").exists():
            raise Stop(f"Vision found no subject in {photo}: {r.stderr.strip()[-300:]}")
        stamp.write_text(sha(photo))
    load = lambda n: np.asarray(Image.open(work / n).convert("L"), np.float32) / 255 if (work / n).exists() else None
    return load("subject.png"), load("person.png"), json.loads((work / "faces.json").read_text())


def face_map(faces, shape, q):
    """Where the faces are, at master size: the jaw line closed along the top of the face box, grown by 5% of its width."""
    m = np.zeros(shape, np.uint8)
    for f in faces:
        x, y, w, h = f["box"]
        jaw = f.get("jaw") or [[x + w, y + h], [x, y + h]]
        pts = np.array([[x + w, y]] + jaw + [[x, y]], np.float32) * q
        cv2.fillPoly(m, [pts.astype(np.int32)], 1)
        r = max(1, int(0.05 * w * q))
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return m


def on_subject(face, mask):
    """True when the middle of the face box lies on the mask (same pixel grid as the face)."""
    x, y, w, h = face["box"]
    cy, cx = int(min(max(y + h / 2, 0), mask.shape[0] - 1)), int(min(max(x + w / 2, 0), mask.shape[1] - 1))
    return bool(mask[cy, cx] > 0.5)


def related(mask, subject, size):
    """A mask is of this photo when it has the photo's size, covers a sane share of it and sits on its subject."""
    if mask.shape[::-1] != size:
        return f"mask is {mask.shape[1]}x{mask.shape[0]}, the photo is {size[0]}x{size[1]}"
    m, s = mask > 0.5, subject > 0.5
    share = m.mean()
    if not 0.02 <= share <= 0.9:
        return f"mask covers {share:.1%} of the photo (2% to 90% expected)"
    inside = (m & s).sum() / max(m.sum(), 1)
    if inside < 0.6:
        return f"only {inside:.0%} of the mask lies on the photo's subject (60% needed)"
    return ""


# ---------------------------------------------------------------- ink

def flow(tone, sigma):
    gx = cv2.Sobel(tone, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(tone, cv2.CV_32F, 0, 1, ksize=3)
    e, f, g = (cv2.GaussianBlur(a, (0, 0), sigma) for a in (gx * gx, gx * gy, gy * gy))
    theta = 0.5 * np.arctan2(2 * f, e - g)          # direction across the edge
    return np.cos(theta), np.sin(theta)


def gauss_along(img, dx, dy, sigma, X, Y):
    r = int(math.ceil(2.5 * sigma))
    acc = np.zeros_like(img)
    total = 0.0
    for t in range(-r, r + 1):
        w = math.exp(-t * t / (2 * sigma * sigma))
        acc += w * cv2.remap(img, X + t * dx, Y + t * dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        total += w
    return acc / total


def despeckle(binary, small_ink, small_hole):
    out = binary.copy()
    for value, limit in ((1, small_ink), (0, small_hole)):
        n, labels, stats, _ = cv2.connectedComponentsWithStats((out == value).astype(np.uint8), connectivity=8)
        tiny = np.where(stats[:, cv2.CC_STAT_AREA] < limit)[0]
        tiny = tiny[tiny != 0] if value == 1 else tiny
        out[np.isin(labels, tiny)] = 1 - value
    return out


def screentone(shape, coverage, pitch, x0, y0):
    """Dots on a 45 degree screen whose size follows the tone: ink or paper, nothing in between. The pitch is moved to the nearest
    one whose rows repeat every 4 pixels of the master, so every 3 of the phone picture: any other beats against the pixel grid
    and lays a faint tartan over the cloth (the Claude reviewer, 23 Dec)."""
    pitch = max(round(pitch / 0.7071 / 4), 2) * 4 * 0.7071
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    xx += x0
    yy += y0
    u, v = (xx + yy) * 0.7071 / pitch, (xx - yy) * 0.7071 / pitch
    s = 0.5 + 0.25 * (np.cos(2 * np.pi * u) + np.cos(2 * np.pi * v))
    grid = np.linspace(0, 1, 201)
    tile = 0.5 + 0.25 * (np.cos(2 * np.pi * grid)[:, None] + np.cos(2 * np.pi * grid)[None, :])
    q = np.quantile(tile, 1 - grid)                  # threshold that leaves `grid` of the area inked
    thr = np.interp(coverage, grid, q).astype(np.float32)
    return np.clip((s - thr) / 0.07 + 0.5, 0, 1) * (coverage > 0.02)


def hatch(shape, width, pitch, angle, wobble, x0, y0):
    """Parallel pen strokes; `width` is the share of each pitch that is ink."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    a = math.radians(angle)
    q = ((xx + x0) * math.sin(a) - (yy + y0) * math.cos(a) + wobble) / pitch
    stripe = np.abs(q - np.floor(q) - 0.5) * 2       # 0 at the middle of a stroke
    return np.clip((width - stripe) / (1.6 / pitch) + 0.5, 0, 1) * (width > 0.03)


def detail_pass(sess, crop, box, weight, level, min_len=14):
    """One small form (a face, a hand) drawn alone, filling the model's tile, because the model draws eyes, lips and fingers
    well only at that size. Its sure lines get a pen `weight` (pixels of `crop`) and come back at the crop's size.
    box: x0, y0, x1, y1 in crop pixels. Returns ink 0..1 for that box, and the box clipped to the crop."""
    import ink_lines
    H, W = crop.shape[:2]
    x0, y0, x1, y1 = max(int(box[0]), 0), max(int(box[1]), 0), min(int(box[2]), W), min(int(box[3]), H)
    part = crop[y0:y1, x0:x1]
    h, w = part.shape[:2]
    s = min(ink_lines.TILE / max(h, w), 2.0)          # beyond twice the master's size the photo has nothing more to give
    small = cv2.resize(part, (round(w * s), round(h * s)), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    sq = cv2.copyMakeBorder(small, 0, ink_lines.TILE - small.shape[0], 0, ink_lines.TILE - small.shape[1], cv2.BORDER_REFLECT)
    drawn = np.clip(ink_lines.one(sess, sq)[:small.shape[0], :small.shape[1]], 0, 1)
    # a line is kept whole once any part of it is sure (hysteresis, as in Canny 1986): a closed mouth or an eyelid that the
    # model draws firmly in the middle and faintly at its ends stays one stroke instead of three dashes
    weak = (drawn < min(level + 0.16, 0.93)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    has_sure = np.zeros(n, bool)
    has_sure[np.unique(labels[drawn < level])] = True
    long_enough = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= min_len * s      # a line, not a fleck
    keep = has_sure & long_enough
    keep[0] = False
    sure = keep[labels].astype(np.uint8)
    d = max(1, int(round(weight * s - 2)))
    wide = cv2.dilate(sure, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))).astype(np.float32)
    wide = cv2.GaussianBlur(wide, (0, 0), 0.8)
    return np.clip(cv2.resize(wide, (w, h), interpolation=cv2.INTER_AREA), 0, 1), (x0, y0, x1, y1)


def ink_layer(rgb, mask, faces, opts):
    """Ink coverage 0..1 for the masked subject. rgb: uint8 at master size; mask: float 0..1."""
    k = rgb.shape[1] / 1440
    ys, xs = np.where(mask > 0.05)
    pad = int(40 * k)
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad, rgb.shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad, rgb.shape[1])
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    if opts.get("smooth"):                           # film grain and denim weave come out as a mess of flecks: take them out of everything but the faces first
        flat = cv2.resize(crop, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        for _ in range(3):
            flat = cv2.bilateralFilter(flat, 0, float(opts["smooth"]), 5 * k)
        flat = cv2.resize(flat, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)
        keep = np.zeros(crop.shape[:2], np.float32)
        for f in faces:
            fx, fy, fw, fh = f["box"]
            cv2.rectangle(keep, (int(fx - x0 - 0.45 * fw), int(fy - y0 - 0.55 * fh)), (int(fx - x0 + 1.45 * fw), int(fy - y0 + 1.25 * fh)), 1.0, -1)
        if opts.get("cloth"):                        # a collar under a chin is still cloth
            collar = Image.fromarray(keep * 255).convert("L")
            for shape in opts["cloth"]:
                ImageDraw.Draw(collar).polygon([(px_ * rgb.shape[1] / PHONE[0] - x0, py_ * rgb.shape[1] / PHONE[0] - y0) for px_, py_ in shape], fill=0)
            keep = np.asarray(collar, np.float32) / 255
        keep = cv2.GaussianBlur(keep, (0, 0), 12 * k)[..., None]
        crop = np.ascontiguousarray(np.clip(crop * keep + flat * (1 - keep), 0, 255).astype(np.uint8))
    sm = cv2.bilateralFilter(crop, 0, 30, 4 * k)
    sm = cv2.bilateralFilter(sm, 0, 22, 3 * k)
    hsv = cv2.cvtColor(sm, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue, sat, val = hsv[..., 0] * 2, hsv[..., 1] / 255, hsv[..., 2] / 255
    luma = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    tone = 0.5 * luma + 0.5 * val                    # a blue hoodie reads as mid, black hair as black
    hard_skin = ((hue < 42) | (hue > 338)) & (sat > 0.10) & (sat < 0.78) & (val > 0.36)
    skin = cv2.GaussianBlur(hard_skin.astype(np.float32), (0, 0), 3 * k)
    cloth = cv2.GaussianBlur(((sat > 0.38) & (val > 0.22) & ~hard_skin).astype(np.float32), (0, 0), 3 * k)
    if opts.get("cloth"):                            # closed shapes (phone-frame points) that are cloth whatever their colour: grey or dark denim gets dots
        ps = rgb.shape[1] / PHONE[0]                 # and folds, not the strokes meant for hair
        named = Image.new("L", (cloth.shape[1], cloth.shape[0]), 0)
        for shape in opts["cloth"]:
            ImageDraw.Draw(named).polygon([(px_ * ps - x0, py_ * ps - y0) for px_, py_ in shape], fill=255)
        named = cv2.GaussianBlur(np.asarray(named, np.float32) / 255, (0, 0), 3 * k)
        cloth = np.maximum(cloth, named * (1 - skin))
    lips = np.zeros_like(cloth)                      # a red mouth is not cloth: dots there look like braces
    for f in faces:
        fx, fy, fw, fh = f["box"]
        cv2.rectangle(lips, (int(fx - x0 + 0.12 * fw), int(fy - y0 + 0.55 * fh)), (int(fx - x0 + 0.88 * fw), int(fy - y0 + 0.98 * fh)), 1.0, -1)
    cloth = cloth * (1 - cv2.GaussianBlur(lips, (0, 0), 4 * k))
    plain = np.clip(1 - skin - cloth, 0, 1)
    if opts.get("subject", "person") != "person":     # fur, feathers, things: no skin, no cloth; tone alone decides the strokes
        hard_skin = np.zeros_like(hard_skin)
        skin, cloth, plain = np.zeros_like(skin), np.zeros_like(cloth), np.ones_like(plain)

    h, w = tone.shape
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = flow(tone, 4 * k)
    se = opts.get("line", 1.5) * k
    g1 = gauss_along(gauss_along(tone, nx, ny, se, X, Y), -ny, nx, 3.5 * k, X, Y)
    g2 = gauss_along(gauss_along(tone, nx, ny, se * 1.6, X, Y), -ny, nx, 3.5 * k, X, Y)
    p = opts.get("sharpen", 20.0)
    xdog = (1 + p) * g1 - p * g2
    eps = opts.get("black", 0.33)
    solid = (xdog < eps).astype(np.uint8)
    solid = despeckle(solid, int(26 * k * k), int(14 * k * k))
    lines = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 0.6)
    lines = np.clip((lines - 0.5) * 3 + 0.5, 0, 1)

    inside = mask[y0:y1, x0:x1] > 0.5
    face = np.zeros((h, w), np.float32)
    for f in faces:
        fx, fy, fw, fh = f["box"]
        cv2.rectangle(face, (int(fx - x0 - 0.1 * fw), int(fy - y0 - 0.25 * fh)), (int(fx - x0 + 1.1 * fw), int(fy - y0 + 1.1 * fh)), 1.0, -1)
    face = cv2.GaussianBlur(face, (0, 0), 6 * k)

    # finer lines where the big pass leaves a form undrawn: knuckles and fingers, folds in cloth, nose and lips
    dog = g1 - g2
    need = opts.get("detail_face", 0.016) * face + (1 - face) * (opts.get("detail_skin", 0.006) * skin + opts.get("detail_cloth", 0.009) * cloth + 0.02 * plain)
    fine = ((dog < -need) & inside).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fine, connectivity=8)
    long_enough = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= 16 * k
    long_enough[0] = False
    fine = long_enough[labels].astype(np.float32)
    fine = np.clip((cv2.GaussianBlur(fine, (0, 0), 0.6) - 0.5) * 3 + 0.5, 0, 1)

    dark = 1 - tone
    wob = noise((h, w), 40 * k, 7) * 2.2 * k
    soft = cv2.GaussianBlur(tone, (0, 0), 5 * k)
    sel = (cloth > 0.6) & inside
    lo, hi = (np.percentile(soft[sel], [8, 92]) if sel.sum() > 500 else (0.3, 0.7))

    pet = opts.get("subject", "person") != "person"
    if opts.get("lines", "model") == "model":
        # the outlines come from a published line-drawing model (ink_lines.py); the pass above then only fills what is truly
        # dark (hair, brows, pupils, the deep folds), so no edge is drawn twice
        import ink_lines
        drawn = cv2.GaussianBlur(ink_lines.draw_fit(crop, opts.get("model", "anime")), (0, 0), 0.8 * k)
        level = opts.get("pen", 0.8) - (opts.get("pen", 0.8) - opts.get("pen_face", 0.66)) * face      # on a face only the sure lines
        pen = np.clip((level - drawn) / 0.1 + 0.5, 0, 1)
        # small forms again, each alone at tile size, in place of the whole-figure pass there: every face (inside its jaw
        # line) and every "detail" box of the spec (a hand on a prop)
        wins = []
        for f in faces:
            fx, fy, fw, fh = f["box"]
            jaw = f.get("jaw") or [[fx + fw, fy + fh], [fx, fy + fh]]
            poly = np.array([[fx + fw, fy - 0.16 * fh]] + jaw + [[fx, fy - 0.16 * fh]], np.float32) - [x0, y0]
            win = np.zeros((h, w), np.uint8)
            cv2.fillPoly(win, [poly.astype(np.int32)], 1)
            r = int(0.07 * fw)
            win = cv2.dilate(win, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(np.float32)
            wins.append(((fx - 0.2 * fw - x0, fy - 0.36 * fh - y0, fx + 1.2 * fw - x0, fy + 1.2 * fh - y0), cv2.GaussianBlur(win, (0, 0), 5 * k), opts.get("weight_face", 3.4), opts.get("pen_detail", 0.72)))
        ps = rgb.shape[1] / PHONE[0]
        for bx in opts.get("detail", []):               # phone-frame pixels; a box, or {"box": [...], "pen": 0.72, "weight": 3}
            own = bx if isinstance(bx, dict) else {"box": bx}
            win = np.zeros((h, w), np.float32)
            bx0, by0, bx1, by1 = [v * ps for v in own["box"]]
            cv2.rectangle(win, (int(bx0 - x0 + 14 * k), int(by0 - y0 + 14 * k)), (int(bx1 - x0 - 14 * k), int(by1 - y0 - 14 * k)), 1.0, -1)
            # skin against skin the model is less sure, so a hand's fainter lines count (0.9); a pet's head takes 0.72
            wins.append(((bx0 - x0, by0 - y0, bx1 - x0, by1 - y0), cv2.GaussianBlur(win, (0, 0), 6 * k), own.get("weight", opts.get("weight_detail", 3.6)), own.get("pen", opts.get("pen_hand", 0.9))))
        if pet or (wins and opts.get("detail_passes", True)):
            sess = ink_lines.session(opts.get("model", "anime"))
            if pet:                                      # fur: the model's own strokes are the drawing, kept whole and given one pen
                pen, _ = detail_pass(sess, crop, (0, 0, w, h), opts.get("weight", 2.6) * k, opts.get("pen_fur", 0.52), opts.get("fur_line", 34))
            for box, win, weight, level in wins:
                part, (dx0, dy0, dx1, dy1) = detail_pass(sess, crop, box, weight * k, level)
                wv = win[dy0:dy1, dx0:dx1]
                pen[dy0:dy1, dx0:dx1] = pen[dy0:dy1, dx0:dx1] * (1 - wv) + part * wv
        shadow = (soft < lo + 0.22 * (hi - lo)).astype(np.uint8)
        if opts.get("smooth"):                       # black is for folds: a side of the garment that only falls away from the light stays in dots
            far = 90 * k
            on = (cloth > 0.5).astype(np.float32)
            around_ = cv2.GaussianBlur(tone * on, (0, 0), far) / np.maximum(cv2.GaussianBlur(on, (0, 0), far), 1e-3)
            shadow = ((soft < around_ - opts.get("fold", 0.2) * (hi - lo)) & (soft < lo + 0.5 * (hi - lo))).astype(np.uint8)
        n_h, lab_h, st_h, _ = cv2.connectedComponentsWithStats(1 - shadow, connectivity=4)      # a few dots alone in a black fold read as a hole: close it
        speck = st_h[:, cv2.CC_STAT_AREA] < 4000 * k * k
        speck[0] = False
        shadow = np.maximum(shadow, speck[lab_h].astype(np.uint8))
        if opts.get("smooth"):                       # a big shadow ends in one clean curve, not in drips; thin folds stay as they are
            b = 400
            edge_on = cv2.copyMakeBorder(shadow.astype(np.float32), b, b, b, b, cv2.BORDER_REPLICATE)
            big, thin_ = (cv2.GaussianBlur(edge_on, (0, 0), r_ * k)[b:-b, b:-b] > 0.5 for r_ in (opts.get("shadow_round", 16), 7))
            near = cv2.dilate(big.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(26 * k) + 1,) * 2)) > 0
            folds = (big | (thin_ & ~near)).astype(np.uint8)
            n_f, lab_f, st_f, _ = cv2.connectedComponentsWithStats(folds * (cloth > 0.5).astype(np.uint8), connectivity=8)
            keep_f = st_f[:, cv2.CC_STAT_AREA] > opts.get("fold_min", 6500) * k * k
            keep_f[0] = False
            shadow = cv2.dilate(keep_f[lab_f].astype(np.uint8), np.ones((3, 3), np.uint8))
        if opts.get("no_black"):                     # closed shapes (phone-frame points) of cloth that stay in dots: a fold that reads as a drip
            lit = Image.new("L", (w, h), 0)
            for shape in opts["no_black"]:
                ImageDraw.Draw(lit).polygon([(px_ * rgb.shape[1] / PHONE[0] - x0, py_ * rgb.shape[1] / PHONE[0] - y0) for px_, py_ in shape], fill=1)
            shadow = shadow * (1 - np.asarray(lit))
        gate = skin * (tone < 0.38) + plain * (tone < opts.get("fill", 0.42)) + cloth * shadow
        gate = cv2.GaussianBlur(np.clip(gate, 0, 1).astype(np.float32), (0, 0), 1.2 * k)
        lines = np.maximum(pen, lines * np.clip(gate * 2 - 0.5, 0, 1))
        fine = np.zeros_like(lines)
    tones = opts.get("tones")                        # 2: two flat sheets of dots, as a hand lays them in print manga; a photo's gradient under dots looks like a filter
    tones = [[0.40, 0.16], [-1, 0.44]] if tones == 2 else tones                       # or your own [[from this much light, this much ink], ...], lightest first
    calm = cv2.GaussianBlur(tone, (0, 0), opts.get("tone_blur", 22 if tones else 14 if opts.get("smooth") else 5) * k)     # the weave's own cloudiness is not a fold
    form = np.clip((calm - lo) / max(hi - lo, 0.05), 0, 1)            # 0 in the cloth's shadows, 1 where the light falls
    cover_ = np.clip(0.64 - 0.52 * form, 0.1, 0.7)
    if tones:
        cover_ = np.select([form >= f_ for f_, _ in tones], [c_ for _, c_ in tones], tones[-1][1]).astype(np.float32)
    dots = screentone((h, w), cover_ * cloth, opts.get("dot_pitch", 8.0) * k, x0, y0)
    pitch = opts.get("hatch_pitch", 9.0) * k
    # pen strokes that run along the form (hair strands, brushed metal): noise drawn out along the edge flow, then cut by tone
    grainy = cv2.GaussianBlur(np.random.default_rng(11).standard_normal((h, w)).astype(np.float32), (0, 0), 1.1 * k)
    along = gauss_along(grainy, -ny, nx, 9 * k, X, Y)
    along = (along - along.mean()) / (along.std() + 1e-6)
    rank = 0.5 * (1 + np.vectorize(math.erf)(along / math.sqrt(2))) if False else 1 / (1 + np.exp(-1.702 * along))
    strokes = np.clip((np.clip((dark - 0.3) * 1.5, 0, 0.72) * plain - rank) / 0.08 + 0.5, 0, 1) * (plain > 0.3) * (dark > 0.3)
    if pet and opts.get("lines", "model") == "model":
        # Fur: the model's strokes are the drawing. Tone is added sparingly and against the coat's own range (0 its lightest
        # fur, 1 its darkest), so a dark tabby keeps its stripes instead of going black: one layer of hatching on the darker
        # markings, a crossed layer on the darkest, and solid ink only for eyes and nose inside a "detail" box. Beside the long
        # sure lines (a paw against a flank, a tail against a back) the hatching stops short and leaves a light gap.
        coat = cv2.GaussianBlur(tone, (0, 0), 3.0 * k)
        c_lo, c_hi = np.percentile(coat[inside], [3, 97])
        n_dark = np.clip((c_hi - coat) / max(c_hi - c_lo, 0.05), 0, 1)
        c0, c1 = opts.get("coat_from", 0.6), opts.get("coat_deep_from", 0.84)
        # a marking is fur darker than the fur around it: a tabby's stripe, a saddle, an ear's rim
        around = cv2.GaussianBlur(coat, (0, 0), opts.get("marking_size", 34) * k)
        marking = np.clip((around - coat - 0.025) / opts.get("marking_step", 0.07), 0, 1)
        body = np.clip((n_dark - c0) / (1 - c0), 0, 1)
        # one pattern, not two (the Codex reviewer, round 2): every tone on fur is short strokes along the coat's own lie, denser
        # where the fur is darker; no straight hatching laid across it
        cover = np.maximum(np.maximum(body, marking * opts.get("marking", 0.9)) * opts.get("coat_max", 0.34),
                           np.clip((n_dark - c1) / (1 - c1), 0, 1) * opts.get("coat_deep", 0.6))
        light = np.clip((cover - rank) / 0.08 + 0.5, 0, 1) * (cover > 0.04)
        deep = np.zeros_like(light)
        n_l, lab_l, st_l, _ = cv2.connectedComponentsWithStats((pen > 0.5).astype(np.uint8), connectivity=8)
        long_line = np.maximum(st_l[:, cv2.CC_STAT_WIDTH], st_l[:, cv2.CC_STAT_HEIGHT]) >= opts.get("gap_line", 110) * k
        long_line[0] = False
        r_gap = int(opts.get("gap", 4.0) * k)
        gap = cv2.GaussianBlur(cv2.dilate(long_line[lab_l].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_gap + 1,) * 2)).astype(np.float32), (0, 0), 1.0 * k)
        forced = Image.new("L", (w, h), 0)
        for line_ in opts.get("gaps", []):               # phone-frame points
            ImageDraw.Draw(forced).line([(px_ * ps - x0, py_ * ps - y0) for px_, py_ in line_], fill=255, width=max(3, int(opts.get("gap_width", 9) * ps)), joint="curve")
        gap = np.maximum(gap, cv2.GaussianBlur(np.asarray(forced, np.float32) / 255, (0, 0), 1.2 * k))
        strokes = np.maximum(light, deep) * (1 - gap)
        in_detail = np.zeros((h, w), bool)
        for box, win, weight, level in wins:
            in_detail |= win > 0.5
        spots = ((n_dark > 0.9) & (tone < opts.get("spot_tone", 0.25)) & inside & in_detail).astype(np.uint8)   # truly black: a pupil, a nose
        n_s, lab_s, st_s, _ = cv2.connectedComponentsWithStats(spots, connectivity=8)
        small = (st_s[:, cv2.CC_STAT_AREA] < opts.get("spot", 9000) * k * k) & (st_s[:, cv2.CC_STAT_AREA] > 40 * k * k)
        small[0] = False
        lines = np.maximum(pen, cv2.GaussianBlur(small[lab_s].astype(np.float32), (0, 0), 0.8))
    skin_ref = float(np.median(tone[hard_skin & inside])) if (hard_skin & inside).any() else 0.8
    shade = hatch((h, w), np.clip((skin_ref - 0.2 - tone) * 2.2, 0, 0.26) * skin, pitch * 0.9, 60, wob, x0, y0)

    ink = np.maximum.reduce([lines, fine, dots, strokes, shade])
    if opts.get("erase"):                            # a rubber: closed shapes (phone-frame points) where nothing is drawn, the outline kept
        rub = Image.new("L", (w, h), 0)
        for shape in opts["erase"]:
            s_ = rgb.shape[1] / PHONE[0]
            ImageDraw.Draw(rub).polygon([(px_ * s_ - x0, py_ * s_ - y0) for px_, py_ in shape], fill=255)
        ink = ink * (1 - cv2.GaussianBlur(np.asarray(rub, np.float32) / 255, (0, 0), 1.5 * k))

    if opts.get("blush", True):                      # three short strokes on each cheek, as the reference draws
        layer = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(layer)
        for f in faces:
            fx, fy, fw, fh = f["box"]
            for side in (0.2, 0.8):
                cx, cy = fx + side * fw - x0, fy + 0.53 * fh - y0
                for _ in range(8):                   # a head half turned: move the strokes in until they sit on the cheek, not on its edge
                    patch = hard_skin[max(int(cy - 0.05 * fh), 0):int(cy + 0.05 * fh), max(int(cx - 0.085 * fw), 0):int(cx + 0.085 * fw)]
                    if patch.size and patch.mean() > 0.985:
                        break
                    cx += (0.02 if side < 0.5 else -0.02) * fw
                for i in (-1, 0, 1):
                    ox = i * 0.035 * fw
                    d.line([(cx + ox - 0.02 * fw, cy + 0.03 * fh), (cx + ox + 0.02 * fw, cy - 0.03 * fh)], fill=255, width=max(2, int(2.2 * k)))
        ink = np.maximum(ink, np.asarray(layer.resize((w, h)), np.float32) / 255 * (skin > 0.5))

    # flyaway strands: dark hair just outside the mask is drawn out onto the paper edge instead of being cut off
    m = mask[y0:y1, x0:x1]
    reach = cv2.dilate((m > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(11 * k) + 1,) * 2)) > 0
    near_hair = cv2.dilate(((tone < 0.3) & (m > 0.5)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(14 * k) + 1,) * 2)) > 0
    if faces:                                        # hair is round a face; a dark sleeve against a dark wood has none
        round_face = np.zeros(m.shape, np.uint8)
        for f in faces:
            fx, fy, fw, fh = f["box"]
            cv2.rectangle(round_face, (int(fx - x0 - 0.7 * fw), int(fy - y0 - 0.8 * fh)), (int(fx - x0 + 1.7 * fw), int(fy - y0 + 2.0 * fh)), 1, -1)
        near_hair &= (round_face > 0) & (cv2.dilate((cloth > 0.5).astype(np.uint8), np.ones((2 * int(14 * k) + 1,) * 2, np.uint8)) == 0)
    strands = (lines > 0.5) & reach & near_hair & (m <= 0.5) & (tone < 0.34)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(strands.astype(np.uint8), connectivity=8)
    thick = np.zeros(n)
    np.maximum.at(thick, labels.ravel(), cv2.distanceTransform(strands.astype(np.uint8), cv2.DIST_L2, 3).ravel())
    thin = (stats[:, cv2.CC_STAT_AREA] >= 10 * k * k) & (stats[:, cv2.CC_STAT_AREA] <= 900 * k * k) & (thick <= 3.4 * k)
    thin[0] = False
    strands = cv2.GaussianBlur(thin[labels].astype(np.float32), (0, 0), 0.6)

    out = np.zeros(rgb.shape[:2], np.float32)
    out[y0:y1, x0:x1] = np.maximum(ink * (m > 0.5), np.clip((strands - 0.5) * 3 + 0.5, 0, 1) * (m <= 0.5))
    return out


# ---------------------------------------------------------------- doodles and words

def wobbly(points, amount, seed):
    rng = np.random.default_rng(seed)
    pts = np.array(points, np.float32)
    return [tuple(p) for p in pts + cv2.GaussianBlur(rng.standard_normal(pts.shape).astype(np.float32), (1, 0), 2) * amount]


def doodle(kind, size, seed=1):
    """A small die-cut doodle: ink strokes on paper, drawn at 4x and scaled down. Returns RGBA."""
    ss = 4
    S = int(size * ss)
    pad = int(S * 0.2)
    C = S + 2 * pad
    ink = Image.new("L", (C, C), 0)
    body = Image.new("L", (C, C), 0)
    di, db = ImageDraw.Draw(ink), ImageDraw.Draw(body)
    c = C / 2
    wd = max(3, int(S * 0.032))

    def stroke(pts, close=False):
        pts = wobbly(pts, S * 0.006, seed + len(pts))
        if close:
            pts = pts + [pts[0], pts[1]]
        di.line(pts, fill=255, width=wd, joint="curve")
        for x, y in (pts[0], pts[-1]):
            di.ellipse([x - wd / 2, y - wd / 2, x + wd / 2, y + wd / 2], fill=255)

    if kind == "sun":
        R = S * 0.27
        ring = [(c + R * math.cos(t), c + R * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 60, endpoint=False)]
        db.polygon(ring, fill=255)
        stroke(ring, close=True)
        for i in range(13):
            t = i * 2 * math.pi / 13 + 0.2
            a, b = R * 1.3, R * (1.62 if i % 2 else 1.74)
            stroke([(c + a * math.cos(t), c + a * math.sin(t)), (c + b * math.cos(t), c + b * math.sin(t))])
            db.line([(c + a * math.cos(t), c + a * math.sin(t)), (c + b * math.cos(t), c + b * math.sin(t))], fill=255, width=wd * 2)
        for sx in (-1, 1):                           # closed, smiling eyes and three cheek strokes
            ex, ey = c + sx * R * 0.34, c - R * 0.16
            stroke([(ex + R * 0.15 * math.cos(t), ey - R * 0.14 * math.sin(t)) for t in np.linspace(0.1, math.pi - 0.1, 12)])
            for j in (-1, 0, 1):
                bx, by = c + sx * R * 0.6 + j * R * 0.085, c + R * 0.3
                di.line([(bx - R * 0.03, by + R * 0.06), (bx + R * 0.03, by - R * 0.06)], fill=255, width=max(2, wd // 3))
        stroke([(c + R * 0.26 * math.cos(t), c + R * 0.16 + R * 0.22 * math.sin(t)) for t in np.linspace(0.3, math.pi - 0.3, 14)])
    elif kind == "heart":
        pts = []
        for t in np.linspace(0, 2 * math.pi, 70, endpoint=False):
            x = 16 * math.sin(t) ** 3
            y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
            pts.append((c + x * S * 0.021, c - y * S * 0.021 - S * 0.02))
        db.polygon(pts, fill=255)
        stroke(pts, close=True)
        stroke([(c - S * 0.16 + S * 0.07 * math.cos(t), c - S * 0.1 - S * 0.07 * math.sin(t)) for t in np.linspace(1.7, 3.0, 8)])
    elif kind == "sparkle":
        for cx, cy, a in ((c - S * 0.1, c - S * 0.06, S * 0.3), (c + S * 0.24, c + S * 0.24, S * 0.14)):
            tips = [(cx, cy - a), (cx + a * 0.72, cy), (cx, cy + a), (cx - a * 0.72, cy)]
            pts = []
            for i in range(4):
                (ax, ay), (bx, by) = tips[i], tips[(i + 1) % 4]
                mx, my = cx + (ax + bx - 2 * cx) * 0.14, cy + (ay + by - 2 * cy) * 0.14
                for t in np.linspace(0, 1, 10, endpoint=False):
                    pts.append(((1 - t) ** 2 * ax + 2 * t * (1 - t) * mx + t * t * bx, (1 - t) ** 2 * ay + 2 * t * (1 - t) * my + t * t * by))
            db.polygon(pts, fill=255)
            stroke(pts, close=True)
    elif kind == "ticks":                            # three short strokes fanning out: something has been noticed
        for deg, r0, r1 in ((-32, 0.2, 0.4), (0, 0.17, 0.44), (32, 0.2, 0.4)):
            t = math.radians(deg - 90)
            pts = [(c + S * r * math.cos(t), c + S * 0.24 + S * r * math.sin(t)) for r in np.linspace(r0, r1, 5)]
            db.line(pts, fill=255, width=wd * 2)
            stroke(pts)
    else:
        raise Stop(f"no doodle called {kind}")

    shape = np.maximum(np.asarray(ink), np.asarray(body))
    r = int(S * 0.075)
    edge = cv2.dilate(shape, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    edge = cv2.GaussianBlur(edge, (0, 0), ss * 1.2)
    edge = np.clip((edge.astype(np.float32) / 255 - 0.5) * 6 + 0.5, 0, 1)
    a = np.asarray(ink, np.float32)[..., None] / 255
    rgb = PAPER * (1 - a) + INK * a
    tile = np.dstack([rgb, edge[..., None] * 255]).astype(np.uint8)
    return Image.fromarray(tile, "RGBA").resize((C // ss, C // ss), Image.LANCZOS)


def tracked(draw, x, y, text, fnt, fill, tracking):
    for ch in text:
        draw.text((x, y), ch, font=fnt, fill=fill)
        x += draw.textlength(ch, font=fnt) + tracking
    return x


def tracked_width(text, fnt, tracking):
    d = ImageDraw.Draw(Image.new("L", (4, 4)))
    return sum(d.textlength(ch, font=fnt) + tracking for ch in text) - tracking


def tiny_heart(draw, x, y, s, fill, width):
    pts = []
    for t in np.linspace(0, 2 * math.pi, 50):
        px = 16 * math.sin(t) ** 3
        py = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        pts.append((x + px * s / 32, y - py * s / 32))
    draw.line(pts, fill=fill, width=width, joint="curve")


def hand(size, small=False):
    """The reel's own two typefaces: Gaegu Bold for the big line, the tag and the chips, Gamja Flower for the small lines."""
    return ImageFont.truetype(str(HERE / "fonts" / ("GamjaFlower-Regular.ttf" if small else "Gaegu-Bold.ttf")), int(round(size)))


def star(draw, x, y, s, fill):
    """The four-pointed star after "FREE PROMPT" and "made on", its box's top left at x, y."""
    c, r, pts = 0.13, s / 2, []
    ends = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    for i in range(4):
        p, q = ends[i], ends[(i + 1) % 4]
        k = ((p[0] + q[0]) * c, (p[1] + q[1]) * c)
        for t in np.linspace(0, 1, 24):
            pts.append(tuple(x + r + r * ((1 - t) ** 2 * p[j] + 2 * t * (1 - t) * k[j] + t * t * q[j]) if j == 0 else y + r + r * ((1 - t) ** 2 * p[j] + 2 * t * (1 - t) * k[j] + t * t * q[j]) for j in (0, 1)))
    draw.polygon(pts, fill=fill)


def chip(text, u, arrow=False, mark=False):
    """A white pill in the reel's hand: "made on ..." with a star, or "swipe" with a thin arrow."""
    f, tr = hand(35.5 * u), 1.2 * u
    tw = tracked_width(text, f, tr)
    W, H = int(29 * u + tw + (17 * u + 29 * u + 26 * u if mark else 25 * u + 26 * u + 35 * u if arrow else 29 * u)), int((75 if arrow else 72) * u)
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, W - 1, H - 1], radius=H // 2, fill=CARD + (255,))
    base = H / 2 + (8.5 if arrow else 8.7) * u
    x = (27 if arrow else 28.5) * u
    for ch in text:
        d.text((x, base), ch, font=f, fill=DARK, anchor="ls")
        x += f.getlength(ch) + tr
    if mark:
        star(d, x + 17 * u, H / 2 - 20 * u, 29 * u, DARK)
    if arrow:
        ax, ay, wd = x + 25 * u, H / 2 + 2.5 * u, max(2, round(1.7 * u))
        d.line([(ax, ay), (ax + 24 * u, ay)], fill=DARK, width=wd)
        d.line([(ax + 18.5 * u, ay - 4.4 * u), (ax + 24.5 * u, ay), (ax + 18.5 * u, ay + 4.4 * u)], fill=DARK, width=wd, joint="curve")
    return im


CARD_W, CARD_H, CARD_TILT, TAG_TILT, TAG_PAD = 780, 287, 2, 7, 26          # the reel's card (DhDNR-yEROG slide 1), measured 23 Dec 2026


def title_card(t, u):
    """The reel's title card and its tag, one to one: the same type, sizes, places and colours; only the words are ours to give.
    Flat, in card units (photo pixels x u); build() turns the card 2 degrees. "size" scales it. Returns (card RGBA, tag RGBA, margin)."""
    k = u * t["size"][0] / CARD_W
    cw, ch, mg = int(CARD_W * k), int(CARD_H * k), int(100 * u)
    card = Image.new("RGBA", (cw + 2 * mg, ch + 2 * mg), CARD + (0,))
    d = ImageDraw.Draw(card)
    d.rounded_rectangle([mg, mg, mg + cw, mg + ch], radius=int(30 * k), fill=CARD + (244,))      # 95% solid: the photo just shows through

    def row(text, f, tr, cx, base, fill):
        x = mg + cx * k - tracked_width(text, f, tr) / 2
        at = [x]
        for c in text:
            d.text((x, mg + base * k), c, font=f, fill=fill + (255,), anchor="ls")
            x += f.getlength(c) + tr
            at.append(x)
        return at
    big, tr = 106, 1 * k
    while tracked_width(t["big"], hand(big * k), tr) > cw - 100 * k:      # a longer line than the reel's gets smaller type, never the edge
        big -= 2
    fb = hand(big * k)
    i = t["big"].find(t.get("mark", "\0"))
    if i >= 0:                                       # yellow behind one word, the lower half of its letters
        x = mg + 389.5 * k - tracked_width(t["big"], fb, tr) / 2 + sum(fb.getlength(c) + tr for c in t["big"][:i])
        d.rectangle([x - 1 * k, mg + 157 * k, x + tracked_width(t["mark"], fb, tr), mg + 191 * k], fill=YELLOW + (255,))
    row(t["big"], fb, tr, 389.5, 175.7, DARK)
    row(t["small"], hand(38.6 * k, True), .7 * k, 388, 79.7, GREY)
    if t.get("sub"):
        end = row(t["sub"], hand(32.4 * k, True), .5 * k, 367.8 if t.get("heart", True) else 389.5, 244.9, DARK)[-1]
        if t.get("heart", True):
            tiny_heart(d, end + 26 * k, mg + 232 * k, 27 * k, DARK, max(2, round(3 * k)))
    ft, tt = hand(47.5 * k), 2.4 * k
    text, spark = t["tag"], t.get("tag_star", True)
    tw = tracked_width(text, ft, tt)
    TW, TH = int(tw + (120 if spark else 58) * k), int(90.4 * k)      # 413 wide for the reel's two words
    tag = Image.new("RGBA", (TW, TH), YELLOW + (0,))
    dt = ImageDraw.Draw(tag)
    dt.rounded_rectangle([0, 0, TW - 1, TH - 1], radius=int(14 * k), fill=YELLOW + (255,))
    x = 29 * k
    for c in text:
        dt.text((x, 57 * k), c, font=ft, fill=DARK, anchor="ls")
        x += ft.getlength(c) + tt
    if spark:
        star(dt, x + 19 * k, 19 * k, 40 * k, DARK)
    tag = tag.rotate(t.get("tag_tilt", TAG_TILT), expand=True, resample=Image.BICUBIC, fillcolor=YELLOW + (0,))
    pad = int(TAG_PAD * k)                           # and its soft shadow, as the reel's has
    wide = Image.new("RGBA", (tag.width + 2 * pad, tag.height + 2 * pad), (40, 30, 25, 0))
    drop = Image.new("L", wide.size, 0)
    drop.paste(tag.getchannel("A").point(lambda v: v * 0.22), (pad, pad + int(5 * k)))
    wide.putalpha(drop.filter(ImageFilter.GaussianBlur(7 * k)))
    wide.alpha_composite(tag, (pad, pad))
    tag = wide
    return card, tag, mg


def over(dst, src, alpha):
    """dst (float RGB) with src (float RGB) laid on at alpha (float 0..1)."""
    return dst * (1 - alpha[..., None]) + src * alpha[..., None]


def paste_rgba(canvas, alpha_total, tile, x, y):
    """Lay an RGBA PIL tile on the float canvas at integer x, y; add its alpha to the declared-layer map."""
    t = np.asarray(tile, np.float32)
    H, W = canvas.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + t.shape[1], W), min(y + t.shape[0], H)
    if x1 <= x0 or y1 <= y0:
        return
    part = t[y0 - y:y1 - y, x0 - x:x1 - x]
    a = part[..., 3] / 255
    canvas[y0:y1, x0:x1] = over(canvas[y0:y1, x0:x1], part[..., :3], a)
    alpha_total[y0:y1, x0:x1] = np.maximum(alpha_total[y0:y1, x0:x1], a)


# ---------------------------------------------------------------- build

def readable(photo, work):
    """The photo as the rest can use it: the file itself, or a copy in work/ when a phone made it. An iPhone's HEIC goes through sips, which every
    Mac has; a photo that carries its turn as a note is turned; the iPhone's own colours (Display P3) become the screen's."""
    work.mkdir(parents=True, exist_ok=True)
    src = photo
    if photo.suffix.lower() in (".heic", ".heif", ".hif", ".avif", ".dng"):
        src = work / "from-phone.jpg"
        r = subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "best", str(photo), "--out", str(src)], capture_output=True, text=True)
        if r.returncode or not src.is_file():
            raise Stop(f"your Mac couldn't open {photo.name}: {(r.stderr or r.stdout).strip()[-200:]}")
    try:
        im = Image.open(src)
        im.load()
    except OSError:
        raise Stop(f"{photo.name} isn't a photo this can open. Export it as a JPEG and run it again")
    icc = im.info.get("icc_profile")
    foreign = bool(icc) and b"sRGB" not in icc[:4096]
    if src == photo and im.getexif().get(274, 1) == 1 and not foreign:
        return photo
    im = ImageOps.exif_transpose(im).convert("RGB")
    if foreign:
        im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"), outputMode="RGB")
    im.info.clear()
    im.save(work / "photo.png")
    return work / "photo.png"


def read_spec(path):
    """The spec, or for a bare photo the plainest one: everything automatic, exports in <photo name>-ink beside it."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text())
    return {"photo": str(path), "out": str(path.with_name(path.stem + "-ink")), "front": "auto-if-person"}


def build(spec_path):
    spec = read_spec(spec_path)
    photo = Path(spec["photo"])
    out = Path(spec["out"])
    if not photo.is_file():
        raise Stop(f"no photo at {photo}")
    before_sha, original = sha(photo), photo
    work = out / "work"
    photo = readable(photo, work)
    src = Image.open(photo).convert("RGB")
    if abs(src.width / src.height - 9 / 16) > 0.01 and not spec.get("any_ratio"):
        raise Stop(f"photo is {src.width}x{src.height}; crop it to 9:16 first (this never crops or stretches for you)")
    subject, person, faces = vision_masks(photo, work)

    if spec.get("mask"):
        if not Path(spec["mask"]).is_file():
            raise Stop(f"no mask at {spec['mask']}")
        mask = np.asarray(Image.open(spec["mask"]).convert("L"), np.float32) / 255
    else:
        mask = person if (person is not None and (person > 0.5).mean() > 0.02) else subject
    why = related(mask, subject, src.size)
    if why:
        raise Stop(f"mask doesn't belong to this photo: {why}")
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0.5).astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 0.002 * mask.size       # drops specks, such as a face on a screen that Vision took for a person
    keep[0] = False
    mask = mask * keep[labels]
    for x0, y0, x1, y1 in spec.get("worn", []):      # boxes (phone frame) where what Vision leaves out of the person joins the
        ps = src.width / PHONE[0]                    # sticker: a clip-on microphone, a strap, glasses pushed up
        x0, y0, x1, y1 = [int(v * ps) for v in (x0, y0, x1, y1)]
        mask = mask.copy()
        mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], subject[y0:y1, x0:x1])
    if spec.get("leave_out"):                        # closed shapes (phone frame) Vision took for the subject and shouldn't have: a chair's arm
        cut = Image.new("L", src.size, 0)
        for shape in spec["leave_out"]:
            ImageDraw.Draw(cut).polygon([(x * src.width / PHONE[0], y * src.width / PHONE[0]) for x, y in shape], fill=255)
        mask = mask * (1 - cv2.GaussianBlur(np.asarray(cut, np.float32) / 255, (0, 0), 1.5))
    faces = [f for f in faces if on_subject(f, mask)]     # a face on a screen or a poster isn't the subject's
    front = None
    has_person = person is not None and (person > 0.5).mean() > 0.02
    if spec.get("front") == "auto-if-person":
        spec["front"] = "auto" if has_person and not spec.get("mask") else None
    if spec.get("front") == "auto" and (person is None or (person > 0.5).mean() < 0.02):
        raise Stop('"front": "auto" needs a person in the photo (it keeps what the person holds in front); give a front mask file instead')
    if spec.get("front") == "auto":                  # whatever Vision calls subject but not person: what he holds
        front = cv2.morphologyEx(((subject > 0.5) & (person < 0.5) & (mask < 0.5)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(front, connectivity=8)
        big_part = stats[:, cv2.CC_STAT_AREA] >= 0.005 * front.size      # a held thing, not a stray wisp between the two masks
        big_part[0] = False
        front = big_part[labels].astype(np.float32)
    elif spec.get("front_polygons"):                 # corner points in the phone frame, for a ledge, a table edge, a bowl of fruit
        layer = Image.new("L", src.size, 0)
        for poly in spec["front_polygons"]:
            ImageDraw.Draw(layer).polygon([(x * src.width / PHONE[0], y * src.width / PHONE[0]) for x, y in poly], fill=255)
        front = np.asarray(layer, np.float32) / 255
    elif spec.get("front"):
        front = np.asarray(Image.open(spec["front"]).convert("L"), np.float32) / 255
        if front.shape[::-1] != src.size:
            raise Stop("front mask isn't the photo's size")
    for x0, y0, x1, y1 in spec.get("sticker_wins", []):   # boxes where the sticker stays in front (hands on a prop)
        if front is not None:
            ps = src.width / PHONE[0]
            x0, y0, x1, y1 = [int(v * ps) for v in (x0, y0, x1, y1)]
            part = np.zeros(mask.shape, np.uint8)
            part[y0:y1, x0:x1] = mask[y0:y1, x0:x1] > 0.5
            r = int((spec.get("ink", {}).get("edge", 15) + 5) * ps)
            front[cv2.dilate(part, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0] = 0

    # everything checked: from here on we write
    out.mkdir(parents=True, exist_ok=True)
    q = MASTER_W / src.width                    # photo pixels to master pixels (masks, faces)
    pq = MASTER_W / PHONE[0]                    # the spec's positions are in the 1080 x 1920 phone frame
    MW, MH = MASTER_W, int(round(src.height * q))
    base = np.asarray(src.resize((MW, MH), Image.LANCZOS))
    up = lambda m: cv2.resize(m, (MW, MH), interpolation=cv2.INTER_CUBIC)
    M = np.clip((cv2.GaussianBlur(up(mask), (0, 0), 1.5) - 0.5) * 4 + 0.5, 0, 1)
    F = np.zeros((MH, MW), np.float32)
    if front is not None:
        F = cv2.dilate(up(front), np.ones((5, 5), np.uint8))
        F = np.clip((cv2.GaussianBlur(F, (0, 0), 1.2) - 0.5) * 4 + 0.5, 0, 1)
    Image.fromarray((M * 255).astype(np.uint8)).save(out / "mask-used.png")
    Image.fromarray((F * 255).astype(np.uint8)).save(out / "front-used.png")
    faces_m = [{"box": [v * q for v in f["box"]], "jaw": [[x * q, y * q] for x, y in f.get("jaw", [])]} for f in faces]

    opts = dict(spec.get("ink", {}))
    opts.setdefault("subject", "person" if (has_person and not spec.get("mask")) or faces else "pet")   # no person found: fur and things
    ink = ink_layer(base, M, faces_m, opts)
    r = int(opts.get("edge", 15) * pq)                # paper edge, phone pixels
    hard = (cv2.GaussianBlur(M, (0, 0), 4 * pq) > 0.45).astype(np.uint8)
    edge = cv2.dilate(np.maximum(hard, (M > 0.5).astype(np.uint8)), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    A = np.clip((cv2.GaussianBlur(edge.astype(np.float32), (0, 0), 2.2 * pq) - 0.5) * 5 + 0.5, 0, 1)
    contour = np.clip(cv2.GaussianBlur(((M > 0.5) & (cv2.erode((M > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=int(2 * pq)) == 0)).astype(np.float32), (0, 0), 0.7) * 1.6, 0, 1)
    contour[:, :3] = contour[:, -3:] = 0
    contour[:3] = contour[-3:] = 0
    contour *= (cv2.dilate(F, np.ones((9, 9), np.uint8)) < 0.5)
    ink = np.maximum(ink, contour)
    grain = noise((MH, MW), 0.8, 3)[..., None] * 1.6
    sticker_rgb = np.clip(PAPER + grain, 0, 255) * (1 - ink[..., None]) + INK * ink[..., None]
    Image.fromarray(np.dstack([sticker_rgb, A[..., None] * 255]).astype(np.uint8), "RGBA").save(out / "sticker.png")
    ys, xs = np.where(A > 0.01)
    Image.open(out / "sticker.png").crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)).save(out / "sticker-trimmed.png")

    canvas = base.astype(np.float32)
    layers = np.zeros((MH, MW), np.float32)          # the declared layers: any pixel outside stays the photo's
    overlays = np.zeros((MH, MW), np.float32)        # words and doodles only, for the face check

    t = spec.get("title")
    card = tag = None
    if t:
        ss = 2
        u = pq * ss
        card, tag, mg = title_card(t, u)
        cw, ch = card.width - 2 * mg, card.height - 2 * mg
        if t.get("quad"):                            # card laid on a flat thing in the photo, corner by corner
            dst = np.float32(t["quad"]) * u
        else:
            x0, y0 = t["at"]
            w, h, r = t["size"][0], t["size"][0] * CARD_H / CARD_W, math.radians(t.get("tilt", CARD_TILT))
            mid = np.float32([x0 + w / 2, y0 + h / 2])
            turn = np.float32([[math.cos(r), math.sin(r)], [-math.sin(r), math.cos(r)]])
            dst = (np.float32([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2 @ turn.T + mid) * u
        srcq = np.float32([[mg, mg], [mg + cw, mg], [mg + cw, mg + ch], [mg, mg + ch]])
        Hm = cv2.getPerspectiveTransform(srcq, dst)
        big = np.asarray(card, np.float32)
        big[..., :3] *= big[..., 3:] / 255
        warped = cv2.warpPerspective(big, Hm, (MW * ss, MH * ss), flags=cv2.INTER_LINEAR)
        warped = cv2.resize(warped, (MW, MH), interpolation=cv2.INTER_AREA)
        card_a = warped[..., 3] / 255
        if not t.get("over"):                        # behind the drawing; "over": true lays it across the figure, as the reel's first slide has it
            canvas = canvas * (1 - card_a[..., None]) + warped[..., :3]
        layers = np.maximum(layers, card_a)
        overlays = np.maximum(overlays, card_a)

    sa = A * (1 - F)
    shadow = cv2.GaussianBlur(cv2.warpAffine(sa.astype(np.float32), np.float32([[1, 0, int(3 * pq)], [0, 1, int(6 * pq)]]), (sa.shape[1], sa.shape[0]), borderMode=cv2.BORDER_CONSTANT), (0, 0), 7 * pq) * 0.34 * (1 - F)
    shadow[shadow < 0.004] = 0
    canvas = over(canvas, np.zeros(3, np.float32), shadow * (1 - sa))
    canvas = over(canvas, sticker_rgb, sa)
    layers = np.maximum(layers, np.maximum(sa, (shadow > 0).astype(np.float32)))

    if t and t.get("over"):
        lift = cv2.GaussianBlur(cv2.warpAffine(card_a.astype(np.float32), np.float32([[1, 0, 0], [0, 1, int(8 * pq)]]), (MW, MH)), (0, 0), 9 * pq) * 0.22
        lift[lift < 0.004] = 0
        canvas = over(canvas, np.zeros(3, np.float32), lift * (1 - card_a))
        canvas = canvas * (1 - card_a[..., None]) + warped[..., :3]
        layers = np.maximum(layers, (lift > 0).astype(np.float32))

    if tag is not None:
        tg = tag.resize((tag.width // 2, tag.height // 2), Image.BOX)      # Lanczos leaves a pale dashed line along a turned edge
        k = t["size"][0] / CARD_W                    # the tag sits over the card's top left corner, as the reel's does
        tx, ty = ((np.float32(t.get("tag_at", [t["at"][0] - 30.8 * k, t["at"][1] - 76 * k])) - TAG_PAD * k) * pq).astype(int)
        paste_rgba(canvas, layers, tg, int(tx), int(ty))
        paste_rgba(np.zeros_like(canvas), overlays, tg, int(tx), int(ty))
    for dd in spec.get("doodles", []):
        tile = doodle(dd["kind"], dd["size"] * pq, dd.get("seed", 1)).rotate(dd.get("rot", 0), expand=True, resample=Image.BICUBIC)
        x, y = int(dd["x"] * pq - tile.width / 2), int(dd["y"] * pq - tile.height / 2)
        paste_rgba(canvas, layers, tile, x, y)
        paste_rgba(np.zeros_like(canvas), overlays, tile, x, y)
    for c in spec.get("chips", []):
        tile = chip(c["text"], pq * 2, c.get("arrow", False), c.get("star", False))
        tile = tile.resize((tile.width // 2, tile.height // 2), Image.LANCZOS)
        x = int(c["right"] * pq - tile.width) if "right" in c else int(c["left"] * pq)
        paste_rgba(canvas, layers, tile, x, int(c["top"] * pq))
        paste_rgba(np.zeros_like(canvas), overlays, tile, x, int(c["top"] * pq))

    master = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
    untouched = np.rint(np.clip(layers, 0, 1) * 255) == 0
    master[untouched] = base[untouched]              # outside the declared layers the photo's own pixels, bit for bit
    Image.fromarray(base).save(out / "base.png")
    Image.fromarray(master).save(out / "master.png")
    Image.fromarray(np.rint(np.clip(layers, 0, 1) * 255).astype(np.uint8)).save(out / "layers-alpha.png")
    Image.fromarray(np.rint(np.clip(overlays, 0, 1) * 255).astype(np.uint8)).save(out / "overlays-alpha.png")
    phone = Image.fromarray(master).resize((PHONE[0], round(MH * PHONE[0] / MW)), Image.LANCZOS)
    phone.save(out / "phone.png")
    phone.save(out / "phone.jpg", quality=93, subsampling=0)
    if not spec.get("any_ratio"):                    # the grid crop only means something for a 9:16 cover
        phone.crop(GRID).save(out / "grid.jpg", quality=93, subsampling=0)
        phone.crop(GRID).resize((360, 480), Image.LANCZOS).save(out / "thumb.png")
    if sha(original) != before_sha:
        raise Stop("the photo changed while we worked: exports are not to be trusted")
    return check(spec_path, before_sha)


def ocr(path):
    r = subprocess.run(["swift", str(HERE / "read_words.swift"), str(path)], capture_output=True, text=True)
    return r.stdout.strip().lower() if r.returncode == 0 else f"(reader failed: {r.stderr.strip()[-120:]})"


def check(spec_path, before_sha=None):
    spec = read_spec(spec_path)
    out, photo = Path(spec["out"]), Path(spec["photo"])
    base = np.asarray(Image.open(out / "base.png"))
    master = np.asarray(Image.open(out / "master.png"))
    layers = np.asarray(Image.open(out / "layers-alpha.png"), np.float32) / 255
    overlays = np.asarray(Image.open(out / "overlays-alpha.png"), np.float32) / 255
    M = np.asarray(Image.open(out / "mask-used.png"), np.float32) / 255
    F = np.asarray(Image.open(out / "front-used.png"), np.float32) / 255
    q = master.shape[1] / Image.open(out / "work" / "photo.png" if (out / "work" / "photo.png").exists() else photo).width
    faces = [f for f in json.loads((out / "work" / "faces.json").read_text())
             if on_subject({"box": [v * q for v in f["box"]]}, M * (F < 0.5))]     # the subject's faces, not one on a screen
    pq = master.shape[1] / PHONE[0]
    res = []

    def line(name, ok, detail):
        res.append({"check": name, "pass": bool(ok), "detail": detail})

    if spec.get("any_ratio"):
        line("master is 1440 wide, lossless (a print, not a 9:16 cover)", master.shape[1] == 1440, f"{master.shape[1]}x{master.shape[0]} PNG")
    else:
        line("master is 9:16 at 2K, lossless", master.shape[:2] == (2560, 1440) and (out / "master.png").suffix == ".png", f"{master.shape[1]}x{master.shape[0]} PNG")
    outside = layers <= 0
    diff = int((master[outside] != base[outside]).any(axis=-1).sum())
    line("pixels outside the declared layers are the photo's own", diff == 0, f"{diff} of {int(outside.sum())} outside pixels differ ({outside.mean():.1%} of the frame is outside)")
    worst = int(((face_map(faces, overlays.shape, q) > 0) & (overlays > 0)).sum())
    if not (overlays > 0).any():
        line("no word or doodle on a face", True, "this picture has no words or doodles")
    elif faces or not spec.get("keep_clear"):
        line("no word or doodle on a face", worst == 0 and len(faces) > 0,
             f"{len(faces)} face(s) found; {worst} overlay pixels inside the face outline grown by 5%" + ("" if faces else '. With no face to go by, give the head as a "keep_clear" box'))
    inked = (M > 0.9) & (F < 0.1) & (overlays <= 0)
    if inked.sum() < 1000:
        line("the subject shows", False, "almost none of the sticker is visible: check the front mask")
        inked = M > 0.9
    lum = cv2.cvtColor(master, cv2.COLOR_RGB2GRAY)[inked].astype(np.float32)
    grey = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)[inked].astype(np.float32)
    lo, hi = float(INK.mean()) + 45, float(PAPER.mean()) - 45
    mid = float(((lum > lo) & (lum < hi)).mean())
    mid_grey = float(((grey > lo) & (grey < hi)).mean())
    # a pen line's edge is soft for about two pixels at 2K; grey anywhere else would be tone that isn't ink. So count the
    # in-between pixels that lie more than two pixels from any ink-to-paper edge: fine fur strokes pass, a grey photo doesn't.
    k5 = np.ones((5, 5), np.uint8)

    def flat_grey(img):
        L = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        is_ink = (L < (lo + hi) / 2).astype(np.uint8)
        at_edge = (cv2.dilate(is_ink, k5) > 0) & (cv2.erode(is_ink, k5) == 0)
        return float((((L > lo) & (L < hi)) & ~at_edge)[inked].mean())

    flat, flat_photo = flat_grey(master), flat_grey(base)
    line("subject is ink on paper, not a grey photo", flat < 0.02 and flat_photo > 5 * flat,
         f"{flat:.1%} of subject pixels are grey more than two pixels from an ink edge (2% allowed); a plain black-and-white of the same pixels has {flat_photo:.1%}. Counting every soft line edge too: {mid:.1%} against {mid_grey:.1%}")
    t = spec.get("title", {})
    if t:
        want = [w for w in t["big"].lower().split()]
        for name, f in (("phone", "phone.png"), ("grid thumbnail 360 px wide", "thumb.png")):
            got = ocr(out / f)
            line(f"title read back by Apple's text reader: {name}", all(w in got for w in want), f"wanted {' '.join(want)!r}; read {got[:160]!r}")
    if spec.get("keep_clear"):                      # a head Vision has no face for (a pet's), given as a box
        x0, y0, x1, y1 = [int(v * pq) for v in spec["keep_clear"]]
        n = int((overlays[y0:y1, x0:x1] > 0).sum())
        line("no word or doodle on the head", n == 0, f"{n} overlay pixels inside the box {spec['keep_clear']}")
    if spec.get("private_box"):
        x0, y0, x1, y1 = [int(v * pq) for v in spec["private_box"]]
        covered = float((overlays[y0:y1, x0:x1] >= 0.999).mean())
        line("private area fully covered by an opaque layer", covered == 1.0, f"{covered:.2%} of the box {spec['private_box']} is under a solid layer")
    now = sha(photo)
    line("the photo itself was not written to", before_sha is None or now == before_sha, f"sha256 {now[:16]} before and after" if before_sha else f"sha256 {now[:16]}")
    report = {"spec": str(spec_path), "photo": str(photo), "out": str(out), "checks": res, "pass": all(r["pass"] for r in res)}
    (out / "check.json").write_text(json.dumps(report, indent=1))
    text = "\n".join(f"{'PASS' if r['pass'] else 'FAIL'}  {r['check']}: {r['detail']}" for r in res)
    (out / "check.log").write_text(text + f"\n{'ALL PASS' if report['pass'] else 'FAILED'}\n")
    print(text)
    return report["pass"]


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("make", "check"):
        sys.exit(__doc__)
    try:
        ok = build(sys.argv[2]) if sys.argv[1] == "make" else check(sys.argv[2])
    except Stop as e:
        print(f"STOPPED, nothing exported: {e}", file=sys.stderr)
        sys.exit(3)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

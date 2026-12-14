"""Separate each slide into a clean background plate + element layers.

Elements (text, drinks, card, logo, handle) are cut out with tight alpha masks
so they can move on their own; the holes they leave are inpainted so the
background can flow (wave motion) underneath without any blurred patches.
Results are cached in cache/<n>.npz.
"""
import os
import sys

import cv2
import numpy as np

W, H = 1080, 1920
S = 1.25  # 864px source width -> 1080
STRETCH = 260  # rows of the clean plate stretched to fill top/bottom margins

LOGO = (300, 72, 565, 152)

SLIDES = {
    1: [("logo", LOGO), ("title", (55, 180, 815, 512)), ("drink", (205, 560, 655, 1015)),
        ("handle", (300, 1040, 565, 1105))],
    2: [("logo", LOGO), ("kicker", (185, 200, 680, 284)), ("band", (35, 240, 832, 508)),
        ("sub", (180, 500, 685, 608)), ("objects", (110, 630, 770, 1020)),
        ("handle", (300, 1040, 565, 1105))],
    3: [("logo", LOGO), ("title", (55, 185, 810, 395)), ("objects", (128, 395, 772, 845)),
        ("name", (290, 848, 575, 935)), ("sub", (175, 935, 690, 1020)),
        ("handle", (300, 1040, 565, 1105))],
    4: [("title", (190, 105, 675, 186)), ("sub", (155, 186, 710, 282)),
        ("card", (145, 298, 708, 1062)), ("handle", (300, 1062, 565, 1115))],
    5: [("logo", LOGO), ("title", (105, 185, 760, 318)), ("sub", (145, 320, 720, 414)),
        ("char", (200, 450, 665, 1005)), ("handle", (300, 1052, 565, 1112))],
}


def prep(n, src_path, out_dir):
    src = cv2.cvtColor(cv2.imread(src_path), cv2.COLOR_BGR2RGB)
    sh, sw = src.shape[:2]
    ih = round(sh * W / sw)
    img = cv2.resize(src, (W, ih), interpolation=cv2.INTER_LANCZOS4)
    oy = (H - ih) // 2

    taken = np.zeros((ih, W), np.uint8)
    layers = []
    for name, (x0, y0, x1, y1) in SLIDES[n]:
        X0, Y0, X1, Y1 = int(x0 * S), int(y0 * S), int(x1 * S), int(y1 * S)
        Y1 = min(Y1, ih)
        # background estimate for the box: inpaint the whole box from its border
        boxmask = np.zeros((ih, W), np.uint8)
        boxmask[Y0:Y1, X0:X1] = 255
        pad = 40
        cx0, cy0 = max(0, X0 - pad), max(0, Y0 - pad)
        cx1, cy1 = min(W, X1 + pad), min(ih, Y1 + pad)
        sub = img[cy0:cy1, cx0:cx1]
        est = cv2.inpaint(sub, boxmask[cy0:cy1, cx0:cx1], 9, cv2.INPAINT_TELEA)
        est = cv2.GaussianBlur(est, (0, 0), 6)
        diff = np.abs(sub.astype(np.int16) - est.astype(np.int16)).max(axis=2).astype(np.uint8)
        diff = cv2.GaussianBlur(diff, (0, 0), 1.2)
        m = (diff > 28).astype(np.uint8) * 255
        m[:Y0 - cy0, :] = 0
        m[Y1 - cy0:, :] = 0
        m[:, :X0 - cx0] = 0
        m[:, X1 - cx0:] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        # drop specks, fill holes of the remaining shapes
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(m)
        for c in cnts:
            if cv2.contourArea(c) > 60:
                cv2.drawContours(filled, [c], -1, 255, -1)
        core = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        # soft halo: faint glows around the element travel with it
        region = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71)))
        bm = np.zeros_like(region)
        bm[max(0, Y0 - 20 - cy0):Y1 + 20 - cy0, max(0, X0 - 20 - cx0):X1 + 20 - cx0] = 255
        region = cv2.GaussianBlur(np.minimum(region, bm), (0, 0), 8).astype(np.float32) / 255.0
        softd = cv2.GaussianBlur(diff, (0, 0), 3).astype(np.float32)
        soft = np.clip((softd - 7) / 26.0, 0, 1) * region
        a = np.maximum(cv2.GaussianBlur(core, (0, 0), 1.6).astype(np.float32) / 255.0, soft)
        a8 = (a * 255).astype(np.uint8)
        full = np.zeros((ih, W), np.uint8)
        full[cy0:cy1, cx0:cx1] = a8
        full = np.where(taken > 200, 0, full).astype(np.uint8)  # earlier layers own their pixels
        taken = np.maximum(taken, full)
        ys, xs = np.nonzero(full > 4)
        if len(xs) == 0:
            continue
        bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        alpha = full[by0:by1, bx0:bx1]
        rgba = np.dstack([img[by0:by1, bx0:bx1], alpha])
        layers.append((name, rgba, (bx0, by0 + oy)))

    hole = cv2.dilate((taken > 10).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    clean = cv2.inpaint(img, hole, 12, cv2.INPAINT_TELEA)
    # soften only inside the filled holes so no streaks remain
    soft = cv2.GaussianBlur(clean, (0, 0), 9)
    hm = cv2.GaussianBlur(hole, (0, 0), 6)[..., None] / 255.0
    clean = (clean * (1 - hm) + soft * hm).astype(np.uint8)

    # full-frame plate: stretch the outer rows of the clean plate into the margins
    plate = np.zeros((H, W, 3), np.uint8)
    plate[oy:oy + ih] = clean
    top = cv2.resize(clean[:STRETCH], (W, oy + STRETCH), interpolation=cv2.INTER_CUBIC)
    plate[:oy + STRETCH] = top
    bot_h = H - (oy + ih) + STRETCH
    bot = cv2.resize(clean[ih - STRETCH:], (W, bot_h), interpolation=cv2.INTER_CUBIC)
    plate[H - bot_h:] = bot
    # full design frame (for the intro card)
    design = img

    out = {"plate": plate, "design": design, "oy": np.array(oy)}
    for i, (name, rgba, pos) in enumerate(layers):
        out[f"L{i}_{name}"] = rgba
        out[f"P{i}_{name}"] = np.array(pos)
    np.savez_compressed(os.path.join(out_dir, f"{n}.npz"), **out)
    return plate, layers, oy


if __name__ == "__main__":
    slides_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    for n in range(1, 6):
        plate, layers, oy = prep(n, f"{slides_dir}/{n}.jpg", out_dir)
        # debug preview: plate + layer outlines
        dbg = plate.copy()
        for name, rgba, (x, y) in layers:
            a = rgba[..., 3:4] / 255.0
            h, w = rgba.shape[:2]
            dbg[y:y + h, x:x + w] = (dbg[y:y + h, x:x + w] * (1 - a) + rgba[..., :3] * a).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, f"plate_{n}.jpg"), cv2.cvtColor(plate, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(out_dir, f"comp_{n}.jpg"), cv2.cvtColor(dbg, cv2.COLOR_RGB2BGR))
        print(n, [l[0] for l in layers])

import math
import os
import shutil
import sys
import time
import numpy as np

# Enable 24-bit ANSI TrueColor in Windows terminal
os.system("")

# --- Auto-fit to your current VS Code terminal size ---
cols, rows = shutil.get_terminal_size((140, 45))
W = max(60, cols - 1)
H = max(28, rows - 2)      # Leaves 1 row for the status bar
FPS = 24
BUILD_DURATION = 5.0       # Seconds to sweep-build from left to right

# Normalized coordinate grids: X in [0..1] (left->right), Y in [0..1] (top->bottom)
Y, X = np.meshgrid(
    np.linspace(0.0, 1.0, H, dtype=np.float32),
    np.linspace(0.0, 1.0, W, dtype=np.float32),
    indexing="ij",
)

rng = np.random.default_rng(42)
BUILD_JITTER = rng.uniform(-0.04, 0.04, size=(H, W)).astype(np.float32)
NOISE = rng.uniform(-1.0, 1.0, size=(H, W)).astype(np.float32)

# --- Pre-generate Tree Bulbs (normalized coords) ---
BULB_COLORS = np.array([
    [255, 55, 55],     # Red
    [255, 220, 65],    # Gold
    [65, 200, 255],    # Ice Blue
    [75, 255, 130],    # Emerald
    [255, 110, 225],   # Pink
], dtype=np.float32)

bulbs = []
for row in range(13):
    by = 0.20 + row * 0.032
    half_w = 0.018 + row * 0.011
    count = 2 + row // 2
    for j in range(count):
        bx = 0.48 - half_w + (2.0 * half_w) * (j + 0.5) / count + float(rng.uniform(-0.008, 0.008))
        bulbs.append((by, bx, BULB_COLORS[(row + j) % len(BULB_COLORS)]))
NB = len(bulbs)
BULB_IDX = np.arange(NB, dtype=np.float32)

# --- Snowflakes inside Window (x: 0.60..0.85, y: 0.14..0.50) ---
snow_x = rng.uniform(0.605, 0.845, size=65).astype(np.float32)
snow_y = rng.uniform(0.145, 0.495, size=65).astype(np.float32)
snow_spd = rng.uniform(0.07, 0.16, size=65).astype(np.float32)

# --- Fireplace Embers ---
ember_x = rng.uniform(0.11, 0.24, size=14).astype(np.float32)
ember_y = rng.uniform(0.47, 0.62, size=14).astype(np.float32)
ember_spd = rng.uniform(0.08, 0.16, size=14).astype(np.float32)

# --- Radial Lighting Masks ---
FIRE_GLOW = np.clip(1.0 - (((X - 0.175) / 0.28) ** 2 + ((Y - 0.65) / 0.30) ** 2), 0.0, 1.0) ** 1.6
STAR_GLOW = np.clip(1.0 - (((X - 0.48) / 0.055) ** 2 + ((Y - 0.14) / 0.065) ** 2), 0.0, 1.0) ** 2.0


def hash01(i):
    return (np.sin(i * 127.1 + 311.7) * 43758.5453) % 1.0


def levels(t):
    tw = 0.60 + 0.28 * np.sin(t * (1.8 + 2.4 * hash01(BULB_IDX)) + hash01(BULB_IDX + 13) * 6.28)
    beat_group = int(t * 2.2) % 4
    tw += np.where((BULB_IDX.astype(int) % 4) == beat_group, 0.38, -0.10)
    return np.clip(tw, 0.20, 1.0)


def build_static_background():
    fb = np.zeros((H, W, 3), dtype=np.float32)

    # 1. Warm Wood Walls (y < 0.66)
    wall = Y < 0.66
    w_shade = 0.72 + 0.30 * (Y / 0.66)
    fb[wall, 0] = 148 * w_shade[wall] + NOISE[wall] * 8
    fb[wall, 1] = 104 * w_shade[wall] + NOISE[wall] * 6
    fb[wall, 2] = 66 * w_shade[wall] + NOISE[wall] * 4
    # Horizontal paneling seams & baseboard
    seams = wall & (((Y * 18).astype(int) != ((Y * 18) - 0.15).astype(int)))
    fb[seams] *= 0.84
    fb[(Y >= 0.635) & (Y < 0.66)] = [92, 56, 32]

    # 2. Perspective Wood Plank Floor (y >= 0.66)
    floor = Y >= 0.66
    f_shade = 0.80 + 0.28 * ((Y - 0.66) / 0.34)
    fb[floor, 0] = 136 * f_shade[floor] + NOISE[floor] * 6
    fb[floor, 1] = 86 * f_shade[floor] + NOISE[floor] * 4
    fb[floor, 2] = 48 * f_shade[floor] + NOISE[floor] * 3
    plank_lines = floor & (((Y * 26) % 1.0) < 0.14)
    fb[plank_lines] *= 0.78

    # 3. Brick Fireplace (Left: x 0.02..0.33, y 0.08..0.67)
    fp = (X >= 0.02) & (X <= 0.33) & (Y >= 0.08) & (Y <= 0.67)
    row_i = ((Y - 0.08) * 20).astype(int)
    off = (row_i % 2) * 0.5
    col_f = (X - 0.02) * 18 + off
    mortar = (((Y - 0.08) * 20) % 1.0 < 0.16) | ((col_f % 1.0) < 0.12)
    b_var = (((row_i * 31 + col_f.astype(int)) * 37) % 28) - 14
    fb[fp, 0] = 165 + b_var[fp]
    fb[fp, 1] = 128 + b_var[fp] * 0.8
    fb[fp, 2] = 104 + b_var[fp] * 0.7
    fb[fp & mortar] = [102, 86, 74]

    # Mantel, shadow, hearth & firebox
    fb[(X >= 0.01) & (X <= 0.34) & (Y >= 0.38) & (Y <= 0.41)] = [110, 64, 38]
    fb[(X >= 0.015) & (X <= 0.335) & (Y > 0.41) & (Y <= 0.425)] = [52, 28, 16]
    fb[(X >= 0.01) & (X <= 0.34) & (Y >= 0.66) & (Y <= 0.70)] = [172, 152, 136]
    fb[(X >= 0.08) & (X <= 0.27) & (Y >= 0.45) & (Y <= 0.66)] = [24, 14, 10]

    # Wreath above mantel
    wr_d = ((X - 0.175) / 0.055) ** 2 + ((Y - 0.245) / 0.072) ** 2
    wr = (wr_d >= 0.36) & (wr_d <= 1.08)
    fb[wr, 0] = 36 + NOISE[wr] * 14
    fb[wr, 1] = 128 + NOISE[wr] * 18
    fb[wr, 2] = 48 + NOISE[wr] * 10
    # Red bow
    fb[(X >= 0.155) & (X <= 0.195) & (Y >= 0.31) & (Y <= 0.345)] = [235, 42, 42]

    # Garland & 3 stockings
    garland_y = 0.43 + 0.018 * np.abs(np.sin(X * 28.0))
    gar = (X >= 0.02) & (X <= 0.33) & (np.abs(Y - garland_y) < 0.015)
    fb[gar] = [38, 132, 52]
    for sx in (0.10, 0.17, 0.24):
        fb[(X >= sx) & (X <= sx + 0.022) & (Y >= 0.44) & (Y <= 0.46)] = [245, 240, 232]
        fb[(X >= sx) & (X <= sx + 0.022) & (Y > 0.46) & (Y <= 0.53)] = [225, 42, 42]
        fb[(X >= sx + 0.008) & (X <= sx + 0.036) & (Y >= 0.51) & (Y <= 0.54)] = [225, 42, 42]

    # 4. Bookshelf (Far Right: x >= 0.91)
    fb[(X >= 0.91) & (Y >= 0.14) & (Y <= 0.68)] = [88, 50, 26]
    book_cols = np.array([
        [205, 52, 48], [55, 125, 180], [225, 175, 58],
        [62, 150, 78], [160, 75, 148], [218, 112, 52],
    ], dtype=np.float32)
    for sy in (0.24, 0.35, 0.46, 0.57, 0.67):
        fb[(X >= 0.91) & (np.abs(Y - sy) < 0.01)] = [58, 30, 16]
        if sy < 0.67:
            for k in range(6):
                bx0 = 0.92 + k * 0.013
                col = book_cols[(int(sy * 100) + k) % len(book_cols)]
                fb[(X >= bx0) & (X < bx0 + 0.011) & (Y >= sy - 0.075) & (Y < sy - 0.01)] = col

    # 5. Red, Green & Gold Christmas Rug (Perspective Diamond)
    rug_d = np.abs(X - 0.36) / 0.30 + np.abs(Y - 0.83) / 0.16
    m_rug = rug_d <= 1.0
    fb[m_rug] = [240, 230, 205]
    fb[rug_d <= 0.89] = [195, 38, 38]
    fb[rug_d <= 0.60] = [240, 208, 115]
    fb[rug_d <= 0.52] = [38, 128, 64]
    fb[m_rug] += NOISE[m_rug, None] * 8.0

    # 6. Christmas Tree (Center: x ~ 0.48, y 0.15..0.62)
    fb[(X >= 0.465) & (X <= 0.495) & (Y >= 0.59) & (Y <= 0.68)] = [88, 48, 24]
    tier = ((Y - 0.15) * 11.0) % 1.0
    half_w = 0.012 + (Y - 0.15) * 0.31 + tier * 0.022
    tree = (Y >= 0.15) & (Y <= 0.62) & (np.abs(X - 0.48) <= half_w)
    side_shade = 1.15 - 0.32 * ((X - (0.48 - half_w)) / np.maximum(0.01, 2.0 * half_w))
    fb[tree, 0] = 28 * side_shade[tree] + NOISE[tree] * 8
    fb[tree, 1] = 128 * side_shade[tree] + NOISE[tree] * 14
    fb[tree, 2] = 46 * side_shade[tree] + NOISE[tree] * 8

    # Presents under tree
    presents = [
        (0.61, 0.69, 0.37, 0.43, [220, 44, 44], [250, 222, 85]),
        (0.63, 0.69, 0.44, 0.50, [52, 130, 210], [245, 245, 245]),
        (0.60, 0.69, 0.51, 0.57, [238, 182, 50], [210, 38, 38]),
    ]
    for y0, y1, x0, x1, bc, rc in presents:
        fb[(Y >= y0) & (Y <= y1) & (X >= x0) & (X <= x1)] = bc
        fb[(Y >= y0) & (Y <= y1) & (np.abs(X - (x0 + x1) * 0.5) < 0.005)] = rc
        fb[(np.abs(Y - (y0 + y1) * 0.5) < 0.008) & (X >= x0) & (X <= x1)] = rc

    # 7. Cozy Green Armchair & Knit Blanket
    fb[(X >= 0.58) & (X <= 0.77) & (Y >= 0.49) & (Y <= 0.69)] = [40, 98, 72]
    fb[(X >= 0.56) & (X <= 0.79) & (Y >= 0.60) & (Y <= 0.75)] = [52, 126, 92]
    fb[(X >= 0.56) & (X <= 0.79) & (Y >= 0.72) & (Y <= 0.75)] = [32, 76, 56]
    fb[(X >= 0.58) & (X <= 0.60) & (Y >= 0.75) & (Y <= 0.79)] = [28, 62, 46]
    fb[(X >= 0.75) & (X <= 0.77) & (Y >= 0.75) & (Y <= 0.79)] = [28, 62, 46]
    # Draped knit blanket
    blk = (X >= 0.67) & (X <= 0.78) & (Y >= 0.56) & (Y <= 0.74)
    knit = np.where((((X * 120).astype(int) + (Y * 60).astype(int)) % 2) == 0, 16.0, -12.0)
    fb[blk, 0] = 216 + knit[blk]
    fb[blk, 1] = 194 + knit[blk]
    fb[blk, 2] = 164 + knit[blk]

    # 8. Side Table & Red Mug
    tbl = (((X - 0.855) / 0.062) ** 2 + ((Y - 0.69) / 0.032) ** 2) <= 1.0
    fb[tbl] = [178, 118, 70]
    fb[(X >= 0.848) & (X <= 0.862) & (Y >= 0.72) & (Y <= 0.84)] = [126, 78, 42]
    fb[(X >= 0.82) & (X <= 0.89) & (Y >= 0.83) & (Y <= 0.85)] = [110, 66, 34]
    fb[(X >= 0.84) & (X <= 0.868) & (Y >= 0.635) & (Y <= 0.675)] = [235, 52, 52]

    # 9. Cool Moonlight Spill from Window
    moon = np.clip(1.0 - (((X - 0.725) / 0.20) ** 2 + ((Y - 0.38) / 0.36) ** 2), 0.0, 1.0) * 0.18
    fb = fb * (1.0 - moon[:, :, None]) + np.array([95, 160, 245]) * moon[:, :, None]

    return np.clip(fb, 0, 255)


STATIC_BG = build_static_background()


def render_frame(t, dt):
    fb = STATIC_BG.copy()

    # --- 1. Window (Night Sky, Snowy Hills, Pines, Falling Snow) ---
    win = (X >= 0.60) & (X <= 0.85) & (Y >= 0.14) & (Y <= 0.50)
    sky_g = np.clip((Y - 0.14) / 0.36, 0.0, 1.0)
    fb[win, 0] = 18 + 24 * sky_g[win]
    fb[win, 1] = 32 + 34 * sky_g[win]
    fb[win, 2] = 74 + 54 * sky_g[win]

    hill = win & ((((X - 0.725) / 0.17) ** 2 + ((Y - 0.52) / 0.13) ** 2) <= 1.0)
    fb[hill] = [205, 220, 245]
    # Outside pine silhouettes
    p1 = win & (Y >= 0.29) & (Y <= 0.45) & (np.abs(X - 0.76) <= (Y - 0.29) * 0.28)
    p2 = win & (Y >= 0.33) & (Y <= 0.46) & (np.abs(X - 0.65) <= (Y - 0.33) * 0.22)
    fb[p1 | p2] = [32, 62, 92]

    # Falling snow
    global snow_x, snow_y
    snow_y += snow_spd * dt
    snow_x += np.sin(t * 2.0 + snow_y * 12.0) * 0.02 * dt
    reset = snow_y >= 0.495
    if np.any(reset):
        snow_y[reset] = 0.145
        snow_x[reset] = rng.uniform(0.605, 0.845, size=int(np.sum(reset)))
    sx_i = np.clip((snow_x * (W - 1)).astype(int), 0, W - 1)
    sy_i = np.clip((snow_y * (H - 1)).astype(int), 0, H - 1)
    fb[sy_i, sx_i] = [248, 252, 255]

    # Window frame & mullions
    frame = (
        ((X >= 0.59) & (X <= 0.86) & ((np.abs(Y - 0.14) < 0.012) | (np.abs(Y - 0.50) < 0.012)))
        | ((Y >= 0.14) & (Y <= 0.50) & ((np.abs(X - 0.595) < 0.008) | (np.abs(X - 0.855) < 0.008)))
        | (win & ((np.abs(X - 0.725) < 0.006) | (np.abs(Y - 0.32) < 0.010)))
    )
    fb[frame] = [235, 226, 212]

    # Pleated Red Curtains
    curt = ((X >= 0.55) & (X < 0.595) | (X > 0.855) & (X <= 0.90)) & (Y >= 0.13) & (Y <= 0.54)
    pleat = 0.78 + 0.22 * np.sin(X * 260.0)
    fb[curt, 0] = 215 * pleat[curt]
    fb[curt, 1] = 36 * pleat[curt]
    fb[curt, 2] = 36 * pleat[curt]

    # --- 2. Flickering Fireplace & Rising Embers ---
    fb[(X >= 0.10) & (X <= 0.25) & (Y >= 0.63) & (Y <= 0.66)] = [72, 34, 18]
    fx_mask = (X >= 0.10) & (X <= 0.25) & (Y >= 0.46) & (Y <= 0.64)
    wave = 0.032 * np.sin(t * 9.0 + X * 55.0) + 0.022 * np.sin(t * 14.0 - X * 85.0)
    arch = 0.085 * np.sin(np.clip((X - 0.10) / 0.15, 0.0, 1.0) * math.pi)
    flame_top = 0.64 - np.maximum(0.03, 0.045 + arch + wave)
    in_flame = fx_mask & (Y >= flame_top)
    ratio = np.clip((0.64 - Y) / np.maximum(0.01, 0.64 - flame_top), 0.0, 1.0)
    fb[in_flame & (ratio < 0.32)] = [255, 250, 175]
    fb[in_flame & (ratio >= 0.32) & (ratio < 0.68)] = [255, 165, 28]
    fb[in_flame & (ratio >= 0.68)] = [235, 68, 16]

    # Rising embers
    global ember_x, ember_y
    ember_y -= ember_spd * dt
    ember_x += np.sin(t * 6.0 + ember_y * 25.0) * 0.015 * dt
    er = ember_y < 0.46
    if np.any(er):
        ember_y[er] = 0.62
        ember_x[er] = rng.uniform(0.11, 0.24, size=int(np.sum(er)))
    ex_i = np.clip((ember_x * (W - 1)).astype(int), 0, W - 1)
    ey_i = np.clip((ember_y * (H - 1)).astype(int), 0, H - 1)
    fb[ey_i, ex_i] = [255, 225, 100]

    # Warm flickering firelight spill
    glow_str = 0.30 + 0.09 * math.sin(t * 10.5)
    fb += (FIRE_GLOW * glow_str)[:, :, None] * np.array([255.0, 128.0, 32.0])

    # --- 3. Glowing Tree Star & Twinkling Bulbs ---
    star_p = 0.76 + 0.24 * math.sin(t * 4.2)
    fb += (STAR_GLOW * (0.58 * star_p))[:, :, None] * np.array([255.0, 230.0, 110.0])
    fb[int(0.14 * (H - 1)), int(0.48 * (W - 1))] = [255, 255, 195]

    b_lv = levels(t)
    for (by, bx, col), lv in zip(bulbs, b_lv):
        iy = min(H - 2, max(1, int(by * (H - 1))))
        ix = min(W - 2, max(1, int(bx * (W - 1))))
        fb[iy, ix] = col * (0.45 + 0.90 * lv)
        if lv > 0.68:
            halo = col * (0.30 * lv)
            fb[iy - 1, ix] += halo
            fb[iy + 1, ix] += halo
            fb[iy, ix - 1] += halo
            fb[iy, ix + 1] += halo

    # --- 4. Rising Mug Steam ---
    sy = int((0.62 - ((t * 0.08) % 0.08)) * (H - 1))
    sx = int((0.854 + 0.008 * math.sin(t * 4.0)) * (W - 1))
    fb[sy, sx] = fb[sy, sx] * 0.3 + np.array([240, 240, 250]) * 0.7

    # --- 5. Sleeping Tabby Cat on Rug (Breathing) ---
    breathe = 0.007 * math.sin(t * 2.2)
    cy = 0.835 - breathe
    ry = 0.056 + breathe * 0.5
    cat_body = (((X - 0.295) / 0.088) ** 2 + ((Y - cy) / ry) ** 2) <= 1.0
    stripes = (((X * 70).astype(int) + (Y * 20).astype(int)) % 4) == 0
    fb[cat_body] = [175, 166, 154]
    fb[cat_body & stripes] = [95, 86, 78]

    cat_head = (((X - 0.205) / 0.036) ** 2 + ((Y - 0.845) / 0.044) ** 2) <= 1.0
    fb[cat_head] = [184, 174, 162]
    # Ears, closed eyes & tail
    fb[(Y >= 0.785) & (Y <= 0.805) & (((X >= 0.18) & (X <= 0.195)) | ((X >= 0.215) & (X <= 0.23)))] = [148, 138, 128]
    fb[(np.abs(Y - 0.845) < 0.01) & (((X >= 0.185) & (X <= 0.198)) | ((X >= 0.208) & (X <= 0.221)))] = [42, 36, 32]
    fb[(X >= 0.37) & (X <= 0.42) & (np.abs(Y - 0.87) < 0.012)] = [142, 132, 122]

    return np.clip(fb, 0, 255).astype(np.uint8)


def frame_to_ansi(fb, progress):
    """Renders prominent ● dots with a soft tinted background glow per dot."""
    reveal_x = progress * 1.12
    edge = reveal_x - (X + BUILD_JITTER)
    visible = edge >= 0.0
    sparkle = visible & (edge < 0.025)

    out = fb.astype(np.float32)
    if np.any(sparkle):
        flash = ((0.025 - edge[sparkle]) / 0.025) * 0.92
        out[sparkle, 0] += (255.0 - out[sparkle, 0]) * flash
        out[sparkle, 1] += (245.0 - out[sparkle, 1]) * flash
        out[sparkle, 2] += (205.0 - out[sparkle, 2]) * flash

    fg = np.clip(out, 0, 255).astype(np.uint8)
    # Soft 35% tinted background behind each dot eliminates harsh black gaps
    bg = np.clip(out * 0.35, 0, 255).astype(np.uint8)

    lines = []
    for y in range(H):
        row_fg = fg[y]
        row_bg = bg[y]
        row_vis = visible[y]
        chars = []
        for x in range(W):
            if not row_vis[x]:
                chars.append("\033[0m ")
            else:
                fr, fg_c, fb_c = row_fg[x]
                br, bg_c, bb_c = row_bg[x]
                chars.append(f"\033[38;2;{fr};{fg_c};{fb_c};48;2;{br};{bg_c};{bb_c}m●")
        chars.append("\033[0m")
        lines.append("".join(chars))

    pct = min(100, int(progress * 100))
    status = f"BUILDING ({pct}%)..." if pct < 100 else f"RUNNING · {W}x{H} ({W*H:,} dots)"
    lines.append(
        f"\033[0m\033[38;2;150;150;160m christmas_room.py  \033[38;2;90;235;135m● {status:<28}"
        f"\033[38;2;150;150;160m  (Ctrl+C to exit)\033[0m"
    )
    return "\033[H" + "\n".join(lines)


def main():
    sys.stdout.write("\033[2J\033[?25l")
    sys.stdout.flush()

    t = 0.0
    prev = time.perf_counter()
    try:
        while True:
            now = time.perf_counter()
            dt = min(now - prev, 0.1)
            prev = now
            t += dt

            progress = min(1.0, t / BUILD_DURATION)
            fb = render_frame(t, dt)
            sys.stdout.write(frame_to_ansi(fb, progress))
            sys.stdout.flush()

            sleep_time = (1.0 / FPS) - (time.perf_counter() - now)
            if sleep_time > 0:
                time.sleep(sleep_time)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\033[0m\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
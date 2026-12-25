import io
import gzip
import json
import math
import os
import subprocess
import tempfile
import shutil
from collections import Counter
from PIL import Image, ImageFilter

try:
    import cairosvg
except Exception:
    cairosvg = None

try:
    import imageio.v3 as iio
except Exception:
    iio = None

try:
    from effects import build_keyframes
except Exception:
    def build_keyframes(effect_id, total_frames=120):
        return (
            [{"t": 0, "s": [256.0, 256.0]}],
            [{"t": 0, "s": [100.0, 100.0]}],
            [{"t": 0, "s": [0.0]}],
            [{"t": 0, "s": [100.0]}],
        )


def rasterize_svg_if_needed(raw_bytes: bytes) -> bytes:
    if not raw_bytes:
        return raw_bytes
    head = raw_bytes[:512].lstrip().lower()
    if b"<svg" in head or head.startswith(b"<?xml"):
        if cairosvg is not None:
            return cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
    return raw_bytes


def _decode_video_with_ffmpeg(raw_bytes: bytes):
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        try:
            import imageio_ffmpeg
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_bin = None

    if not ffmpeg_bin:
        return [], 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "input_vid")
        out_pattern = os.path.join(tmpdir, "frame_%04d.png")
        with open(in_path, "wb") as f:
            f.write(raw_bytes)

        cmds = [
            [ffmpeg_bin, "-y", "-vcodec", "libvpx-vp9", "-i", in_path, "-vsync", "0", out_pattern],
            [ffmpeg_bin, "-y", "-vcodec", "libvpx", "-i", in_path, "-vsync", "0", out_pattern],
            [ffmpeg_bin, "-y", "-i", in_path, "-vsync", "0", out_pattern],
        ]
        for cmd in cmds:
            for old in os.listdir(tmpdir):
                if old.startswith("frame_"):
                    os.remove(os.path.join(tmpdir, old))
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            files = sorted(f for f in os.listdir(tmpdir) if f.startswith("frame_") and f.endswith(".png"))
            if files:
                frames = []
                for fn in files[:90]:
                    im = Image.open(os.path.join(tmpdir, fn)).convert("RGBA")
                    frames.append(im)
                fps = 30.0
                err_txt = res.stderr.decode("utf-8", errors="ignore")
                for token in err_txt.split():
                    if token.endswith("fps,") or token == "fps":
                        pass
                import re
                m = re.search(r"(\d+(?:\.\d+)?)\s*fps", err_txt)
                if m:
                    try:
                        val = float(m.group(1))
                        if 5.0 <= val <= 120.0:
                            fps = val
                    except Exception:
                        pass
                dur_sec = max(0.5, min(6.0, len(frames) / fps))
                return frames, dur_sec
    return [], 0.0


def extract_animation_frames(raw_bytes: bytes, is_video: bool = False):
    if is_video:
        frames, dur_sec = _decode_video_with_ffmpeg(raw_bytes)
        if frames:
            return frames, dur_sec
        if iio is not None:
            try:
                arrs = iio.imread(raw_bytes, plugin="FFMPEG")
                frames = [Image.fromarray(a).convert("RGBA") for a in arrs[:90]]
                if frames:
                    return frames, max(0.5, min(6.0, len(frames) / 30.0))
            except Exception:
                pass
        raise RuntimeError("Не удалось декодировать видеостикер через FFmpeg")

    im = Image.open(io.BytesIO(raw_bytes))
    frames = []
    total_ms = 0
    idx = 0
    try:
        while idx < 120:
            im.seek(idx)
            dur = im.info.get("duration", 40)
            if not isinstance(dur, (int, float)) or dur <= 0:
                dur = 40
            total_ms += dur
            frames.append(im.convert("RGBA").copy())
            idx += 1
    except EOFError:
        pass

    if not frames:
        frames = [im.convert("RGBA")]
        total_ms = 2000

    dur_sec = max(0.4, min(6.0, total_ms / 1000.0))
    return frames, dur_sec


def _remove_solid_bg_floodfill(im: Image.Image) -> Image.Image:
    im = im.convert("RGBA")
    w, h = im.size
    px = im.load()

    transparent = 0
    total = w * h
    for y in range(h):
        for x in range(w):
            if px[x, y][3] < 200:
                transparent += 1
    if transparent > total * 0.04:
        return im

    corners = [px[0, 0][:3], px[w - 1, 0][:3], px[0, h - 1][:3], px[w - 1, h - 1][:3]]
    bg = Counter(corners).most_common(1)[0][0]
    match_corners = sum(
        1 for c in corners if abs(c[0] - bg[0]) + abs(c[1] - bg[1]) + abs(c[2] - bg[2]) <= 36
    )
    if match_corners < 3:
        return im

    visited = bytearray(w * h)
    stack = []
    for x in range(w):
        stack.append((x, 0))
        stack.append((x, h - 1))
    for y in range(h):
        stack.append((0, y))
        stack.append((w - 1, y))

    while stack:
        cx, cy = stack.pop()
        pos = cy * w + cx
        if visited[pos]:
            continue
        visited[pos] = 1
        r, g, b, a = px[cx, cy]
        if abs(r - bg[0]) + abs(g - bg[1]) + abs(b - bg[2]) <= 42:
            px[cx, cy] = (r, g, b, 0)
            if cx > 0:
                stack.append((cx - 1, cy))
            if cx + 1 < w:
                stack.append((cx + 1, cy))
            if cy > 0:
                stack.append((cx, cy - 1))
            if cy + 1 < h:
                stack.append((cx, cy + 1))

    return im


def _bleed_rgb_into_transparent(im: Image.Image, passes: int = 3) -> Image.Image:
    im = im.convert("RGBA")
    w, h = im.size
    px = im.load()
    cur = [[px[x, y] for x in range(w)] for y in range(h)]

    for _ in range(passes):
        nxt = [row[:] for row in cur]
        changed = False
        for y in range(h):
            for x in range(w):
                r, g, b, a = cur[y][x]
                if a >= 180:
                    continue
                sr = sg = sb = cnt = 0
                for dy in (-1, 0, 1):
                    ny = y + dy
                    if ny < 0 or ny >= h:
                        continue
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx = x + dx
                        if nx < 0 or nx >= w:
                            continue
                        nr, ng, nb, na = cur[ny][nx]
                        if na >= 180:
                            sr += nr
                            sg += ng
                            sb += nb
                            cnt += 1
                if cnt > 0:
                    nxt[y][x] = (sr // cnt, sg // cnt, sb // cnt, a)
                    changed = True
        cur = nxt
        if not changed:
            break

    out = Image.new("RGBA", (w, h))
    opx = out.load()
    for y in range(h):
        for x in range(w):
            opx[x, y] = cur[y][x]
    return out


def _get_union_bbox(frames):
    min_x, min_y = 10**9, 10**9
    max_x, max_y = -1, -1
    for im in frames:
        alpha = im.split()[3]
        box = alpha.point(lambda a: 255 if a >= 140 else 0).getbbox()
        if box:
            min_x = min(min_x, box[0])
            min_y = min(min_y, box[1])
            max_x = max(max_x, box[2])
            max_y = max(max_y, box[3])
    if max_x <= min_x or max_y <= min_y:
        w, h = frames[0].size
        return (0, 0, w, h)
    return (min_x, min_y, max_x, max_y)


def _rgb_dist_sq(c1, c2):
    dr = c1[0] - c2[0]
    dg = c1[1] - c2[1]
    db = c1[2] - c2[2]
    return dr * dr + dg * dg + db * db


def _color_sat(c):
    mx = max(c)
    mn = min(c)
    if mx == 0:
        return 0.0
    return (mx - mn) / float(mx)


def _color_lum(c):
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def _extract_palette(sampled_frames, max_colors: int = 9):
    samples = []
    for im in sampled_frames:
        small = im.resize((96, 96), Image.Resampling.BILINEAR)
        px = small.load()
        for y in range(96):
            for x in range(96):
                r, g, b, a = px[x, y]
                if a >= 195:
                    samples.append((r, g, b))

    if not samples:
        return [(40, 40, 40), (255, 255, 255)]

    side = int(math.ceil(math.sqrt(len(samples))))
    sheet = Image.new("RGB", (side, side), samples[0])
    spx = sheet.load()
    for i, col in enumerate(samples):
        spx[i % side, i // side] = col

    q = sheet.quantize(colors=40, method=Image.Quantize.MEDIANCUT)
    raw_pal = q.getpalette() or []
    counts = Counter(q.getdata())

    clusters = []
    for idx, cnt in counts.most_common():
        if idx * 3 + 2 < len(raw_pal):
            rgb = (raw_pal[idx * 3], raw_pal[idx * 3 + 1], raw_pal[idx * 3 + 2])
            if _color_lum(rgb) >= 230 and _color_sat(rgb) <= 0.16:
                rgb = (255, 255, 255)
            elif _color_lum(rgb) <= 68 and _color_sat(rgb) <= 0.35:
                rgb = (38, 38, 42)
            clusters.append([rgb, cnt])

    merged = []
    for rgb, cnt in clusters:
        placed = False
        for m in merged:
            if _rgb_dist_sq(rgb, m[0]) <= 520:
                if cnt > m[1]:
                    m[0] = rgb
                m[1] += cnt
                placed = True
                break
        if not placed:
            merged.append([rgb, cnt])

    has_white = any(_color_lum(m[0]) >= 230 and _color_sat(m[0]) <= 0.16 for m in merged)
    has_dark = any(_color_lum(m[0]) <= 85 for m in merged)

    scored = []
    for rgb, cnt in merged:
        lum = _color_lum(rgb)
        sat = _color_sat(rgb)
        score = float(cnt)
        if sat >= 0.38:
            score *= 2.6
        if lum >= 230 and sat <= 0.16:
            score *= 2.4
        if lum <= 85:
            score *= 2.5
        scored.append((score, rgb))

    scored.sort(key=lambda x: x[0], reverse=True)
    palette = []
    for _, rgb in scored:
        if all(_rgb_dist_sq(rgb, p) >= 420 for p in palette):
            palette.append(rgb)
        if len(palette) >= max_colors:
            break

    if has_white and not any(_color_lum(p) >= 230 and _color_sat(p) <= 0.16 for p in palette):
        if len(palette) >= max_colors:
            palette[-1] = (255, 255, 255)
        else:
            palette.append((255, 255, 255))

    if has_dark and not any(_color_lum(p) <= 85 for p in palette):
        if len(palette) >= max_colors:
            palette[-1] = (38, 38, 42)
        else:
            palette.append((38, 38, 42))

    return palette if palette else [(38, 38, 42), (255, 255, 255)]


def _build_quantized_grid(im: Image.Image, bbox, grid_size: int, palette, rgb_cache: dict):
    cropped = im.crop(bbox)
    cw, ch = cropped.size
    scale = grid_size / float(max(cw, ch))
    gw = max(16, int(round(cw * scale)))
    gh = max(16, int(round(ch * scale)))

    bled = _bleed_rgb_into_transparent(cropped, passes=2)
    rgb_img = bled.convert("RGB").resize((gw, gh), Image.Resampling.BILINEAR)
    alpha_img = cropped.split()[3].resize((gw, gh), Image.Resampling.BILINEAR)

    rpx = rgb_img.load()
    apx = alpha_img.load()

    grid = [[-1] * gw for _ in range(gh)]
    for y in range(gh):
        for x in range(gw):
            if apx[x, y] < 145:
                continue
            col = rpx[x, y]
            qcol = (col[0] >> 2, col[1] >> 2, col[2] >> 2)
            idx = rgb_cache.get(qcol)
            if idx is None:
                best_i = 0
                best_d = 10**12
                for pi, pcol in enumerate(palette):
                    d = _rgb_dist_sq(col, pcol)
                    if d < best_d:
                        best_d = d
                        best_i = pi
                rgb_cache[qcol] = best_i
                idx = best_i
            grid[y][x] = idx

    # Majority cleanup to eliminate speckles on white and cheeks
    for _ in range(2):
        nxt = [row[:] for row in grid]
        for y in range(1, gh - 1):
            for x in range(1, gw - 1):
                cur = grid[y][x]
                if cur == -1:
                    continue
                neigh = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        v = grid[y + dy][x + dx]
                        if v != -1:
                            neigh.append(v)
                if len(neigh) >= 5:
                    same = sum(1 for v in neigh if v == cur)
                    if same <= 1:
                        top_v, top_c = Counter(neigh).most_common(1)[0]
                        if top_c >= 4:
                            nxt[y][x] = top_v
        grid = nxt

    return grid, gw, gh


def _trace_mask_loops(mask, gw: int, gh: int, min_area: float = 1.6):
    edges = {}
    for y in range(gh):
        row = mask[y]
        for x in range(gw):
            if not row[x]:
                continue
            if y == 0 or not mask[y - 1][x]:
                edges.setdefault((x, y), []).append((x + 1, y))
            if x + 1 == gw or not mask[y][x + 1]:
                edges.setdefault((x + 1, y), []).append((x + 1, y + 1))
            if y + 1 == gh or not mask[y + 1][x]:
                edges.setdefault((x + 1, y + 1), []).append((x, y + 1))
            if x == 0 or not mask[y][x - 1]:
                edges.setdefault((x, y + 1), []).append((x, y))

    loops = []
    while edges:
        start = next(iter(edges))
        cur = start
        prev_dir = None
        poly = []
        guard = 0
        while guard < 10000:
            guard += 1
            poly.append(cur)
            nxts = edges.get(cur)
            if not nxts:
                break
            if len(nxts) == 1:
                nxt = nxts.pop()
                del edges[cur]
            else:
                chosen_idx = 0
                if prev_dir is not None:
                    best_turn = -999
                    for i, cand in enumerate(nxts):
                        dx = cand[0] - cur[0]
                        dy = cand[1] - cur[1]
                        cross = prev_dir[0] * dy - prev_dir[1] * dx
                        if cross > best_turn:
                            best_turn = cross
                            chosen_idx = i
                nxt = nxts.pop(chosen_idx)
                if not nxts:
                    del edges[cur]
            prev_dir = (nxt[0] - cur[0], nxt[1] - cur[1])
            cur = nxt
            if cur == start:
                break

        if len(poly) < 3:
            continue

        # Remove collinear grid vertices
        simp = []
        n = len(poly)
        for i in range(n):
            p0 = poly[(i - 1) % n]
            p1 = poly[i]
            p2 = poly[(i + 1) % n]
            if (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]) != 0:
                simp.append((float(p1[0]), float(p1[1])))

        if len(simp) < 3:
            continue

        area2 = 0.0
        m = len(simp)
        for i in range(m):
            x1, y1 = simp[i]
            x2, y2 = simp[(i + 1) % m]
            area2 += x1 * y2 - x2 * y1
        area = abs(area2) * 0.5
        if area < min_area:
            continue

        loops.append((simp, area))

    return loops


def _smooth_chaikin_with_corners(pts, passes: int = 2):
    cur = pts[:]
    for _ in range(passes):
        n = len(cur)
        if n < 4:
            break
        nxt = []
        for i in range(n):
            p_prev = cur[(i - 1) % n]
            p = cur[i]
            p_next = cur[(i + 1) % n]

            v1x, v1y = p_prev[0] - p[0], p_prev[1] - p[1]
            v2x, v2y = p_next[0] - p[0], p_next[1] - p[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)

            is_sharp = False
            if l1 > 0.001 and l2 > 0.001:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                # Preserve real sharp corners & V-notches (< ~110 deg), but smooth 90-deg grid stairs
                if cos_a < -0.36 and (l1 > 1.35 or l2 > 1.35):
                    is_sharp = True

            if is_sharp:
                nxt.append(p)
            else:
                q1 = (0.75 * p[0] + 0.25 * p_next[0], 0.75 * p[1] + 0.25 * p_next[1])
                q2 = (0.25 * p[0] + 0.75 * p_next[0], 0.25 * p[1] + 0.75 * p_next[1])
                nxt.append(q1)
                nxt.append(q2)
        cur = nxt
    return cur


def _rdp_closed(pts, eps: float):
    n = len(pts)
    if n <= 4:
        return pts

    def _perp_dist(p, a, b):
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        if dx == 0.0 and dy == 0.0:
            return math.hypot(p[0] - a[0], p[1] - a[1])
        t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)
        t = max(0.0, min(1.0, t))
        return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))

    def _rdp(arr):
        if len(arr) <= 2:
            return arr
        max_d = -1.0
        idx = 0
        for i in range(1, len(arr) - 1):
            d = _perp_dist(arr[i], arr[0], arr[-1])
            if d > max_d:
                max_d = d
                idx = i
        if max_d > eps:
            left = _rdp(arr[: idx + 1])
            right = _rdp(arr[idx:])
            return left[:-1] + right
        return [arr[0], arr[-1]]

    half = n // 2
    part1 = _rdp(pts[: half + 1])
    part2 = _rdp(pts[half:] + [pts[0]])
    res = part1[:-1] + part2[:-1]
    return res if len(res) >= 3 else pts[:3]


def _fit_ellipse_if_round(pts, area: float, scale: float, off_x: float, off_y: float):
    n = len(pts)
    if n < 5:
        return None
    perim = 0.0
    xs = []
    ys = []
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        perim += math.hypot(x2 - x1, y2 - y1)
        xs.append(x1)
        ys.append(y1)
    if perim <= 0.1 or perim > 38.0:
        return None
    circularity = (4.0 * math.pi * area) / (perim * perim)
    if circularity < 0.72:
        return None

    cx = (min(xs) + max(xs)) * 0.5 * scale + off_x
    cy = (min(ys) + max(ys)) * 0.5 * scale + off_y
    rx = (max(xs) - min(xs)) * 0.5 * scale
    ry = (max(ys) - min(ys)) * 0.5 * scale
    if rx < 1.2 or ry < 1.2:
        return None

    k = 0.55228475
    kx = round(rx * k, 1)
    ky = round(ry * k, 1)
    v = [
        [round(cx, 1), round(cy - ry, 1)],
        [round(cx + rx, 1), round(cy, 1)],
        [round(cx, 1), round(cy + ry, 1)],
        [round(cx - rx, 1), round(cy, 1)],
    ]
    in_t = [[-kx, 0.0], [0.0, -ky], [kx, 0.0], [0.0, ky]]
    out_t = [[kx, 0.0], [0.0, ky], [-kx, 0.0], [0.0, -ky]]
    return {"c": True, "v": v, "i": in_t, "o": out_t}


def _loop_to_lottie_path(pts, area: float, scale: float, off_x: float, off_y: float, eps: float):
    ell = _fit_ellipse_if_round(pts, area, scale, off_x, off_y)
    if ell is not None:
        return ell

    sm = _smooth_chaikin_with_corners(pts, passes=2)
    simp = _rdp_closed(sm, eps=eps)
    n = len(simp)
    if n < 3:
        return None

    scaled = [(round(p[0] * scale + off_x, 1), round(p[1] * scale + off_y, 1)) for p in simp]
    v = []
    in_t = []
    out_t = []

    for i in range(n):
        p_prev = scaled[(i - 1) % n]
        p = scaled[i]
        p_next = scaled[(i + 1) % n]
        v.append([p[0], p[1]])

        v1x, v1y = p_prev[0] - p[0], p_prev[1] - p[1]
        v2x, v2y = p_next[0] - p[0], p_next[1] - p[1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)

        if l1 < 0.5 or l2 < 0.5:
            in_t.append([0.0, 0.0])
            out_t.append([0.0, 0.0])
            continue

        cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
        if cos_a > -0.25:
            in_t.append([0.0, 0.0])
            out_t.append([0.0, 0.0])
            continue

        tx = p_next[0] - p_prev[0]
        ty = p_next[1] - p_prev[1]
        tl = math.hypot(tx, ty)
        if tl < 0.5:
            in_t.append([0.0, 0.0])
            out_t.append([0.0, 0.0])
            continue

        ux, uy = tx / tl, ty / tl
        d_in = min(l1 * 0.30, tl * 0.18)
        d_out = min(l2 * 0.30, tl * 0.18)
        in_t.append([round(-ux * d_in, 1), round(-uy * d_in, 1)])
        out_t.append([round(ux * d_out, 1), round(uy * d_out, 1)])

    return {"c": True, "v": v, "i": in_t, "o": out_t}


def _dilate_mask(mask, allowed, gw: int, gh: int):
    out = [row[:] for row in mask]
    for y in range(gh):
        for x in range(gw):
            if not mask[y][x]:
                continue
            if x > 0 and allowed[y][x - 1]:
                out[y][x - 1] = 1
            if x + 1 < gw and allowed[y][x + 1]:
                out[y][x + 1] = 1
            if y > 0 and allowed[y - 1][x]:
                out[y - 1][x] = 1
            if y + 1 < gh and allowed[y + 1][x]:
                out[y + 1][x] = 1
    return out


def _vectorize_frame_layers(im: Image.Image, bbox, grid_size: int, palette, rgb_cache: dict, eps: float):
    grid, gw, gh = _build_quantized_grid(im, bbox, grid_size, palette, rgb_cache)

    bx0, by0, bx1, by1 = bbox
    bw = max(1, bx1 - bx0)
    bh = max(1, by1 - by0)
    fit_scale = 468.0 / float(max(bw, bh))
    target_w = bw * fit_scale
    target_h = bh * fit_scale
    off_x = (512.0 - target_w) * 0.5
    off_y = (512.0 - target_h) * 0.5
    grid_to_512 = target_w / float(gw)

    fg_mask = [[1 if grid[y][x] != -1 else 0 for x in range(gw)] for y in range(gh)]
    dark_indices = {i for i, c in enumerate(palette) if _color_lum(c) <= 95}
    non_dark_mask = [
        [1 if (grid[y][x] != -1 and grid[y][x] not in dark_indices) else 0 for x in range(gw)]
        for y in range(gh)
    ]

    # Collect color stats to order layers from large fills (bottom) to small details (top)
    color_areas = Counter()
    for y in range(gh):
        for x in range(gw):
            v = grid[y][x]
            if v != -1:
                color_areas[v] += 1

    # NOTE: In Lottie, layer index 0 is drawn ON TOP, and the LAST layer in "layers" is drawn AT THE BOTTOM.
    bottom_layers = []
    mid_layers = []
    top_layers = []

    # 1. Bottom silhouette outline base (ONLY if sticker has dark outline pixels)
    if dark_indices:
        dark_px_total = sum(color_areas[i] for i in dark_indices)
        if dark_px_total >= 12:
            darkest_idx = min(dark_indices, key=lambda i: _color_lum(palette[i]))
            dc = palette[darkest_idx]
            fg_loops = _trace_mask_loops(fg_mask, gw, gh, min_area=3.0)
            fg_paths = []
            for pts, area in fg_loops:
                lp = _loop_to_lottie_path(pts, area, grid_to_512, off_x, off_y, eps=eps)
                if lp:
                    fg_paths.append(lp)
            if fg_paths:
                bottom_layers.append((dc, fg_paths))

    # 2. Color layers ordered by area descending -> placed in mid_layers so larger fills sit below smaller accents
    ordered_colors = [c_idx for c_idx, _ in color_areas.most_common()]
    for c_idx in ordered_colors:
        col = palette[c_idx]
        is_dark = c_idx in dark_indices
        mask = [[1 if grid[y][x] == c_idx else 0 for x in range(gw)] for y in range(gh)]

        if not is_dark and color_areas[c_idx] >= 40:
            mask = _dilate_mask(mask, non_dark_mask, gw, gh)

        loops = _trace_mask_loops(mask, gw, gh, min_area=1.5 if is_dark else 1.8)
        paths = []
        for pts, area in loops:
            lp = _loop_to_lottie_path(pts, area, grid_to_512, off_x, off_y, eps=eps)
            if lp:
                paths.append(lp)
        if not paths:
            continue

        if is_dark:
            top_layers.append((col, paths))
        else:
            mid_layers.append((col, paths))

    # Reverse mid_layers so smaller accents (cheeks, tongue, highlights) come BEFORE large body fill (drawn ON TOP)
    mid_layers.reverse()
    return top_layers + mid_layers + bottom_layers


def _make_shape_layer(idx: int, name: str, rgb, paths, ip: int, op: int, total_frames: int):
    r, g, b = round(rgb[0] / 255.0, 4), round(rgb[1] / 255.0, 4), round(rgb[2] / 255.0, 4)
    it = []
    for p in paths:
        it.append({"ty": "sh", "d": 1, "ks": {"a": 0, "k": p}})
    it.append({
        "ty": "fl",
        "c": {"a": 0, "k": [r, g, b, 1]},
        "o": {"a": 0, "k": 100},
        "r": 1,
        "bm": 0,
    })
    it.append({
        "ty": "tr",
        "p": {"a": 0, "k": [0, 0]},
        "a": {"a": 0, "k": [0, 0]},
        "s": {"a": 0, "k": [100, 100]},
        "r": {"a": 0, "k": 0},
        "o": {"a": 0, "k": 100},
    })
    return {
        "ddd": 0,
        "ind": idx,
        "ty": 4,
        "nm": name,
        "sr": 1,
        "ks": {
            "o": {"a": 0, "k": 100},
            "r": {"a": 0, "k": 0},
            "p": {"a": 0, "k": [0, 0, 0]},
            "a": {"a": 0, "k": [0, 0, 0]},
            "s": {"a": 0, "k": [100, 100, 100]},
        },
        "ao": 0,
        "shapes": [{"ty": "gr", "it": it, "nm": "g"}],
        "ip": ip,
        "op": op,
        "st": 0,
        "bm": 0,
    }


def _pack_tgs(lottie_dict: dict) -> bytes:
    raw = json.dumps(lottie_dict, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return gzip.compress(raw, compresslevel=9)


def _apply_effect_layer_wrapper(inner_layers: list, effect_id: str, total_frames: int) -> list:
    if not effect_id or effect_id in ("none", "orig"):
        return inner_layers

    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames=total_frames)
    ctrl_ind = len(inner_layers) + 10
    ctrl_layer = {
        "ddd": 0,
        "ind": ctrl_ind,
        "ty": 3,
        "nm": "ctrl",
        "sr": 1,
        "ks": {
            "o": {"a": 1, "k": op_kf} if len(op_kf) > 1 else {"a": 0, "k": op_kf[0]["s"][0]},
            "r": {"a": 1, "k": rot_kf} if len(rot_kf) > 1 else {"a": 0, "k": rot_kf[0]["s"][0]},
            "p": {"a": 1, "k": pos_kf} if len(pos_kf) > 1 else {"a": 0, "k": pos_kf[0]["s"]},
            "a": {"a": 0, "k": [256, 256, 0]},
            "s": {"a": 1, "k": scale_kf} if len(scale_kf) > 1 else {"a": 0, "k": scale_kf[0]["s"]},
        },
        "ao": 0,
        "ip": 0,
        "op": total_frames,
        "st": 0,
        "bm": 0,
    }
    for lyr in inner_layers:
        lyr["parent"] = ctrl_ind
    return inner_layers + [ctrl_layer]


def wrap_lottie_with_effect(lottie_data, effect_id: str = "none"):
    if isinstance(lottie_data, (bytes, bytearray)):
        raw = bytes(lottie_data)
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        doc = json.loads(raw.decode("utf-8"))
    elif isinstance(lottie_data, dict):
        doc = json.loads(json.dumps(lottie_data))
    else:
        raise ValueError("Unsupported Lottie input type")

    doc["tgs"] = 1
    doc["w"] = 512
    doc["h"] = 512
    doc["fr"] = 60

    op = int(doc.get("op", 120))
    if op <= 0:
        op = 120
        doc["op"] = op
    doc["ip"] = 0

    layers = doc.get("layers", [])
    if effect_id and effect_id not in ("none", "orig") and layers:
        max_ind = max((int(l.get("ind", i + 1)) for i, l in enumerate(layers)), default=1)
        ctrl_ind = max_ind + 5
        pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames=op)
        ctrl_layer = {
            "ddd": 0,
            "ind": ctrl_ind,
            "ty": 3,
            "nm": "fx_ctrl",
            "sr": 1,
            "ks": {
                "o": {"a": 1, "k": op_kf} if len(op_kf) > 1 else {"a": 0, "k": op_kf[0]["s"][0]},
                "r": {"a": 1, "k": rot_kf} if len(rot_kf) > 1 else {"a": 0, "k": rot_kf[0]["s"][0]},
                "p": {"a": 1, "k": pos_kf} if len(pos_kf) > 1 else {"a": 0, "k": pos_kf[0]["s"]},
                "a": {"a": 0, "k": [256, 256, 0]},
                "s": {"a": 1, "k": scale_kf} if len(scale_kf) > 1 else {"a": 0, "k": scale_kf[0]["s"]},
            },
            "ao": 0,
            "ip": 0,
            "op": op,
            "st": 0,
            "bm": 0,
        }
        for lyr in layers:
            if "parent" not in lyr:
                lyr["parent"] = ctrl_ind
        layers.append(ctrl_layer)
        doc["layers"] = layers

    return _pack_tgs(doc)


def build_static_image_tgs(im: Image.Image, effect_id: str = "none"):
    clean = _remove_solid_bg_floodfill(im)
    bbox = _get_union_bbox([clean])
    total_frames = 120

    presets = [
        (170, 10, 0.55),
        (140, 9, 0.75),
        (110, 8, 0.95),
        (86, 7, 1.15),
    ]

    best_bytes = None
    for grid_sz, max_c, eps in presets:
        palette = _extract_palette([clean], max_colors=max_c)
        rgb_cache = {}
        layer_specs = _vectorize_frame_layers(clean, bbox, grid_sz, palette, rgb_cache, eps=eps)
        layers = []
        for idx, (col, paths) in enumerate(layer_specs, start=1):
            layers.append(_make_shape_layer(idx, f"l_{idx}", col, paths, 0, total_frames, total_frames))
        layers = _apply_effect_layer_wrapper(layers, effect_id, total_frames)
        doc = {
            "tgs": 1,
            "v": "5.5.2",
            "fr": 60,
            "ip": 0,
            "op": total_frames,
            "w": 512,
            "h": 512,
            "nm": "sticker",
            "ddd": 0,
            "assets": [],
            "layers": layers,
        }
        tgs = _pack_tgs(doc)
        best_bytes = tgs
        if len(tgs) <= 62500:
            return tgs, {"size_kb": round(len(tgs) / 1024.0, 1), "frames": 1}

    return best_bytes, {"size_kb": round(len(best_bytes) / 1024.0, 1), "frames": 1}


def build_animated_gif_tgs(frames, total_dur_sec: float = 2.0, effect_id: str = "orig"):
    cleaned = [_remove_solid_bg_floodfill(f) for f in frames]
    bbox = _get_union_bbox(cleaned)
    total_frames = max(30, min(180, int(round(total_dur_sec * 60.0))))

    presets = [
        (12, 126, 9, 0.72),
        (10, 110, 8, 0.85),
        (8, 94, 8, 0.98),
        (6, 78, 7, 1.12),
        (5, 64, 6, 1.25),
    ]

    best_bytes = None
    best_cnt = 12
    for target_cnt, grid_sz, max_c, eps in presets:
        n_src = len(cleaned)
        step_cnt = min(target_cnt, n_src)
        if step_cnt <= 1:
            indices = [0]
        else:
            indices = [int(round(i * (n_src - 1) / float(step_cnt - 1))) for i in range(step_cnt)]

        sampled = [cleaned[i] for i in indices]
        palette = _extract_palette(sampled, max_colors=max_c)
        rgb_cache = {}

        layers = []
        ind = 1
        k = len(sampled)
        for fi, fim in enumerate(sampled):
            ip = int(round(fi * total_frames / float(k)))
            op = int(round((fi + 1) * total_frames / float(k)))
            if op <= ip:
                op = ip + 1
            layer_specs = _vectorize_frame_layers(fim, bbox, grid_sz, palette, rgb_cache, eps=eps)
            for col, paths in layer_specs:
                layers.append(_make_shape_layer(ind, f"f{fi}_{ind}", col, paths, ip, op, total_frames))
                ind += 1

        layers = _apply_effect_layer_wrapper(layers, effect_id, total_frames)
        doc = {
            "tgs": 1,
            "v": "5.5.2",
            "fr": 60,
            "ip": 0,
            "op": total_frames,
            "w": 512,
            "h": 512,
            "nm": "anim_sticker",
            "ddd": 0,
            "assets": [],
            "layers": layers,
        }
        tgs = _pack_tgs(doc)
        best_bytes = tgs
        best_cnt = k
        if len(tgs) <= 62500:
            return tgs, {"size_kb": round(len(tgs) / 1024.0, 1), "frames": k}

    return best_bytes, {"size_kb": round(len(best_bytes) / 1024.0, 1), "frames": best_cnt}


def generate_tgs(src_tuple, effect_id: str = "none"):
    if not isinstance(src_tuple, (tuple, list)) or len(src_tuple) < 2:
        raise ValueError("Invalid source tuple for generate_tgs")

    kind = src_tuple[0]
    if kind == "lottie":
        tgs = wrap_lottie_with_effect(src_tuple[1], effect_id=effect_id)
        return tgs, {"size_kb": round(len(tgs) / 1024.0, 1)}

    if kind == "gif_frames":
        payload = src_tuple[1]
        if isinstance(payload, (tuple, list)) and len(payload) == 2 and isinstance(payload[0], list):
            frames, dur_sec = payload[0], float(payload[1])
        else:
            frames = payload
            dur_sec = float(src_tuple[2]) if len(src_tuple) >= 3 and isinstance(src_tuple[2], (int, float)) else 2.0
        return build_animated_gif_tgs(frames, total_dur_sec=dur_sec, effect_id=effect_id)

    if kind == "image":
        im = src_tuple[1]
        if isinstance(im, (bytes, bytearray)):
            im = Image.open(io.BytesIO(im)).convert("RGBA")
        return build_static_image_tgs(im, effect_id=effect_id)

    raise ValueError(f"Unsupported source kind: {kind}")

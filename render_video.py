"""Render Astral Age from procedural artwork and an original synth score."""
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
import wave

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

W, H, FPS, SECONDS = 720, 1280, 24, 48
ROOT = Path(__file__).resolve().parent
FONTS = Path("/usr/share/fonts/truetype/dejavu")
FFMPEG = "/usr/bin/ffmpeg"
SEED = 20261208
TAU = math.tau
LANCZOS = Image.Resampling.LANCZOS


def noise(rng, w, h, size):
    samples = rng.integers(0, 256, (h, w), dtype=np.uint8)
    return np.asarray(Image.fromarray(samples).resize(size, Image.Resampling.BICUBIC),
                      dtype=np.float32) / 255 - .5


def sky(seed, style):
    """Build overscan backgrounds with carved dust lanes and stars at two depths."""
    rng = np.random.default_rng(seed)
    w, h = W + 48, H + 48
    y, x = np.mgrid[-1:1:complex(h), -1:1:complex(w)].astype(np.float32)
    clouds = sum(a * noise(rng, n, int(n * 1.65), (w, h))
                 for n, a in [(5, .82), (11, .38), (25, .20), (56, .12), (112, .065)])
    drift = noise(rng, 8, 11, (w, h))
    bend = x * .58 + y + .30 * np.sin(3 * x + 1.6 * y) + .43 * clouds
    if style == 4:
        # A spiral whose eye sits behind the hood.
        dx, dy = x + .01, (y + .04) * 1.62
        radius = np.hypot(dx, dy)
        bend = np.sin(np.arctan2(dy, dx) * 2 - 5.1 * radius + clouds * 2) * .63
    ribbon = np.exp(-((bend - [.15, -.16, .07, .25, 0][style]) * 2.45) ** 2)
    folds = .5 + .5 * np.cos(bend * 32 + clouds * 11 + drift * 2)
    strata = np.clip(.40 + clouds * 1.17 + folds * .31, 0, 1)
    hot = ribbon * strata ** 1.65
    cold = np.exp(-((bend + .40) * 3.2) ** 2) * np.clip(.46 + clouds, 0, 1) ** 1.9
    if style == 2:
        hot *= .66
        cold += .18 * np.exp(-3.2 * (x*x + (y + .18)**2))
    if style == 3:
        hot *= .60
        cold *= .47
    glow = np.exp(-2.2 * (x*x + (y - .26)**2)) * np.clip(.4 + clouds, 0, 1)
    rgb = (np.array((10, 4, 36)) + hot[..., None] * np.array((225, 57, 178))
           + cold[..., None] * np.array((21, 143, 226))
           + glow[..., None] * np.array((49, 16, 86)))
    vignette = 1 - .40 * np.clip(.65*x*x + .45*y*y, 0, 1)
    grain = rng.normal(0, 1.35, (h, w)).astype(np.float32)
    sky_image = Image.fromarray(np.uint8(np.clip(rgb * vignette[..., None] + grain[..., None],
                                                0, 255)))
    small = ImageDraw.Draw(sky_image)
    for _ in range(3300):
        px, py = rng.integers((0, 0), (w, h))
        b = int(rng.uniform(18, 110) * rng.uniform(.25, 1))
        r, g, blue = sky_image.getpixel((int(px), int(py)))
        small.point((px, py), (min(255, r + b), min(255, g + b), min(255, blue + b)))
    near = Image.new("RGBA", (w, h))
    stars = ImageDraw.Draw(near)
    for i in range(164):
        px, py = rng.integers((12, 12), (w - 12, h - 12))
        strength = int(rng.uniform(76, 195))
        ink = ((255, 195, 234) if i % 3 == 0 else (193, 224, 255))
        if i < 21:
            star(stars, (px, py), rng.uniform(3, 10), ink + (strength,))
        else:
            stars.point((px, py), fill=ink + (strength,))
    return sky_image, near


def star(draw, center, size, color):
    x, y = center
    s = size
    draw.polygon([(x, y-s), (x+s*.14, y-s*.14), (x+s*.66, y),
                  (x+s*.14, y+s*.14), (x, y+s), (x-s*.14, y+s*.14),
                  (x-s*.66, y), (x-s*.14, y-s*.14)], fill=color)


def layer(frame, sprite, xy):
    frame.paste(sprite, tuple(map(round, xy)), sprite)


def glow_sprite(size, color, falloff=4):
    q = np.linspace(-1, 1, size, dtype=np.float32)
    r = q[:, None]**2 + q[None, :]**2
    alpha = np.clip((np.exp(-falloff*r) - np.exp(-falloff)) * 235, 0, 255)
    im = Image.new("RGBA", (size, size), color)
    im.putalpha(Image.fromarray(alpha.astype(np.uint8)))
    return im


def lighting(art, radius=8, broad=20):
    """Bake a bloom pass once for each reusable emissive layer."""
    result = art.filter(ImageFilter.GaussianBlur(radius))
    if broad:
        result = Image.alpha_composite(art.filter(ImageFilter.GaussianBlur(broad)), result)
    return Image.alpha_composite(result, art)


def planet():
    w, h = 620, 420
    cx, cy, pr = 310, 211, 112
    im = Image.new("RGBA", (w, h))
    d = ImageDraw.Draw(im, "RGBA")
    rng = np.random.default_rng(SEED + 99)

    def rings(start, end):
        for j in range(51):
            rad = 136 + j * 2.6
            band = .54 + .46 * math.cos(j*.42)
            if 24 <= j <= 27 or 43 <= j <= 45:
                continue
            ink = (int(124+103*band), int(99+95*band), int(175+79*band),
                   int((40 + 125*band)*rng.uniform(.52, 1)))
            pts = []
            for theta in np.linspace(start, end, 185):
                u, v = rad * np.cos(theta), rad * .265 * np.sin(theta)
                pts.append((cx + .915*u + .403*v, cy - .403*u + .915*v))
            d.line(pts, fill=ink, width=2)

    rings(math.pi, TAU)
    yy, xx = np.mgrid[-pr:pr+1, -pr:pr+1].astype(np.float32) / pr
    rr = xx*xx + yy*yy
    z = np.sqrt(np.maximum(0, 1-rr))
    lit = np.clip(.48 * -xx + .67 * -yy + .39*z, 0, 1)
    band = np.sin(31*(yy + xx*.29) + 2.5 * np.sin(xx*2.7 + 4*yy) + 2*z)
    band += noise(rng, 19, 16, rr.shape[::-1]) * 1.8
    hue = np.clip(.54 + .19 * band, .14, .92)
    rim = (1-z)**8 * np.clip(.48-.5*yy-.3*xx, .12, 1)
    rgb = (np.array((18, 9, 49)) + lit[..., None] * (
        np.array((108, 94, 158)) + hue[..., None] * np.array((130, 53, 65)))
        + rim[..., None]*np.array((105, 145, 180)))
    disc = Image.fromarray(np.uint8(np.dstack((np.clip(rgb, 0, 255),
                                                np.clip((1-rr)*pr, 0, 1)*255))))
    im.alpha_composite(disc, (cx-pr, cy-pr))
    rings(0, math.pi)
    return lighting(im, 3, 13)


def path(start, segments):
    """Sample hand-drawn cubic contours for the traveller."""
    points = [start]
    for a, b, end in segments:
        x, y = points[-1]
        for i in range(1, 13):
            t = i/12
            s = 1-t
            points.append((s**3*x + 3*s*s*t*a[0] + 3*s*t*t*b[0] + t**3*end[0],
                           s**3*y + 3*s*s*t*a[1] + 3*s*t*t*b[1] + t**3*end[1]))
    return points


def traveller(eyes=True):
    """The same hood, cloak and staff drawing is placed at three scales."""
    im = Image.new("RGBA", (380, 570))
    d = ImageDraw.Draw(im)

    def form(start, curves, fill, edge=None, width=2):
        pts = path(start, curves)
        d.polygon(pts, fill=fill)
        if edge:
            d.line(pts + [pts[0]], fill=edge, width=width, joint="curve")

    def seam(points, fill, width=2):
        d.line(points, fill=fill, width=width, joint="curve")

    form((149, 148), [
        ((127, 165), (110, 178), (92, 207)), ((67, 254), (83, 323), (48, 407)),
        ((43, 451), (39, 472), (18, 511)), ((63, 512), (85, 497), (96, 512)),
        ((135, 530), (160, 531), (187, 523)), ((216, 537), (245, 527), (267, 511)),
        ((235, 459), (223, 383), (221, 316)), ((252, 319), (263, 302), (269, 283)),
        ((261, 257), (248, 230), (232, 201)), ((212, 171), (185, 159), (184, 145)),
        ((169, 139), (160, 143), (149, 148))], (10, 8, 29), (91, 220, 248), 3)
    form((141, 174), [
        ((115, 211), (96, 264), (103, 318)), ((93, 410), (62, 467), (31, 504)),
        ((66, 488), (82, 502), (96, 508)), ((113, 475), (127, 440), (129, 384)),
        ((151, 302), (132, 246), (166, 174))], (35, 18, 57))
    form((167, 193), [
        ((194, 240), (188, 274), (203, 323)), ((190, 406), (221, 485), (252, 512)),
        ((233, 522), (212, 529), (191, 518)), ((166, 444), (173, 370), (160, 326)),
        ((153, 276), (166, 234), (167, 193))], (27, 21, 51))
    seam(path((112, 199), [((97, 234), (89, 280), (92, 333)),
                           ((79, 418), (63, 479), (37, 504))]), (139, 77, 165))
    seam(path((180, 218), [((201, 309), (168, 392), (220, 521))]), (74, 51, 104), 3)
    seam(path((132, 195), [((151, 252), (145, 312), (130, 366)),
                           ((125, 436), (119, 477), (105, 510))]), (71, 173, 202)
    )
    form((167, 69), [
        ((142, 78), (120, 111), (114, 139)), ((112, 162), (125, 198), (153, 215)),
        ((167, 229), (173, 217), (187, 208)), ((209, 195), (223, 173), (216, 146)),
        ((209, 115), (190, 84), (167, 69))], (28, 18, 51), (120, 222, 247), 3)
    form((169, 86), [
        ((140, 101), (127, 126), (126, 145)), ((121, 171), (140, 197), (154, 205)),
        ((156, 168), (147, 145), (169, 86))], (56, 32, 75))
    form((166, 104), [
        ((149, 121), (140, 142), (139, 161)), ((141, 183), (158, 195), (169, 201)),
        ((187, 190), (196, 177), (196, 158)), ((192, 139), (183, 118), (166, 104))],
        (4, 6, 20), (68, 87, 136))
    if eyes:
        d.polygon([(146, 155), (161, 159), (159, 163), (150, 161)], fill=(193, 255, 255))
        d.polygon([(176, 159), (189, 154), (185, 161), (177, 163)], fill=(193, 255, 255))
    d.polygon([(169, 213), (178, 222), (169, 231), (160, 222)], fill=(189, 227, 247))
    d.polygon([(169, 217), (174, 222), (169, 227), (164, 222)], fill=(117, 59, 145))

    seam([(288, 91), (275, 300), (261, 520)], (106, 109, 162), 8)
    seam([(287, 97), (274, 302), (260, 518)], (175, 231, 245), 2)
    for y in range(229, 266, 8):
        x = 288-(y-91)*.064
        seam([(x-5, y), (x+5, y-3)], (189, 137, 206), 3)
    form((228, 233), [
        ((242, 240), (246, 245), (255, 247)), ((263, 246), (271, 238), (278, 242)),
        ((288, 246), (286, 263), (274, 266)), ((265, 266), (258, 284), (243, 286)),
        ((231, 284), (225, 275), (223, 265))], (26, 17, 44), (94, 207, 240))
    d.arc((269, 48, 309, 104), 12, 168, fill=(154, 223, 240), width=3)
    d.arc((262, 50, 316, 95), 12, 168, fill=(139, 91, 175), width=2)
    d.ellipse((277, 59, 301, 83), fill=(248, 255, 255))
    return im


def title(subtitle, width):
    scale = 3
    bold = ImageFont.truetype(str(FONTS / "DejaVuSans-Bold.ttf"), 83*scale)
    regular = ImageFont.truetype(str(FONTS / "DejaVuSans.ttf"), 19*scale)
    text = "ASTRAL AGE"
    mask = Image.new("L", (690*scale, 137*scale))
    d = ImageDraw.Draw(mask)
    d.text((345*scale, 0), text, font=bold, anchor="mt", fill=255, stroke_width=0)
    # Shape the chrome from an abrupt skyline reflection and softer sky bands.
    stops = [0, .13, .38, .48, .51, .64, .83, 1]
    colors = [(246, 253, 255), (198, 226, 249), (98, 117, 193), (242, 167, 242),
              (53, 23, 100), (110, 82, 171), (174, 240, 252), (251, 250, 255)]
    row = np.arange(137*scale)/(64*scale)
    ramp = np.uint8(np.stack([np.interp(row, stops, c) for c in zip(*colors)], axis=-1))
    chrome = Image.fromarray(np.repeat(ramp[:, None, :], 690*scale, axis=1))
    art = Image.new("RGBA", mask.size)
    outline = Image.new("L", mask.size)
    ImageDraw.Draw(outline).text((345*scale, 0), text, font=bold, anchor="mt",
                                 fill=255, stroke_width=3*scale)
    ink = Image.new("RGBA", mask.size, (34, 17, 65))
    ink.putalpha(outline)
    art.alpha_composite(ink)
    bevel = Image.new("L", mask.size)
    ImageDraw.Draw(bevel).text((345*scale, 0), text, font=bold, anchor="mt",
                               fill=255, stroke_width=scale)
    art.paste((186, 212, 246, 255), (0, 0), bevel)
    art.paste(chrome, (0, 0), mask)
    d = ImageDraw.Draw(art)
    d.text((345*scale, 89*scale), subtitle, font=regular, anchor="mt",
           fill=(225, 243, 255), stroke_width=scale, stroke_fill=(28, 14, 53))
    for sign in (-1, 1):
        cx = (345 + sign * 135)*scale
        cy = 98*scale
        d.line((cx-29*scale, cy, cx+29*scale, cy), fill=(187, 128, 207, 230),
               width=scale)
        star(d, (cx+sign*35*scale, cy), 4*scale, (226, 193, 239, 255))
    return lighting(art.resize((width, round(width*137/690)), LANCZOS), 4, 11)


def glyph(draw, x, y, size, index, color, width=2):
    """Invented marks built only from elementary strokes; no font or alphabet."""
    r = size
    points = [(x, y-r), (x-r*.64, y+r*.62), (x+r*.64, y+r*.62), (x, y-r)]
    if index % 4 == 0:
        draw.line(points, fill=color, width=width)
        draw.ellipse((x-r*.19, y-r*.04, x+r*.19, y+r*.34), outline=color, width=width)
        draw.line((x-r*.86, y+r*.93, x+r*.86, y+r*.93), fill=color, width=width)
    elif index % 4 == 1:
        draw.ellipse((x-r*.64, y-r*.64, x+r*.64, y+r*.64), outline=color, width=width)
        draw.line((x, y-r*1.2, x, y+r*1.1), fill=color, width=width)
        draw.line((x-r*.92, y+r*.95, x-r*.92, y-r*.5), fill=color, width=width)
        draw.ellipse((x+r*.86, y-r*.95, x+r*1.02, y-r*.79), fill=color)
    elif index % 4 == 2:
        draw.line((x-r*.8, y-r*.8, x, y, x+r*.8, y-r*.8), fill=color, width=width)
        draw.line((x-r*.8, y+r*.8, x, y, x+r*.8, y+r*.8), fill=color, width=width)
        draw.ellipse((x-r*.22, y-r*.22, x+r*.22, y+r*.22), outline=color, width=width)
        draw.line((x-r*1.1, y, x-r*.84, y), fill=color, width=width)
    else:
        draw.line((x-r*.9, y+r*.6, x-r*.9, y-r*.55, x+r*.5, y-r*.55,
                   x+r*.5, y+r*.6, x-r*.9, y+r*.6), fill=color, width=width)
        draw.line((x-r*.2, y-r*1.1, x+r*.9, y+r*1.1), fill=color, width=width)
        draw.ellipse((x+r*.82, y-r*.8, x+r*1.04, y-r*.58), fill=color)


def sigil_wheel():
    n = 720
    im = Image.new("RGBA", (n, n))
    d = ImageDraw.Draw(im)
    cx = cy = n/2
    for r, col, width in [(299, (251, 133, 231), 2), (288, (255, 191, 242), 1),
                           (237, (116, 240, 255), 2), (228, (107, 177, 244), 1),
                           (198, (233, 176, 255), 2), (86, (149, 255, 255), 2),
                           (72, (244, 250, 255), 1)]:
        d.ellipse((cx-r, cy-r, cx+r, cy+r), outline=col, width=width)
    for i in range(144):
        a = i * TAU / 144
        r0 = 307 if i%6 == 0 else 303
        r1 = 321 if i%6 == 0 else 308
        d.line((cx+r0*math.cos(a), cy+r0*math.sin(a),
                cx+r1*math.cos(a), cy+r1*math.sin(a)), fill=(168, 133, 218), width=1)
    for i in range(18):
        a = i*TAU/18
        mark = Image.new("RGBA", (64, 64))
        glyph(ImageDraw.Draw(mark), 32, 32, 15, i, (198, 249, 255), 2)
        mark = mark.rotate(-a*180/math.pi-90, resample=Image.Resampling.BICUBIC)
        im.alpha_composite(mark, (round(cx+262*math.cos(a)-32),
                                  round(cy+262*math.sin(a)-32)))
    d = ImageDraw.Draw(im)
    for offset in (0, math.pi/3):
        pts = [(cx+196*math.cos(a), cy+196*math.sin(a))
               for a in (offset-math.pi/2, offset+math.pi/6, offset+5*math.pi/6)]
        d.line(pts+[pts[0]], fill=(223, 162, 249), width=2)
    for i in range(6):
        a = i*TAU/6
        x, y = cx+198*math.cos(a), cy+198*math.sin(a)
        d.ellipse((x-9, y-9, x+9, y+9), outline=(226, 239, 255), width=2)
        star(d, (x, y), 6, (213, 255, 255))
    for i in range(24):
        a = i*TAU/24
        d.line((cx+95*math.cos(a), cy+95*math.sin(a),
                cx+115*math.cos(a), cy+115*math.sin(a)), fill=(162, 216, 251))
    return lighting(im, 5, 15)


def rotation(a, b, c):
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    return np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]]) @ np.array(
        [[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]) @ np.array(
        [[1, 0, 0], [0, ca, -sa], [0, sa, ca]])


def chrome(normals):
    normals = normals / np.linalg.norm(normals, axis=-1, keepdims=True)
    # A hard studio horizon, reflected neon strips, and a narrow white softbox.
    v = normals[..., 1]
    stops = [-1, -.75, -.40, -.05, .02, .10, .35, .70, 1]
    cols = [(70, 28, 109), (167, 57, 167), (240, 198, 230), (249, 254, 255),
            (39, 32, 70), (45, 76, 115), (97, 193, 230), (211, 237, 248),
            (254, 254, 255)]
    base = np.stack([np.interp(v, stops, c) for c in zip(*cols)], axis=-1)
    highlight = np.exp(-((normals[..., 0]+.4)/.16)**2)*55
    return np.clip(base + highlight[..., None], 0, 255).astype(np.uint8)


def torus(angle):
    """Rasterize a smooth chrome mesh once per animation pose, not per video frame."""
    nu, nv = 108, 40
    u, v = np.meshgrid(np.linspace(0, TAU, nu+1), np.linspace(0, TAU, nv+1), indexing="ij")
    radius, tube = 152, 51
    pos = np.stack(((radius+tube*np.cos(v))*np.cos(u),
                    (radius+tube*np.cos(v))*np.sin(u), tube*np.sin(v)), axis=-1)
    norm = np.stack((np.cos(v)*np.cos(u), np.cos(v)*np.sin(u), np.sin(v)), axis=-1)
    rot = rotation(.94 + .17*math.sin(angle), .26*math.sin(angle*.7), -.40 + angle*.16)
    pos = pos @ rot.T
    norm = norm @ rot.T
    z = (pos[:-1, :-1, 2]+pos[1:, 1:, 2])*.5
    colors = chrome((norm[:-1, :-1]+norm[1:, 1:])*.5).reshape(-1, 3)
    size = 470
    xy = pos[..., :2] * (800 / (800-pos[..., 2:])) + size/2
    xy = xy.reshape(-1, 2)
    ids = np.arange((nu+1)*(nv+1)).reshape(nu+1, nv+1)
    faces = np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), axis=-1).reshape(-1, 4)
    im = Image.new("RGBA", (size, size))
    d = ImageDraw.Draw(im)
    for index in np.argsort(z, axis=None):
        d.polygon([tuple(q) for q in xy[faces[index]]], fill=tuple(colors[index])+(255,))
    return im


def tetrahedron(angle, size=230):
    vertices = np.array([(1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)], dtype=float)
    vertices *= size*.28
    vertices = vertices @ rotation(.52+angle*.42, angle*.53, -.28).T
    faces = [(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)]
    im = Image.new("RGBA", (size, size))
    d = ImageDraw.Draw(im)
    xy = vertices[:, :2] + size/2
    colors = [(230, 244, 250), (119, 63, 140), (55, 179, 213), (85, 71, 136)]
    for idx in sorted(range(4), key=lambda i: vertices[list(faces[i]), 2].mean()):
        face = faces[idx]
        pts = [tuple(xy[i]) for i in face]
        d.polygon(pts, fill=colors[idx])
        # Reflected nebula stripe across each planar face.
        p, q, r = np.array(pts)
        stripe = [tuple(.25*p+.75*q), tuple(.36*p+.64*q),
                  tuple(.36*p+.64*r), tuple(.25*p+.75*r)]
        d.polygon(stripe, fill=(172, 211, 239))
        d.line(pts+[pts[0]], fill=(207, 230, 248), width=2)
    return im


def ridge():
    im = Image.new("RGBA", (W, H))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(SEED+74)
    xs = np.linspace(0, W, 37)
    ys = 1091 + np.sin(xs*.011)*20 + rng.normal(0, 5, len(xs))
    pts = list(zip(xs, ys))
    d.polygon(pts+[(W, H), (0, H)], fill=(9, 7, 28))
    d.line(pts, fill=(143, 223, 250), width=3)
    for _ in range(85):
        x = rng.uniform(0, W)
        y = 1130+rng.uniform(0, 140)
        d.line((x, y, x+rng.uniform(4, 27), y-rng.uniform(1, 5)),
               fill=(43, 27, 67), width=1)
    for i in range(14):
        x = rng.uniform(10, W-10)
        y = float(np.interp(x, xs, ys))
        d.line((x, y+6, x-6, y-19, x+3, y-29, x+7, y+3),
               fill=(111, 102, 191), width=1)
    return lighting(im, 5, 9)


def portal_landscape():
    im = Image.new("RGBA", (W, H))
    y = np.arange(H, dtype=np.float32)
    band = np.exp(-((y-717)/113)**2)
    array = np.zeros((H, W, 4), dtype=np.uint8)
    array[:, :, :3] = np.array((227, 28, 128))
    array[:, :, 3] = (band*143).astype(np.uint8)[:, None]
    im = Image.fromarray(array)
    d = ImageDraw.Draw(im)
    # The chrome sun is intentionally interrupted by horizon slits.
    for y0 in range(480, 805):
        dy = (y0-642)/161
        half = 161*math.sqrt(max(0, 1-dy*dy))
        if y0 > 650 and (y0-650) % 26 < 4+(y0-650)//28:
            continue
        c = chrome(np.array([[.15, -dy, math.sqrt(max(.01, 1-dy*dy))]]))[0]
        d.line((360-half, y0, 360+half, y0), fill=tuple(c)+(220,), width=1)
    d.polygon([(0, 823), (80, 782), (155, 811), (260, 766), (362, 807),
               (476, 778), (544, 799), (662, 768), (720, 810), (720, 915), (0, 915)],
              fill=(31, 12, 55))
    d.polygon([(0, 843), (720, 843), (720, H), (0, H)], fill=(12, 7, 32))
    grid = Image.new("RGBA", (W, H))
    gd = ImageDraw.Draw(grid)
    for bottom in range(-1700, 2500, 160):
        gd.line((360+(bottom-360)*.018, 843, bottom, H), fill=(129, 46, 154, 170), width=2)
    for i in range(1, 17):
        yy = 843+437*(i/17)**2.5
        gd.line((0, yy, W, yy), fill=(183, 58, 183, round(80+140*i/17)), width=2)
    im.alpha_composite(lighting(grid, 4, 0))
    # Monumental arch: dark stone, chrome chamfers, twin cyan channels.
    arch = Image.new("RGBA", (W, H))
    ad = ImageDraw.Draw(arch)
    outer = [(192, 879), (192, 519), (211, 461), (259, 402), (310, 367),
             (360, 350), (410, 367), (461, 402), (509, 461), (528, 519), (528, 879)]
    inner = [(492, 879), (492, 525), (476, 479), (438, 430), (395, 401),
             (360, 389), (325, 401), (282, 430), (244, 479), (228, 525), (228, 879)]
    ad.polygon(outer+inner, fill=(28, 34, 69))
    ad.line(outer, fill=(225, 179, 232), width=3, joint="curve")
    ad.line(inner, fill=(126, 250, 255), width=5, joint="curve")
    mid = [(x*.5+u*.5, y*.5+v*.5) for (x, y), (u, v) in zip(outer, reversed(inner))]
    ad.line(mid, fill=(75, 173, 222), width=2, joint="curve")
    for sign in (-1, 1):
        x = 360+sign*150
        for yy in range(544, 855, 57):
            glyph(ad, x, yy, 8, yy//57, (207, 204, 250), 1)
    ad.line((173, 881, 547, 881), fill=(139, 244, 255), width=3)
    im.alpha_composite(lighting(arch, 7, 24))
    return im


def small_text(text, y, color=(175, 193, 230)):
    im = Image.new("RGBA", (W, H))
    font = ImageFont.truetype(str(FONTS / "DejaVuSans.ttf"), 12)
    d = ImageDraw.Draw(im)
    d.text((W/2, y), text, font=font, anchor="mt", fill=color)
    return im


def make_audio(path):
    rate = 48000
    count = SECONDS * rate
    signal = np.zeros((count, 2), dtype=np.float64)
    # Am9 / Fmaj7 / Cmaj7 / Gadd9; original pitches, synthesis and arrangement.
    chords = [[45, 52, 55, 59, 62], [41, 48, 52, 57, 64],
              [48, 55, 59, 62, 64], [43, 50, 57, 59, 62]]
    for k, chord in enumerate(chords):
        start = max(0, int((k*12-1)*rate))
        end = min(count, int(((k+1)*12+1.8)*rate))
        t = np.arange(end-start)/rate
        length = len(t)/rate
        env = np.minimum(t/2.5, 1) * np.minimum((length-t)/3.3, 1)
        for j, note in enumerate(chord):
            freq = 440*2**((note-69)/12)
            pad = np.zeros_like(t)
            # Fourier saw through a one-pole lowpass frequency response.
            # This is the analytic steady-state solution of the recurrence
            # y[n] = (1-a)*x[n] + a*y[n-1], avoiding millions of Python iterations.
            cutoff = 550 + j*45
            a = math.exp(-TAU*cutoff/rate)
            for detune in (-.0018, .0018):
                for harmonic in range(1, 17):
                    omega = TAU*freq*(1+detune)*harmonic/rate
                    response = (1-a)/(1-a*np.exp(-1j*omega))
                    pad += (np.sin(TAU*freq*(1+detune)*harmonic*t + np.angle(response)
                                   + j*.47) * abs(response) / harmonic)
            pad *= env * (.014 + .002*np.sin(TAU*.075*t))
            pan = j/(len(chord)-1)
            signal[start:end, 0] += pad*(1-.30*pan)
            signal[start:end, 1] += pad*(.70+.30*pan)
        bass_freq = 440*2**((chord[0]-12-69)/12)
        bass = .072*np.sin(TAU*bass_freq*t)*env
        signal[start:end] += bass[:, None]

    pentatonic = [69, 76, 79, 81, 83, 88, 83, 79, 76, 81, 79, 76]
    for i, onset in enumerate(np.arange(1.5, 47, .75)):
        start = int(onset*rate)
        n = min(int(3.4*rate), count-start)
        t = np.arange(n)/rate
        freq = 440*2**((pentatonic[i%len(pentatonic)]-69)/12)
        sound = .055*(np.sin(TAU*freq*t)+.18*np.sin(TAU*freq*2*t))
        sound *= np.minimum(t/.014, 1)*np.exp(-t/ .72)
        pan = .5 + .36*math.sin(i*1.7)
        signal[start:start+n, 0] += sound*(1-pan)
        signal[start:start+n, 1] += sound*pan
    # Quiet stereo cross delays supply a spatial tail, not borrowed samples.
    dry = signal.copy()
    for seconds, level in [(.31, .20), (.57, .14), (1.13, .09), (1.73, .05)]:
        offset = int(seconds*rate)
        signal[offset:] += dry[:-offset, ::-1]*level
    env = np.minimum(np.arange(count)/rate/1.8, 1)
    env *= np.minimum((count-np.arange(count))/rate/2.4, 1)
    signal *= env[:, None]
    signal = np.tanh(signal*1.65)
    pcm = np.int16(np.clip(signal, -1, 1)*29000)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.astype("<i2").tobytes())


class Renderer:
    def __init__(self):
        self.skies = [sky(SEED+i, i) for i in range(5)]
        self.planet = planet()
        self.ridge = ridge()
        self.traveller = traveller()
        self.titles = [title("a one-minute pilot", 644), title("the journey begins", 644)]
        self.wheel = sigil_wheel()
        self.portal = portal_landscape()
        self.orb = glow_sprite(180, (85, 231, 255), 5)
        self.core = glow_sprite(430, (109, 141, 255), 4)
        self.pink = glow_sprite(360, (237, 50, 194), 4)
        self.chrome_glow = glow_sprite(500, (53, 140, 241), 5)
        self.meshes = [torus(TAU*i/72) for i in range(72)]
        self.tetra = [tetrahedron(TAU*i/72) for i in range(72)]
        self.wheels = [self.wheel.rotate(i*1.5, resample=Image.Resampling.BICUBIC)
                       for i in range(64)]
        self.watch = self.traveller.resize((137, 205), LANCZOS)
        self.intro_actor = self.traveller.resize((198, 297), LANCZOS)
        self.final_actors = [self.traveller.resize((round(380*s), round(570*s)), LANCZOS)
                             for s in np.linspace(1.32, 1.58, 40)]
        self.walkers = [self.traveller.resize((round(380*s), round(570*s)), LANCZOS)
                        for s in np.linspace(.38, .28, 48)]
        self.small_wheel = self.wheel.resize((445, 445), LANCZOS)
        self.labels = [
            small_text("01    /    THE CELESTIAL WANDERER", 1185),
            small_text("02    /    THE MEMORY OF MATTER", 1185),
            small_text("03    /    A LANGUAGE OF LIGHT", 1185),
            small_text("04    /    BEYOND THE VEIL", 1185),
            small_text("05    /    THE JOURNEY BEGINS", 1210)]
        self.rng = np.random.default_rng(SEED+101)

    def actor(self, frame, sprite, x, y, pulse):
        # Native orb coordinates are (289, 71) in the shared silhouette.
        scale = sprite.width/380
        ox, oy = x+289*scale, y+71*scale
        glow = self.orb.resize((round(270*scale), round(270*scale)), Image.Resampling.BILINEAR)
        layer(frame, glow, (ox-glow.width/2, oy-glow.height/2))
        layer(frame, sprite, (x, y))
        d = ImageDraw.Draw(frame)
        star(d, (ox, oy), (19+3*pulse)*scale, (213, 255, 255))
        d.ellipse((ox-7*scale, oy-7*scale, ox+7*scale, oy+7*scale), fill=(248, 255, 255))

    def frame(self, index):
        scene = min(4, int(index/(FPS*9.6)))
        t = index/FPS - scene*9.6
        progress = t/9.6
        bg, near = self.skies[scene]
        xx = round(24+16*math.sin(index/360 + scene))
        yy = round(24+17*math.cos(index/480 + scene))
        frame = bg.crop((xx, yy, xx+W, yy+H))
        layer(frame, near.crop((48-xx, 48-yy, 48-xx+W, 48-yy+H)), (0, 0))
        pulse = math.sin(t*1.3)
        if scene == 0:
            layer(frame, self.planet, (98-12*progress, 408+8*progress))
            layer(frame, self.pink, (13, 780))
            layer(frame, self.ridge, (0, 0))
            self.actor(frame, self.intro_actor, 268, 819, pulse)
            # Readable from the first frame, then completes its fade-in.
            text = self.titles[0]
            if t < 1:
                text = text.copy()
                text.putalpha(text.getchannel("A").point(lambda v: int(v*(.78+.22*t))))
            layer(frame, text, (38, 189))
        elif scene == 1:
            layer(frame, self.chrome_glow, (94, 384))
            layer(frame, self.pink, (398, 690))
            pose = int(progress*71)
            layer(frame, self.meshes[pose], (123+18*math.sin(t*.25), 395+18*math.cos(t*.27)))
            front = self.tetra[(pose+23)%72].resize((280, 280), LANCZOS)
            back = self.tetra[(pose+41)%72].resize((170, 170), LANCZOS)
            layer(frame, front, (379+12*math.sin(t*.4), 796-35*progress))
            layer(frame, back, (35+20*progress, 291+18*math.sin(t*.25)))
            layer(frame, self.tetra[(pose+57)%72].resize((131, 131), LANCZOS),
                  (41, 865+17*math.sin(t*.3)))
            d = ImageDraw.Draw(frame)
            for i in range(44):
                a = i*TAU/44 + t*.14
                x = 360+298*math.cos(a)
                y = 658+145*math.sin(a)+30*math.sin(a*2)
                star(d, (x, y), 2.4+(i%5 == 0)*3, (164, 239, 255))
        elif scene == 2:
            layer(frame, self.core, (145, 356))
            wheel = self.wheels[min(63, int(progress*63))]
            s = 1+.035*math.sin(t*.34)
            if abs(s-1) > .002:
                wheel = wheel.resize((round(720*s), round(720*s)), Image.Resampling.BILINEAR)
            layer(frame, wheel, (360-wheel.width/2, 591-wheel.height/2))
            d = ImageDraw.Draw(frame)
            for i in range(20):
                a = i*TAU/20 + t*.035
                length = 160+70*math.sin(i*2.3)
                d.line((360+36*math.cos(a), 591+36*math.sin(a),
                        360+length*math.cos(a), 591+length*math.sin(a)),
                       fill=(96, 133, 202), width=1)
            layer(frame, self.orb, (270, 501))
            d = ImageDraw.Draw(frame)
            star(d, (360, 591), 53+4*pulse, (206, 255, 255))
            d.ellipse((345, 576, 375, 606), fill=(247, 255, 255))
            layer(frame, self.ridge, (0, 0))
            self.actor(frame, self.watch, 296, 881, pulse)
        elif scene == 3:
            layer(frame, self.core.resize((270, 460)), (225, 444))
            layer(frame, self.portal, (0, 0))
            d = ImageDraw.Draw(frame)
            for i in range(24):
                a = i*2.4+t*.16
                radius = 30 + (i*17)%103
                x = 360+radius*math.cos(a)
                y = 623+radius*1.3*math.sin(a)
                star(d, (x, y), 2+(i%4==0)*3, (161, 247, 255))
            actor = self.walkers[min(47, int(progress*47))]
            self.actor(frame, actor, 360-actor.width*.45,
                       1057-135*progress-actor.height, pulse)
            # Slow camera approach; all of the gate remains composed in frame.
            scale = 1+.035*progress
            ww, hh = round(W/scale), round(H/scale)
            frame = frame.crop(((W-ww)//2, (H-hh)//2, (W+ww)//2,
                                (H+hh)//2)).resize((W, H), Image.Resampling.BILINEAR)
        else:
            layer(frame, self.pink, (5, 663))
            wheel = self.wheels[min(63, int(progress*63))].resize((665, 665), Image.Resampling.BILINEAR)
            layer(frame, wheel, (28, 403))
            actor = self.final_actors[min(39, int(progress*39))]
            self.actor(frame, actor, 360-169*actor.width/380,
                       1100-actor.height*525/570, pulse)
            layer(frame, self.titles[1], (38, 174))
        layer(frame, self.labels[scene], (0, 0))
        return frame


def main():
    started = time.monotonic()
    print("Preparing procedural nebulae, chrome meshes and original score...", flush=True)
    renderer = Renderer()
    with tempfile.TemporaryDirectory(prefix="astral-age-") as tmp:
        audio = Path(tmp)/"score.wav"
        silent = Path(tmp)/"picture.mp4"
        make_audio(audio)
        print(f"Assets prepared in {time.monotonic()-started:.1f}s; rendering 1152 frames.", flush=True)
        command = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                   "-an", "-c:v", "libx264", "-crf", "20", "-preset", "medium",
                   "-threads", "4", "-pix_fmt", "yuv420p", str(silent)]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            for i in range(FPS*SECONDS):
                process.stdin.write(renderer.frame(i).tobytes())
                if (i+1) % 192 == 0:
                    print(f"{i+1}/1152 frames · {time.monotonic()-started:.1f}s", flush=True)
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError("Video encoding failed")
        output = ROOT/"video.mp4"
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(silent), "-i", str(audio),
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
                        "-b:a", "128k", "-t", str(SECONDS), "-movflags", "+faststart",
                        str(output)], check=True)
    report = {"duration": SECONDS, "resolution": [W, H], "fps": FPS,
              "file_size": output.stat().st_size,
              "render_seconds": round(time.monotonic()-started, 2)}
    print(output)
    print(json.dumps(report))
    (ROOT/"render-report.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()

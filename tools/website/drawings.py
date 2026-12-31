# SPDX-License-Identifier: BSD-2-Clause-Patent
"""The pictures of the website and the README, as SVG.

Every GPU gets the same triangle, cut into tiles of that GPU's own size (schema/gpus.json). In colour: runs on
a device. In grey: the code is there, not tested on a device. As lines: other projects have the port. As dashes: very different hardware.
"""
import html

GAP = 1.5  # between a tile and its edge
# The colours of the three corners, blended the way a GPU blends them: as light, not as numbers.
CORNERS = ((0xf0, 0x3e, 0x4d), (0x1f, 0xb5, 0x72), (0x2f, 0x6b, 0xff))
FONT = "-apple-system, 'Avenir Next', 'Segoe UI', 'PingFang SC', 'Noto Sans SC', sans-serif"
# The state colours are the ones of style.css.
THEMES = {
    "light": {"ink": "#16202b", "soft": "#566270", "line": "#c5ced8", "fill": "#f1f4f7",
              "tested": "#147a45", "code": "#5fbd88", "partial": "#d18a00", "edge": "#7f8b98"},
    "dark": {"ink": "#e6ebf0", "soft": "#9aa7b4", "line": "#3a4653", "fill": "#1a212a",
             "tested": "#35c27a", "code": "#2b7a50", "partial": "#e0a020", "edge": "#7f8b98"},
}


def triangle(width, height):
    return ((width * .5, height * .04), (width * .06, height * .95), (width * .94, height * .95))


def clip(polygon, box):
    """The part of a polygon inside box = (x0, y0, x1, y1) (Sutherland-Hodgman). Empty when it lies outside."""
    for axis, limit, sign in ((0, box[0], 1), (0, box[2], -1), (1, box[1], 1), (1, box[3], -1)):
        result = []
        for i, here in enumerate(polygon):
            before = polygon[i - 1]
            inside, was_inside = (sign * (p[axis] - limit) >= 0 for p in (here, before))
            if inside != was_inside:
                t = (limit - before[axis]) / (here[axis] - before[axis])
                result.append(tuple(a + t * (b - a) for a, b in zip(before, here)))
            if inside:
                result.append(here)
        polygon = result
    return polygon


def colour_at(point, corners):
    (x, y), (a, b, c) = point, corners
    area = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    u = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / area
    v = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / area
    weights = (u, v, 1 - u - v)
    return tuple(round(sum(w * corner[i] ** 2.2 for w, corner in zip(weights, CORNERS)) ** (1 / 2.2)) for i in range(3))


def tiles(width, height, tile):
    """(x, y, part, colour) of every tile: part is what the triangle covers, None where it does not touch the tile."""
    corners = triangle(width, height)
    for y in range(0, height, tile[1]):
        for x in range(0, width, tile[0]):
            part = clip(list(corners), (x + GAP, y + GAP, x + tile[0] - GAP, y + tile[1] - GAP))
            if not part:
                yield x, y, None, None
                continue
            centre = tuple(sum(p[i] for p in part) / len(part) for i in (0, 1))
            yield x, y, part, colour_at(centre, corners)


def draw_tiles(size, tile, state, empty=False):
    """One GPU's picture. Grey and lines take the colour of the text around it."""
    out = []
    for x, y, part, colour in tiles(*size, tile):
        box = '<rect x="%g" y="%g" width="%g" height="%g" ' % (x + GAP, y + GAP, tile[0] - 2 * GAP, tile[1] - 2 * GAP)
        if part is None:
            if empty:
                out.append(box + 'fill="none" stroke="currentColor" stroke-opacity=".12"/>')
            continue
        shape = '<path d="M%sZ" ' % "L".join("%.1f %.1f" % p for p in part)
        if state == "porting":
            fill = "#%02x%02x%02x" % colour
            out.append(box + 'fill="%s" fill-opacity=".2"/>%sfill="%s"/>' % (fill, shape, fill))
        elif state == "untested":
            light = sum(c * w for c, w in zip(colour, (.3, .59, .11))) / 255
            out.append(box + 'fill="currentColor" fill-opacity=".09"/>%sfill="currentColor" fill-opacity="%.2f"/>' % (
                shape, .7 - .55 * light))
        else:
            dash = ' stroke-dasharray="6 6"' if state == "distant" else ""
            out.append(box + 'fill="none" stroke="currentColor" stroke-width="1.5" stroke-opacity=".32"%s/>' % dash)
    if state in ("elsewhere", "distant"):
        out.append('<path d="M%sZ" fill="none" stroke="currentColor" stroke-width="4" stroke-linejoin="round" '
                   'stroke-opacity=".6"%s/>' % ("L".join("%.1f %.1f" % p for p in triangle(*size)),
                                                 ' stroke-dasharray="14 10"' if state == "distant" else ""))
    return "".join(out)


def emblem(gpu):
    return '<svg viewBox="0 0 384 256" aria-hidden="true">%s</svg>' % draw_tiles((384, 256), gpu["tile"], gpu["state"])


def hero(gpu):
    return '<svg viewBox="0 0 1152 768" aria-hidden="true">%s</svg>' % draw_tiles((1152, 768), gpu["tile"], "porting", True)


def picture(width, height, theme, title, body):
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" color="%s" '
            'font-family="%s" role="img"><title>%s</title>%s</svg>\n' % (
                width, height, width, height, THEMES[theme]["ink"], FONT, html.escape(title), "".join(body)))


def text(x, y, words, size, fill, weight=400, anchor="start"):
    return '<text x="%s" y="%s" font-size="%s" fill="%s" font-weight="%s" text-anchor="%s">%s</text>' % (
        x, y, size, fill, weight, anchor, html.escape(words))


def gpus_picture(gpus, labels, language, theme):
    """All GPUs in two rows, for the README."""
    colours, body = THEMES[theme], []
    column, row, small = 220, 216, .46
    for i, gpu in enumerate(gpus):
        x, y = 12 + i % 4 * column, 8 + i // 4 * row
        body.append('<g transform="translate(%d %d) scale(%s)">%s</g>' % (
            x, y, small, draw_tiles((384, 256), gpu["tile"], gpu["state"])))
        body.append(text(x, y + 146, "Adreno " + gpu["name"], 19, colours["ink"], 600))
        body.append(text(x, y + 168, labels[gpu["state"]], 14, colours["soft"]))
    title = {"en": "Supported GPUs", "zh": "支持的 GPU"}[language]
    return picture(4 * column, 2 * row - 20, theme, title, body)


def square(x, y, size, state, colours):
    """One feature, drawn like .mark in style.css."""
    box = '<rect x="%g" y="%g" width="%g" height="%g" rx="2" ' % (x + .5, y + .5, size - 1, size - 1)
    if state in ("tested", "code"):
        return box + 'fill="%s"/>' % colours[state]
    if state == "partial":
        return '<path d="M%g %gh%gL%g %gz" fill="%s"/>%sfill="none" stroke="%s"/>' % (
            x, y, size, x, y + size, colours[state], box, colours[state])
    if state in ("unported", "no-hardware"):
        line = '<path d="M%g %gL%g %g" stroke="%s"/>' % (x + 1, y + size - 1, x + size - 1, y + 1, colours["edge"])
        return box + 'fill="none" stroke="%s"/>' % colours["edge"] + (line if state == "no-hardware" else "")
    return "".join('<rect x="%g" y="%g" width="%g" height="%g" fill="%s"/>' % (
        x + i * size / 4, y, size / 8, size, colours["edge"]) for i in range(4))


def progress_picture(title, features, states, language, theme):
    """The feature grid of one GPU, for the README."""
    colours, body = THEMES[theme], []
    size, step, x = 18, 20, 0
    for family in features["groups"]:
        body.append(text(x, 18, family["name"], 16, colours["ink"], 600))
        body.append(text(x, 38, "%d / %d" % (family["implemented"], family["total"]), 13, colours["soft"]))
        for i, item in enumerate(family["items"]):
            body.append(square(x + i % 6 * step, 50 + i // 6 * step, size, item["state"], colours))
        x += 6 * step + 32
    width, x = x - 32, 0
    for state, names in states.items():
        words = "%s %d" % (names[language == "zh"], features["count"][state])
        body.append(square(x, 170, 14, state, colours))
        body.append(text(x + 21, 182, words, 13, colours["soft"]))
        x += 45 + sum(130 if ord(c) > 0x2e80 else 69 for c in words) // 10
    return picture(max(width, x), 192, theme, title, body)


STEPS = {
    "en": (("App", "calls Metal", ""), ("Metal objects", "buffers and encoders", "objc/"),
           ("Shader compiler", "AIR to Adreno code", "cpp/air-to-nir"), ("Planner", "passes, barriers, tiles", "rust/metal-plan"),
           ("Commands", "for each generation", "cpp/pm4-a740"), ("Kernel driver", "in UniXNU", "")),
    "zh": (("应用", "调用 Metal", ""), ("Metal 对象", "缓冲、贴图、编码器", "objc/"),
           ("着色器编译", "AIR 变成 Adreno 指令", "cpp/air-to-nir"), ("计划", "渲染过程、同步、图块", "rust/metal-plan"),
           ("GPU 命令", "每一代各自生成", "cpp/pm4-a740"), ("内核驱动", "在 UniXNU 里", "")),
}


def design_picture(language, theme):
    """The way of a draw call. The compiler and the planner work side by side."""
    colours, body = THEMES[theme], []
    places = ((0, 75), (176, 75), (372, 10), (372, 140), (568, 75), (744, 75))
    lines = ((0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (4, 5))
    width, height = 150, 86
    for a, b in lines:
        (x0, y0), (x1, y1) = places[a], places[b]
        x0, y0, y1 = x0 + width, y0 + height / 2, y1 + height / 2
        middle = (x0 + x1) / 2
        body.append('<path d="M%s %sH%sV%sH%s" fill="none" stroke="%s" stroke-width="1.5"/>' % (
            x0, y0, middle, y1, x1, colours["line"]))
    for (x, y), (name, what, folder) in zip(places, STEPS[language]):
        ours = bool(folder)
        body.append('<rect x="%s" y="%s" width="%d" height="%d" rx="4" fill="%s" stroke="%s"%s/>' % (
            x + .75, y + .75, width - 1.5, height - 1.5, colours["fill"] if ours else "none", colours["line"],
            "" if ours else ' stroke-dasharray="4 4"'))
        body.append(text(x + 12, y + 27, name, 16, colours["ink"], 600))
        body.append(text(x + 12, y + 48, what, 11.5, colours["soft"]))
        if folder:
            body.append(text(x + 12, y + 70, folder, 11.5, colours["ink"]))
    title = {"en": "How a draw call reaches the GPU", "zh": "一次绘制怎样到达 GPU"}[language]
    return picture(894, 236, theme, title, body)

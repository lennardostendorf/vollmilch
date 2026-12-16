"""Milchprodukte family logo: a pixel-art cow head on a 32x32 grid, plus the shared 5x7 pixel-font
wordmark. Same palette, outline and banner layout as vollmilch / quattropak / burrata.
python make_milchprodukte_logo.py <outdir>"""
import sys
from PIL import Image, ImageColor

OUT = '#4a5a70'
P = {'#': OUT, 'W': '#ffffff', 'm': '#fbf9f2', 's': '#ece7da', 'S': '#d9d1bd', 'e': '#e9e2cc',
     'd': '#d3cbb3', 'b': '#d6e8f5', 'B': '#bcd6ea', 'c': '#a9c8df', 'C': '#8fb3cf', 'g': '#c8d3df'}
SPOT, SPOT2 = OUT, '#5d6d84'            # cow spots
MUZ, MUZ2 = '#f3d3cc', '#e6b8b0'        # soft pink nose
N = 32
g = [[None] * N for _ in range(N)]


def put(x, y, c):
    if 0 <= x < N and 0 <= y < N:
        g[y][x] = c


def ell(cx, cy, rx, ry, p=2):
    return lambda x, y: abs((x + .5 - cx) / rx) ** p + abs((y + .5 - cy) / ry) ** p <= 1


def outline_fill(mask, shade):
    for y in range(N):
        for x in range(N):
            if not mask(x, y):
                continue
            edge = any(not mask(x + dx, y + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))
            put(x, y, '#' if edge else shade(x, y))


# --- horns (behind the head) -------------------------------------------------
HORN = [".##.",
        "#ee#",
        "#ed#",
        ".#d#"]
for dy, row in enumerate(HORN):
    for dx, c in enumerate(row):
        if c != '.':
            put(7 + dx, 2 + dy, P.get(c, c) if c != '#' else OUT)
            put(24 - dx, 2 + dy, P.get(c, c) if c != '#' else OUT)

# --- ears (behind the head) --------------------------------------------------
earL, earR = ell(4.6, 10.6, 4.4, 2.3), ell(27.4, 10.6, 4.4, 2.3)
outline_fill(earL, lambda x, y: MUZ if (y == 10 and 3 <= x <= 6) else P['s'])
outline_fill(earR, lambda x, y: MUZ if (y == 10 and 25 <= x <= 28) else P['S'])

# --- head + muzzle ---------------------------------------------------------
head = ell(16, 12.5, 9.2, 9.0, 2.6)
muz = ell(16, 22.6, 8.4, 5.2, 3.2)
both = lambda x, y: head(x, y) or muz(x, y)
spotA = ell(22.4, 7.6, 4.6, 3.9)        # patch above the right eye
spotB = ell(9.6, 5.2, 3.4, 2.6)         # small patch top left


def shade(x, y):
    if muz(x, y):
        return MUZ2 if (x + .5 - 16) > 5.2 or y >= 26 else MUZ
    if spotA(x, y) or spotB(x, y):
        return SPOT2 if x >= 24 else SPOT
    if x >= 23:
        return P['S']
    if x >= 21:
        return P['s']
    return P['m']


outline_fill(both, shade)
# seam between head and muzzle
for y in range(N):
    for x in range(N):
        if muz(x, y) and not muz(x, y - 1) and head(x, y - 1):
            put(x, y, OUT)
# highlight on the forehead
for x, y in ((11, 9), (11, 10), (12, 8), (13, 8)):
    put(x, y, P['W'])
# eyes (2 px tall, highlight on top-left)
for ex in (11, 20):
    put(ex, 12, OUT); put(ex + 1, 12, OUT); put(ex, 13, OUT); put(ex + 1, 13, OUT)
# nostrils
for nx in (11, 19):
    put(nx, 21, OUT); put(nx + 1, 21, OUT); put(nx, 22, OUT); put(nx + 1, 22, OUT)
    put(nx, 23, MUZ2); put(nx + 1, 23, MUZ2)
# shadow on the table
for x in range(9, 24):
    put(x, 28, P['g'])
for x in range(11, 22):
    put(x, 29, P['g'])

ICON = [[(P[c] if c in P else c) if c else None for c in row] for row in g]

FONT = {
    'M': ["#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"],
    'I': ["###", ".#.", ".#.", ".#.", ".#.", ".#.", "###"],
    'L': ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
    'C': [".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."],
    'H': ["#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    'P': ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
    'R': ["####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"],
    'O': [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    'D': ["####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."],
    'U': ["#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    'K': ["#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"],
    'T': ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
    'E': ["#####", "#....", "#....", "####.", "#....", "#....", "#####"]}


def svg_from(grid, W, H, title, bg=None):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" shape-rendering="crispEdges"><title>{title}</title>']
    if bg: out.append(f'<rect width="{W}" height="{H}" fill="{bg}"/>')
    for y in range(H):
        x = 0
        while x < W:
            c = grid[y][x]
            if c is None or c == bg: x += 1; continue
            x2 = x
            while x2 + 1 < W and grid[y][x2 + 1] == c: x2 += 1
            out.append(f'<rect x="{x}" y="{y}" width="{x2 - x + 1}" height="1" fill="{c}"/>')
            x = x2 + 1
    out.append('</svg>')
    return ''.join(out)


def png_from(grid, W, H, scale, bg=None):
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0) if bg is None else bg)
    for y in range(H):
        for x in range(W):
            if grid[y][x]: im.putpixel((x, y), ImageColor.getrgb(grid[y][x]) + (255,))
    return im.resize((W * scale, H * scale), Image.NEAREST)


def text_width(text):
    return sum(len(FONT[ch][0]) + 1 for ch in text) - 1


def draw_text(B, text, x0, y0, k=2):
    cx = x0
    for ch in text:
        for r, row in enumerate(FONT[ch]):
            for c, v in enumerate(row):
                if v == '#':
                    for dy in range(k):
                        for dx in range(k): B[y0 + r * k + dy][cx + c * k + dx] = OUT
        cx += (len(FONT[ch][0]) + 1) * k


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else '.'
    suf = ''
    open(f'{out}/milchprodukte_logo{suf}.svg', 'w').write(svg_from(ICON, N, N, 'Milchprodukte'))
    for s in (128, 256, 512): png_from(ICON, N, N, s // N).save(f'{out}/milchprodukte_logo{suf}_{s}.png')
    # banner (same layout as the others: icon at +3,+3, 2x text at x=38,y=14)
    text = 'MILCHPRODUKTE'
    W = 38 + text_width(text) * 2 + 4; H = 38
    B = [['#ffffff'] * W for _ in range(H)]
    for y in range(N):
        for x in range(N):
            if ICON[y][x]: B[y + 3][x + 3] = ICON[y][x]
    draw_text(B, text, 38, 14)
    open(f'{out}/milchprodukte_banner{suf}.svg', 'w').write(svg_from(B, W, H, 'Milchprodukte', bg='#ffffff'))
    png_from(B, W, H, 6, bg='#ffffff').save(f'{out}/milchprodukte_banner{suf}.png')
    # stacked version: icon above the wordmark (1x text), for square spots
    W2 = max(N, text_width(text)) + 6; H2 = N + 3 + 7 + 6
    S = [['#ffffff'] * W2 for _ in range(H2)]
    ox = (W2 - N) // 2
    for y in range(N):
        for x in range(N):
            if ICON[y][x]: S[y + 3][x + ox] = ICON[y][x]
    draw_text(S, text, (W2 - text_width(text)) // 2, N + 3, k=1)
    open(f'{out}/milchprodukte_stacked{suf}.svg', 'w').write(svg_from(S, W2, H2, 'Milchprodukte', bg='#ffffff'))
    png_from(S, W2, H2, 8, bg='#ffffff').save(f'{out}/milchprodukte_stacked{suf}.png')

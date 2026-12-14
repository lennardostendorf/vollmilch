"""Interactive `vollmilch init`: asks for the image, reads its channels and lets you tick the
channels for each role in the terminal; everything else gets the template's defaults.

The questions (everything not asked keeps the commented default in config.yaml):
  1. image file or folder        -> source.type (detected), source.path, pixel size if missing
  2. nuclear channel             -> segmentation.nuclear_channel (also left out of the embedding)
  3. regions                     -> regions.type / regions.path (GeoJSON files found are offered)
  4. segmentation mode           -> segmentation.mode (+ cyto_channels for mode cells, grid_px for mode grid)
     main measure, also measure  -> measures.main, measures.also (e.g. cell mean + nucleus mean)
  5. channels to leave out       -> features.exclude (Blank/Empty/autofluorescence pre-ticked)
  6. thumbnail channels          -> thumbnails.channels
  7. asinh cofactor              -> transform.cofactor (one value, suggested from the pixels) or
                                    transform.cofactors: cofactors.csv (from `vollmilch cofactors`)
  8. experimental design         -> samples_table: samples.csv next to the config, one row per sample,
                                    with the columns named (condition, patient, ...); only if no
                                    samples.csv exists next to the config or the images (then it is used)
     Harmony batch columns       -> embedding.batch_key (one column or a list; only with a samples table)

The prompts work in any terminal: arrow keys + space where the terminal allows raw key input
(macOS, Linux), numbered lists otherwise (e.g. Windows). Tests drive the flow with a scripted
prompter."""
from __future__ import annotations

import glob
import os
import re
import shutil
import sys
from pathlib import Path

import yaml

NUCLEAR_RX = re.compile(r"^(dapi|hoechst|dna\d*|nuclei|nucleus|draq5|sytox|ir191|ir193|h3)\b", re.I)
SKIP_RX = re.compile(r"blank|empty|autofluo|^af\d*$|^bg\b|background|^none$|^ch\d+$|unused", re.I)
MEMBRANE_RX = re.compile(r"na.?k|atpase|pan.?ck|e.?cad|cd45\b|cd44|hla|wga|b.?catenin|beta.?catenin|vimentin|cd298", re.I)
IMAGE_EXT = (".qptiff", ".ome.tif", ".ome.tiff", ".tif", ".tiff")


# ---------------------------------------------------------------------------- prompts
class Prompter:
    """text / choice / toggle / confirm; subclasses do the terminal work."""

    def say(self, msg=""):
        print(msg)

    def text(self, question, default=None, path=False) -> str:
        raise NotImplementedError

    def choice(self, question, options, default=0, descriptions=None) -> int:
        raise NotImplementedError

    def toggle(self, question, options, selected=(), hint=None) -> list[int]:
        raise NotImplementedError

    def confirm(self, question, default=False) -> bool:
        a = self.text(f"{question} [{'Y/n' if default else 'y/N'}]", "").strip().lower()
        return default if not a else a.startswith("y")


def _path_completer():
    try:
        import readline
    except ImportError:  # Windows without pyreadline
        return None
    import glob

    def complete(text, state):
        p = os.path.expanduser(text)
        hits = [h + ("/" if os.path.isdir(h) else "") for h in sorted(glob.glob(p + "*"))]
        return hits[state] if state < len(hits) else None

    readline.set_completer_delims(" \t\n")
    readline.set_completer(complete)
    readline.parse_and_bind("bind ^I rl_complete" if "libedit" in (readline.__doc__ or "") else "tab: complete")
    return readline


class PlainPrompter(Prompter):
    """Numbered lists and typed answers: works everywhere, also when input is piped."""

    def text(self, question, default=None, path=False):
        rl = _path_completer() if path else None
        try:
            a = input(f"? {question}" + (f" [{default}]" if default not in (None, "") else "") + ": ").strip()
        finally:
            if rl:
                rl.set_completer(None)
        return a or (default or "")

    def _list(self, options, marks):
        w = max(len(o) for o in options) + 9
        cols = max(1, min(4, shutil.get_terminal_size((100, 24)).columns // w))
        rows = -(-len(options) // cols)
        for r in range(rows):
            print("  " + "".join(f"{marks[i]}{i + 1:>3} {options[i]:<{w - 7}}" for i in range(r, len(options), rows)))

    def choice(self, question, options, default=0, descriptions=None):
        print(f"? {question}")
        if descriptions:
            w = max(len(o) for o in options) + 2
            for i, (o, d) in enumerate(zip(options, descriptions)):
                print(f"  {'>' if i == default else ' '}{i + 1:>3} {o:<{w}}{d}")
        else:
            self._list(options, [">" if i == default else " " for i in range(len(options))])
        while True:
            a = input(f"  number [{default + 1}]: ").strip()
            if not a:
                return default
            if a.isdigit() and 1 <= int(a) <= len(options):
                return int(a) - 1
            hits = [i for i, o in enumerate(options) if o.lower() == a.lower()]
            if hits:
                return hits[0]
            print("  please give a number from the list")

    def toggle(self, question, options, selected=(), hint=None):
        sel = set(selected)
        print(f"? {question}" + (f"  ({hint})" if hint else ""))
        while True:
            self._list(options, ["*" if i in sel else " " for i in range(len(options))])
            a = input("  toggle numbers (e.g. 2 5-7), a = all, n = none, Enter = done: ").strip().lower()
            if not a:
                return sorted(sel)
            if a in ("a", "all"):
                sel = set(range(len(options)))
                continue
            if a in ("n", "none"):
                sel = set()
                continue
            for part in re.split(r"[ ,]+", a):
                m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
                if not m:
                    print(f"  ignored {part!r}")
                    continue
                lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
                for i in range(lo - 1, min(hi, len(options))):
                    if i >= 0:
                        sel ^= {i}


class TerminalPrompter(PlainPrompter):
    """Arrow keys / space / Enter in raw (cbreak) mode; macOS and Linux terminals."""

    REV, DIM, GRN, OFF = "\x1b[7m", "\x1b[2m", "\x1b[32m", "\x1b[0m"

    @staticmethod
    def available() -> bool:
        try:
            import termios  # noqa: F401
            import tty  # noqa: F401
        except ImportError:
            return False
        return sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM", "") not in ("", "dumb")

    def _keys(self):
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        try:
            while True:
                b = os.read(fd, 16).decode(errors="ignore")
                for k in self._parse(b):
                    yield k
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    @staticmethod
    def _parse(b):
        arrows = {"\x1b[A": "up", "\x1b[B": "down", "\x1b[C": "right", "\x1b[D": "left",
                  "\x1bOA": "up", "\x1bOB": "down", "\x1bOC": "right", "\x1bOD": "left"}
        i = 0
        while i < len(b):
            if b[i] == "\x1b" and b[i:i + 3] in arrows:
                yield arrows[b[i:i + 3]]
                i += 3
                continue
            c = b[i]
            i += 1
            if c in "\r\n":
                yield "enter"
            elif c == " ":
                yield "space"
            elif c == "\x1b":
                continue
            else:
                yield {"k": "up", "j": "down", "l": "right", "h": "left"}.get(c, c)

    def _run(self, question, options, sel, multi, cursor, descriptions=None, hint=None):
        out = sys.stdout
        tw, th = shutil.get_terminal_size((100, 24))
        if descriptions:
            cols, w = 1, max(len(o) for o in options) + 6
        else:
            w = max(len(o) for o in options) + 6
            cols = max(1, min(len(options), (tw - 2) // w))
        rows = -(-len(options) // cols)
        maxrows = max(3, th - 5)
        keys = "↑↓←→ move · space tick · a all/none · Enter done" if multi else "↑↓←→ move · Enter choose"
        head = f"{self.GRN}?{self.OFF} {question}  {self.DIM}({hint + ' · ' if hint else ''}{keys}){self.OFF}"
        drawn = 0
        top = 0
        out.write("\x1b[?25l")
        gen = self._keys()
        try:
            while True:
                r = cursor // cols
                top = min(max(top, r - maxrows + 1), r)
                lines = [head]
                for rr in range(top, min(rows, top + maxrows)):
                    cells = []
                    for cc in range(cols):
                        i = rr * cols + cc
                        if i >= len(options):
                            break
                        mark = ("[x]" if i in sel else "[ ]") if multi else ("(•)" if i in sel else "( )")
                        txt = f"{mark} {options[i]}"
                        if descriptions:
                            txt = f"{txt:<{w}}{self.DIM if i != cursor else ''}{descriptions[i]}"
                        else:
                            txt = f"{txt:<{w - 1}}"
                        cells.append(f"{self.REV}{txt}{self.OFF}" if i == cursor else txt)
                    lines.append("  " + " ".join(cells) + self.OFF)
                if rows > maxrows:
                    lines.append(f"  {self.DIM}rows {top + 1}-{min(rows, top + maxrows)} of {rows}{self.OFF}")
                if drawn:
                    out.write(f"\x1b[{drawn}A\r")
                out.write("\x1b[J" + "\n".join(lines) + "\n")
                out.flush()
                drawn = len(lines)
                k = next(gen)
                if k == "up":
                    cursor = cursor - cols if cursor - cols >= 0 else cursor
                elif k == "down":
                    cursor = cursor + cols if cursor + cols < len(options) else cursor
                elif k == "left":
                    cursor = max(0, cursor - 1)
                elif k == "right":
                    cursor = min(len(options) - 1, cursor + 1)
                elif k == "space" and multi:
                    sel ^= {cursor}
                elif k == "a" and multi:
                    sel = set() if len(sel) == len(options) else set(range(len(options)))
                elif k in ("enter", "space"):
                    if not multi:
                        sel = {cursor}
                    break
        finally:
            if hasattr(gen, "close"):  # restores the terminal mode
                gen.close()
            out.write("\x1b[?25h")
        out.write(f"\x1b[{drawn}A\r\x1b[J")
        chosen = [options[i] for i in sorted(sel)]
        out.write(f"{self.GRN}?{self.OFF} {question}: {', '.join(chosen) if chosen else '(none)'}\n")
        out.flush()
        return sel

    def choice(self, question, options, default=0, descriptions=None):
        return next(iter(self._run(question, options, {default}, False, default, descriptions)))

    def toggle(self, question, options, selected=(), hint=None):
        sel = set(selected)
        return sorted(self._run(question, options, sel, True, min(sel) if sel else 0, hint=hint))


class ScriptedPrompter(Prompter):
    """For tests: answers by question keyword (case-sensitive substring); records the questions asked."""

    def __init__(self, answers: dict):
        self.answers, self.asked, self.log = answers, [], []

    def say(self, msg=""):
        self.log.append(msg)

    def _get(self, question, default):
        self.asked.append(question)
        for k, v in self.answers.items():
            if k in question:
                return v
        return default

    def text(self, question, default=None, path=False):
        return str(self._get(question, default) or "")

    def choice(self, question, options, default=0, descriptions=None):
        a = self._get(question, None)
        return default if a is None else options.index(a)

    def toggle(self, question, options, selected=(), hint=None):
        a = self._get(question, None)
        return sorted(selected) if a is None else [options.index(x) for x in a]

    def confirm(self, question, default=False):
        a = self._get(question, None)
        return default if a is None else bool(a)


def make_prompter() -> Prompter:
    return TerminalPrompter() if TerminalPrompter.available() else PlainPrompter()


# ---------------------------------------------------------------------------- template editing
def _yv(v) -> str:
    """A value as YAML flow text, e.g. DAPI, 0.325, [DAPI, 'CD3: T']."""
    if isinstance(v, (list, tuple)):
        return yaml.safe_dump(list(v), default_flow_style=True, width=10**6).strip()
    if v is None:
        return "null"
    return yaml.safe_dump([v], default_flow_style=True, width=10**6).strip()[1:-1]


def set_value(txt: str, key: str, value, comment: str | None = None) -> str:
    """Set `section.key` (or a top-level key) in the template text, keeping its comment column.
    Uncomments a commented-out key. Raises if the key is not in the template."""
    lines = txt.split("\n")
    *sec, k = key.split(".")
    if sec:  # the lines from `section:` to the next top-level line
        try:
            lo = next(i for i, l in enumerate(lines) if l.startswith(f"{sec[0]}:")) + 1
        except StopIteration:
            raise RuntimeError(f"config template has no section {sec[0]}; update the init wizard") from None
        hi = next((i for i in range(lo, len(lines)) if re.match(r"^[A-Za-z_]", lines[i])), len(lines))
        indent = "  "
    else:
        lo, hi, indent = 0, len(lines), ""
    rx = re.compile(rf"^{indent}(#\s*)?{re.escape(k)}:\s*([^#]*?)\s*(#.*)?$")
    for i in range(lo, hi):
        m = rx.match(lines[i])
        if not m:
            continue
        old = m.group(3)
        body = f"{indent}{k}: {_yv(value)}"
        c = comment if comment is not None else old
        if c:
            col = len(lines[i]) - len(old) if old else 0
            body += " " * max(1, col - len(body)) + (c if c.startswith("#") else f"# {c}")
        lines[i] = body
        return "\n".join(lines)
    raise RuntimeError(f"config template has no key {key}; update the init wizard")


def comment_out(txt: str, key: str) -> str:
    """Turn `  key: value  # comment` of section.key into a commented line (inactive)."""
    sec, k = key.split(".")
    lines = txt.split("\n")
    lo = next(i for i, l in enumerate(lines) if l.startswith(f"{sec}:")) + 1
    for i in range(lo, len(lines)):
        if re.match(r"^[A-Za-z_]", lines[i]):
            break
        if re.match(rf"^  {re.escape(k)}:", lines[i]):
            lines[i] = "  # " + lines[i][2:]
            return "\n".join(lines)
    raise RuntimeError(f"config template has no key {key}")


# ---------------------------------------------------------------------------- detection
def guess_image(cwd: Path) -> str:
    """Default answer for the image question: the single image in data/, else data/."""
    d = cwd / "data"
    if not d.is_dir():
        return ""
    imgs = [f for f in sorted(d.iterdir()) if (f.is_file() and f.name.lower().endswith(IMAGE_EXT))
            or (f.is_dir() and f.name.lower().endswith(".zarr"))]
    if len(imgs) == 1:
        return str(imgs[0].relative_to(cwd))
    return "data"


def guess_region_template(image: str, dirs: list[Path], default_dir: Path) -> str:
    """GeoJSON path template (with {image}) matching the files that exist for `image`:
    <dir>/<image>.geojson, a folder <dir>/<image>/ of GeoJSONs, or <dir>/<image>_*.geojson."""
    for d in dirs:
        if (d / f"{image}.geojson").is_file():
            return str(d / "{image}.geojson")
        if (d / image).is_dir() and any((d / image).glob("*.geojson")):
            return str(d / "{image}" / "*.geojson")
        if any(d.glob(f"{glob.escape(image)}_*.geojson")):
            return str(d / "{image}_*.geojson")
    return str(default_dir / "{image}.geojson")


def detect_type(p: Path) -> str:
    """qptiff | ome_tiff | ome_zarr | png_folder for a file or folder; ValueError if nothing usable."""
    from .sources import _zarr_kind

    n = p.name.lower()
    if p.is_file():
        if n.endswith(".qptiff"):
            return "qptiff"
        if n.endswith((".ome.tif", ".ome.tiff", ".tif", ".tiff")):
            return "ome_tiff"
        if n.endswith(".png"):
            raise ValueError(f"{p} is a single PNG: give the folder that holds one PNG per channel")
        raise ValueError(f"{p}: not a .qptiff, .ome.tif or folder of channel images")
    if not p.is_dir():
        raise ValueError(f"{p} does not exist")
    if n.endswith(".zarr") or _zarr_kind(p):
        return "ome_zarr"
    files = [f for f in p.iterdir() if f.is_file() and not f.name.startswith(".")]
    names = [f.name.lower() for f in files]
    if any(x.endswith(".qptiff") for x in names):
        return "qptiff"  # every .qptiff in the folder is one image
    if any(x.endswith((".ome.tif", ".ome.tiff")) for x in names):
        return "ome_tiff"
    if any(x.endswith(".png") for x in names):
        return "png_folder"
    tifs = [f for f in files if f.name.lower().endswith((".tif", ".tiff"))]
    if tifs:  # multichannel TIFFs = images; single-channel TIFFs = one file per channel
        import tifffile

        with tifffile.TiffFile(tifs[0]) as t:
            s = t.series[0]
            multi = len(s.shape) > 2 and min(s.shape[:-2] or (1,)) > 1
        return "ome_tiff" if multi else "png_folder"
    subs = [d for d in p.iterdir() if d.is_dir() and not d.name.startswith(".")]
    if any(d.name.lower().endswith(".zarr") or _zarr_kind(d) for d in subs):
        return "ome_zarr"
    for d in subs:
        if any(f.suffix.lower() in (".png", ".tif", ".tiff") for f in d.iterdir() if f.is_file()):
            return "png_folder"
    raise ValueError(f"{p}: no .qptiff, .ome.tif, .ome.zarr or channel images (PNG/TIFF) found")


def _open(kind, path, px=None, out="vollmilch_out"):
    from .sources import open_source

    return open_source({"source": {"type": kind, "path": str(path), "pixel_size_um": px,
                                   "channel_name_regex": None, "channel_names": None}, "output": out})


def _rel(p: Path, base: Path) -> str:
    p = Path(os.path.abspath(p))
    try:
        r = os.path.relpath(p, base)
    except ValueError:  # other drive on Windows
        return str(p)
    return str(p) if r.startswith(".." + os.sep + "..") else r


# ---------------------------------------------------------------------------- the flow
def run_wizard(out: Path, ui: Prompter, kind=None, cwd: Path | None = None) -> dict:
    """Ask the questions, write `out`, return the answers (for tests and the summary)."""
    from .config import load_config, template_text

    cwd = Path(cwd or os.getcwd()).resolve()
    base = Path(os.path.abspath(out)).parent
    ans: dict = {}
    ui.say("vollmilch init: a few questions about your images; all other settings get defaults that you can\n"
           "change later in the config file. (Ctrl-C aborts; `vollmilch init --mute` writes the plain template.)\n")

    # 1. image
    while True:
        p = ui.text("Image file or folder (Tab completes)", guess_image(cwd) or None, path=True)
        if not p:
            continue
        path = Path(os.path.expanduser(p))
        path = path if path.is_absolute() else cwd / path
        try:
            k = kind or detect_type(path)
            px = None
            try:
                src = _open(k, path)  # a pixel size in the file wins
            except ValueError as e:
                if "pixel size" not in str(e) and "pixel_size_um" not in str(e):
                    raise
                src = _open(k, path, 1.0)  # read the channels first; ask the size below
                px = "ask"
            break
        except (ValueError, FileNotFoundError, NotADirectoryError, KeyError) as e:
            ui.say(f"  {e}")
    ans["type"], ans["path"] = k, _rel(path, base)
    if px == "ask":
        while True:
            v = ui.text("Pixel size in µm (not in the image metadata; e.g. 0.325 for MELC)", None)
            try:
                px = float(v)
                if px > 0:
                    break
            except ValueError:
                pass
            ui.say("  a positive number, e.g. 0.5")
        ans["pixel_size_um"] = px
    chans = list(src.channel_names)
    ims = src.images
    ui.say(f"  {k}: {len(ims)} image{'s' if len(ims) != 1 else ''} ({ims[0].width} x {ims[0].height} px"
           f"{', ...' if len(ims) > 1 else ''}), {len(chans)} channels, "
           f"{ans.get('pixel_size_um', src.pixel_size_um):.4g} µm/px")
    px_um = float(ans.get("pixel_size_um", src.pixel_size_um))
    src.close()

    # 2. nuclear channel
    nuc_default = next((i for i, c in enumerate(chans) if NUCLEAR_RX.match(c)), 0)
    ans["nuclear_channel"] = chans[ui.choice("Nuclear channel (segmentation)", chans, nuc_default)]

    # 3. regions
    found = sorted({f for d in {path if path.is_dir() else path.parent, cwd / "data"} if d.is_dir()
                    for pat in (["*.geojson"] if len(ims) == 1 else ["*.geojson", "*/*.geojson"]) for f in d.glob(pat)})
    opts = ["whole images", "QuPath GeoJSON", "label mask image"]
    desc = ["analyse every image as a whole (one sample per image)",
            "annotations exported from QuPath; one sample per annotation" + (f" ({len(found)} file(s) found)" if found else ""),
            "an image of the same size; one sample per non-zero label"]
    r = ui.choice("Regions to analyse", opts, 1 if found else 0, desc)
    ans["regions"] = ["none", "geojson", "label_image"][r]
    if r == 1:
        if len(ims) > 1:
            dirs = [d for d in dict.fromkeys([path if path.is_dir() else path.parent, cwd / "data"]) if d.is_dir()]
            g = ui.text("GeoJSON per image: path with {image} for the image name; a folder or a pattern "
                        "such as data/{image}_*.geojson reads several files per image",
                        _rel(Path(guess_region_template(ims[0].name, dirs, cwd / "data")), cwd), path=True)
        elif len(found) > 1:
            g = str(found[ui.choice("GeoJSON file", [_rel(f, cwd) for f in found], 0)])
        else:
            g = ui.text("GeoJSON file (QuPath: File > Export objects as GeoJSON)", _rel(found[0], cwd) if found else None, path=True)
        gp = Path(os.path.expanduser(g))
        gp = gp if gp.is_absolute() else cwd / gp
        ans["regions_path"] = _rel(gp, base)
        from .regions import _geojson_items, _region_files

        files = _region_files(str(gp), ims[0].name)
        if files:
            try:
                names = [n for n, _ in _geojson_items(files, "name", ims[0].name)]
                where = f" in image {ims[0].name}" if len(ims) > 1 else ""
                ui.say(f"  {len(names)} region(s){where}: {', '.join(names[:12])}{' ...' if len(names) > 12 else ''}")
            except ValueError as e:
                ui.say(f"  note: {e}")
        elif len(ims) > 1:
            ui.say(f"  note: no GeoJSON for image {ims[0].name} ({str(gp).replace('{image}', ims[0].name)}); "
                   "images without one are analysed as a whole")
        else:
            ui.say(f"  note: {gp} does not exist yet; export it from QuPath before `vollmilch segment`")
    elif r == 2:
        g = ui.text("Mask image (use {image} for several images)", None, path=True)
        gp = Path(os.path.expanduser(g))
        ans["regions_path"] = _rel(gp if gp.is_absolute() else cwd / gp, base)

    # 4. segmentation
    modes = ["nuclei", "expand", "cells", "grid"]
    mdesc = ["nuclei only (cell = nucleus): nuclear markers",
             "nuclei + a 3 µm ring, like QuPath's cell expansion",
             "nuclei and whole cells from membrane markers (Cellpose-SAM)",
             "no cells: squares of n pixels, clustered into tissue niches (like CORAL); no Cellpose needed"]
    ans["mode"] = modes[ui.choice("Segmentation", modes, 1, mdesc)]
    if ans["mode"] == "grid":
        sizes = [32, 64, 128, 256]
        gi = ui.choice("Square size", [f"{s} px" for s in sizes], 1,
                       [f"{s * px_um:.3g} µm" + (" (about one or two cells)" if s * px_um < 15 else
                                                  " (a few cells)" if s * px_um < 50 else " (a neighbourhood)") for s in sizes])
        ans["grid_px"] = sizes[gi]
    others = [c for c in chans if c != ans["nuclear_channel"]]
    if ans["mode"] == "cells":
        pre = [i for i, c in enumerate(others) if MEMBRANE_RX.search(c)]
        while True:
            sel = ui.toggle("Membrane/cytoplasm channels for cell segmentation", others, pre)
            if sel:
                break
            ui.say("  mode cells needs at least one channel")
        ans["cyto_channels"] = [others[i] for i in sel]

    # 4b. which marker values: one main measure (embedding, cofactors, default everywhere) and
    # others also measured (viewer, exports). Nuclei mode: the nucleus is the cell; grid: the square
    comps = {"nuclei": ["nucleus"], "grid": ["cell"]}.get(ans["mode"], ["cell", "nucleus", "cytoplasm"])
    opts = [f"{c} {s}" for c in comps for s in ("mean", "median")]
    where = {"cell": "the whole cell, nucleus included" if ans["mode"] != "grid" else "the square",
             "nucleus": "the nucleus", "cytoplasm": "the cell minus the nucleus"}
    how = {"mean": "mean intensity", "median": "median intensity: ignores bright specks and spill-over, but is 0 "
           "in background-subtracted images unless most of the pixels are stained"}
    mi = ui.choice("Main measure (embedding, cofactors, first in the viewer and the exports)", opts, 0,
                   [f"{how[o.split()[1]]} of {where[o.split()[0]]}" for o in opts])
    ans["measure_main"] = opts[mi]
    others = [f"{c} {s}" for c in comps for s in ("mean", "median", "max", "p90")]
    others = [o for o in others if o != ans["measure_main"]]
    mc, ms = ans["measure_main"].split()
    pair = {"cell": "nucleus", "nucleus": "cell", "cytoplasm": "nucleus"}[mc]  # pre-ticked: the same stat there
    pre = [others.index(f"{pair} {ms}")] if f"{pair} {ms}" in others else []
    sel = ui.toggle("Also measure (shown in the viewer and exported)", others, pre, hint="none: only the main measure")
    ans["measure_also"] = [others[i] for i in sel]

    # 5. channels to leave out
    sel = ui.toggle("Channels to leave out of the analysis", chans, [i for i, c in enumerate(chans) if SKIP_RX.search(c)],
                    hint="e.g. Blank, Empty, autofluorescence")
    ans["exclude"] = [chans[i] for i in sel]
    if ans["nuclear_channel"] in ans["exclude"]:
        ans["exclude"].remove(ans["nuclear_channel"])
        ui.say(f"  {ans['nuclear_channel']} is the nuclear channel: kept")
    use = [c for c in chans if c not in ans["exclude"]]

    # 6. thumbnails (spot detection is not asked: rarely needed, set spots.channels by hand)
    pre = [use.index(ans["nuclear_channel"])]
    pre += [use.index(c) for c in ans.get("cyto_channels", []) if c in use][: max(0, 4 - len(pre))]
    sel = ui.toggle("Thumbnail channels (cell gallery in the report)", use, sorted(set(pre)),
                    hint="each adds ~0.5-1 kB per cell to the report")
    ans["thumbnails"] = [use[i] for i in sel]

    # 7. background subtraction (decides the cofactor rule), then cofactors: one value (suggested
    # from the pixels) or per marker via `vollmilch cofactors`
    ans["background_subtracted"] = ui.choice(
        "Background-subtracted images", ["no", "yes"], 0,
        ["raw or offset intensities: the background is a noise peak above 0 (most microscopes, IMC, CyCIF, "
         "CODEX/PhenoCycler, Vectra/qptiff)",
         "the background was set to exactly 0 before vollmilch (e.g. the standard MELC preprocessing); "
         "cofactors then come from the faintest positive values"]) == 1
    if ans["background_subtracted"] and "median" in ans["measure_main"]:
        ui.say(f"  note: {ans['measure_main']} is 0 in background-subtracted images unless over half of a cell's "
               "pixels are stained; mean is usually the better main measure there (measures.main in the config)")
    markers = [c for c in use if c != ans["nuclear_channel"]] or use
    sug = suggest_cofactor(k, path, ans.get("pixel_size_um"), markers, subtracted=ans["background_subtracted"])
    ci = ui.choice("asinh cofactor", ["one value", "per marker"], 0,
                   [f"one cofactor for all markers (suggested from this image's pixels: {sug:g})",
                    "suggested per marker by `vollmilch cofactors` after segmenting, saved to cofactors.csv "
                    "(embed and report wait for it)"])
    if ci == 0:
        while True:
            v = ui.text("Cofactor for asinh(x / cofactor). Typical: " + (
                "for background-subtracted images the faintest positive values" if ans["background_subtracted"] else
                "~5 for CyTOF/IMC counts; just above the camera offset for raw fluorescence (often a few hundred "
                "in 16-bit images)") + ". Suggested here", f"{sug:g}")
            try:
                if float(v) > 0:
                    ans["cofactor"] = int(float(v)) if float(v).is_integer() else float(v)
                    break
            except ValueError:
                pass
            ui.say("  a positive number")
    else:
        ans["cofactors_file"] = "cofactors.csv"

    # 8. samples table: used when found, else optionally written (experimental design); Harmony batch columns
    st = next((f for f in [base / "samples.csv", (path if path.is_dir() else path.parent) / "samples.csv",
                           cwd / "data" / "samples.csv"] if f.is_file()), None)
    extra = []
    if st:
        ans["samples_table"] = _rel(st, base)
        import pandas as pd

        try:
            t = pd.read_csv(st, sep=None, engine="python", dtype=str)
        except Exception as e:  # noqa: BLE001 - a broken table is reported by `vollmilch inspect`/segment
            ui.say(f"  note: could not read {st.name}: {e}")
            t = None
        extra = [c for c in (t.columns if t is not None else []) if c != "sample"]
        ui.say(f"  using {st.name}" + (f" (columns {', '.join(extra)})" if extra else ""))
    elif ui.choice("Experimental design", ["no", "yes"], 0,
                   ["no samples table (`vollmilch samples` can write one later)",
                    "samples.csv next to the config: one row per sample, your columns (e.g. condition, patient, run); "
                    "colour options in the viewer, Harmony batch keys, in every export"]) == 1:
        from .pipeline import check_sample_columns

        while True:
            try:
                cols = check_sample_columns(c for c in ui.text("Columns (comma-separated)", "condition").split(",") if c.strip())
                if cols:
                    break
                ui.say("  at least one column, e.g. condition")
            except ValueError as e:
                ui.say(f"  {e}")
        ans["design_columns"] = extra = cols
        ans["samples_table"] = "samples.csv"
    if extra:
        bopts = ["sample", *extra]
        sel = ui.toggle("Harmony batch columns (embedding; none ticked: no Harmony)", bopts, [0])
        keys = [bopts[i] for i in sel]
        ans["batch_key"] = keys[0] if len(keys) == 1 else (keys or "none")

    # write
    txt = template_text()
    txt = set_value(txt, "project", re.sub(r"\W+", "_", base.name).strip("_") or "my_project")
    txt = set_value(txt, "source.type", k, "# qptiff | png_folder | ome_tiff | ome_zarr (detected)")
    txt = set_value(txt, "source.path", ans["path"], "")
    if "pixel_size_um" in ans:
        txt = set_value(txt, "source.pixel_size_um", ans["pixel_size_um"], "# overrides file metadata")
    txt = set_value(txt, "regions.type", ans["regions"])
    if ans["regions"] == "none":
        txt = comment_out(txt, "regions.path")
    else:
        txt = set_value(txt, "regions.path", ans["regions_path"])
    if "samples_table" in ans:
        txt = set_value(txt, "samples_table", ans["samples_table"])
    txt = set_value(txt, "segmentation.mode", ans["mode"])
    if "grid_px" in ans:
        txt = set_value(txt, "segmentation.grid_px", ans["grid_px"])
    txt = set_value(txt, "segmentation.nuclear_channel", ans["nuclear_channel"])
    if ans.get("cyto_channels"):
        txt = set_value(txt, "segmentation.cyto_channels", ans["cyto_channels"])
    txt = set_value(txt, "features.exclude", ans["exclude"])
    txt = set_value(txt, "measures.main", ans["measure_main"])
    txt = set_value(txt, "measures.also", ans["measure_also"])
    txt = set_value(txt, "transform.background_subtracted", ans["background_subtracted"])
    if "cofactor" in ans:
        txt = set_value(txt, "transform.cofactor", ans["cofactor"], "# all markers; `vollmilch cofactors` suggests per-marker values")
    else:
        txt = set_value(txt, "transform.cofactors", ans["cofactors_file"],
                        "# written by `vollmilch cofactors` once every sample is segmented")
    if "batch_key" in ans:
        txt = set_value(txt, "embedding.batch_key", None if ans["batch_key"] == "none" else ans["batch_key"])
    txt = set_value(txt, "embedding.exclude", [ans["nuclear_channel"]], "# nuclear stain left out of UMAP/Leiden")
    txt = set_value(txt, "thumbnails.channels", ans["thumbnails"])
    Path(out).write_text(txt, encoding="utf-8")

    # check: the file loads and says what was answered
    cfg = load_config(out)
    s, sg = cfg["source"], cfg["segmentation"]
    got = {"type": s["type"], "nuclear_channel": sg["nuclear_channel"], "mode": sg["mode"],
           "exclude": cfg["features"]["exclude"], "thumbnails": cfg["thumbnails"]["channels"],
           "regions": cfg["regions"]["type"], "grid_px": sg["grid_px"],
           "cofactor": cfg["transform"]["cofactor"], "background_subtracted": cfg["transform"]["background_subtracted"],
           "batch_key": cfg["embedding"]["batch_key"] or "none",
           "cofactors_file": Path(cfg["transform"].get("_cofactors_file") or "").name,
           "measure_main": f"{cfg['embedding']['compartment']} {cfg['embedding']['stat']}"}
    bad = {kk: v for kk, v in got.items() if kk in ans and v != ans[kk]}
    if bad:
        raise RuntimeError(f"init wizard wrote {bad} instead of {[ans[kk] for kk in bad]}; please report this")
    ui.say(f"\nwrote {out}")
    regs = None
    try:
        from .regions import get_regions
        from .sources import open_source

        src = open_source(cfg)
        regs = get_regions(cfg, src)
        src.close()
        ui.say(f"  {len(regs)} sample(s): {', '.join(r.sample for r in regs[:12])}{' ...' if len(regs) > 12 else ''}")
    except Exception as e:  # noqa: BLE001 - a hint, not a failure: the config is written
        ui.say(f"  note: samples not found yet ({e})")
    if ans.get("design_columns"):
        from .pipeline import update_samples_table

        st = base / "samples.csv"
        update_samples_table(st, [r.sample for r in regs or []], ans["design_columns"])
        ui.say(f"wrote {st}: " + (f"{len(regs)} sample(s)" if regs else "columns only; `vollmilch samples "
                                   f"{out}` adds the samples once they are found")
               + f". Fill in {', '.join(ans['design_columns'])} before `vollmilch embed`.")
    nxt = f"vollmilch inspect {out}, then vollmilch segment {out}, then vollmilch extract {out}"
    if "cofactors_file" in ans:
        nxt += f", then vollmilch cofactors {out}"
    ui.say("  Everything else (Cellpose settings, statistics, embedding, report size, spot detection) has defaults;\n"
           f"  see the comments in {out}. Next: {nxt}")
    return ans


def suggest_cofactor(kind, path, px, markers, n_channels=8, window=1024, subtracted=False) -> float:
    """One cofactor for all markers from a central window of the first image: per channel the
    background rule of `vollmilch cofactors` (subtracted: the 1st percentile of the positive
    values), median over up to n_channels markers. 5 if nothing usable."""
    import numpy as np

    from .cofactors import p1_positive, sig2, suggest

    try:
        src = _open(kind, path, px or (1.0 if kind == "png_folder" else None))
    except Exception:  # noqa: BLE001 - a default is enough here
        return 5.0
    try:
        im = src.images[0]
        h, w = min(window, im.height), min(window, im.width)
        y0, x0 = (im.height - h) // 2, (im.width - w) // 2
        step = max(1, len(markers) // n_channels)
        vals = []
        for ch in markers[::step][:n_channels]:
            v = src.read(im.name, ch, (y0, y0 + h, x0, x0 + w)).astype(np.float64).ravel()
            c = p1_positive(v) if subtracted else suggest(v)["cofactor"]
            if np.isfinite(c) and c > 0:
                vals.append(c)
    except Exception:  # noqa: BLE001
        vals = []
    finally:
        src.close()
    return float(sig2(float(np.median(vals)))) if vals else 5.0

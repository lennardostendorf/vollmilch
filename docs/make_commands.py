"""Write docs/commands.md from vollmilch's command-line parser.

python docs/make_commands.py            (run after changing a command or option in src/vollmilch/cli.py)
tests/test_docs.py fails while docs/commands.md is out of date."""
import argparse
import sys
from pathlib import Path

PAGES = {  # command -> page that explains it
    "init": "setup.md", "inspect": "setup.md", "samples": "inputs.md#experimental-design-samplescsv",
    "segment": "segmentation.md", "extract": "features.md", "cofactors": "cofactors.md", "pixels": "pixels.md",
    "embed": "embedding.md", "report": "viewer.md", "to_qupath": "qupath.md", "to_csv": "qupath.md", "to_seurat": "exports.md#to-seurat",
    "to_spe": "exports.md#to-spatialexperiment", "to_spatialdata": "exports.md#to-spatialdata",
    "run": "../README.md#quick-start",
}

TITLES = {"setup.md": "Setup", "inputs.md": "Inputs", "segmentation.md": "Segmentation", "features.md": "Features",
          "cofactors.md": "Cofactors", "pixels.md": "Pixel clusters", "embedding.md": "Embedding", "viewer.md": "Viewer",
          "qupath.md": "Back to QuPath", "exports.md": "Exports", "../README.md": "Quick start"}


def _cell(text):
    return " ".join(str(text).split()).replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def _skip(a):  # -h and -v are on every command: named once at the top
    return a.help == argparse.SUPPRESS or isinstance(a, argparse._HelpAction) or a.dest == "verbose"


def _usage(name, sp):
    parts = [f"vollmilch {name}"]
    for a in sp._actions:
        if _skip(a):
            continue
        if not a.option_strings:
            n = a.metavar or a.dest
            parts.append({"?": f"[{n}]", "+": f"{n} ...", "*": f"[{n} ...]"}.get(a.nargs, n))
            continue
        opt = a.option_strings[-1]
        if a.nargs == 0:
            parts.append(f"[{opt}]")
        else:
            parts.append(f"[{opt} {'|'.join(a.choices) if a.choices else (a.metavar or a.dest).upper()}]")
    return " ".join(parts)


def render():
    from vollmilch.cli import build_parser

    p = build_parser()
    sub = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction))
    out = ["# Command reference", "",
           "Every command and option, generated from `vollmilch --help` by `docs/make_commands.py`. "
           "`vollmilch <command> --help` shows the same in the terminal, and `-v` / `--verbose` adds "
           "debug messages to the log of every command.", "",
           " · ".join(f"[`{n}`](#{n})" for n in sub.choices), ""]
    for name, sp in sub.choices.items():
        desc = _cell(sp.description)
        out += [f"## {name}", "", desc[0].upper() + desc[1:] + ".", ""]
        if name in PAGES:
            out += [f"More: [{TITLES[PAGES[name].split('#')[0]]}]({PAGES[name]})", ""]
        out += ["```", _usage(name, sp), "```", "", "| argument | what |", "|---|---|"]
        for a in sp._actions:
            if _skip(a):
                continue
            arg = ", ".join(a.option_strings) if a.option_strings else (a.metavar or a.dest)
            what = a.help or ""
            if a.choices and not all(c in what for c in a.choices):
                what += f"; one of {', '.join(a.choices)}"
            if a.default is not None and a.default is not False and a.option_strings and "default" not in what:
                what += f"; default {a.default}"
            out.append(f"| `{arg}` | {_cell(what).lstrip('; ')} |")
        out.append("")
    out += ["---", "", "Previous: [Output layout](output.md) · [All pages](index.md)", ""]
    return "\n".join(out)


if __name__ == "__main__":
    dest = Path(__file__).with_name("commands.md")
    dest.write_text(render(), encoding="utf-8")
    print(f"wrote {dest}", file=sys.stderr)

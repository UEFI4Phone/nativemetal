#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Writes the website and the pictures of the README into docs/, and the list of credits into the READMEs.

    python3 tools/website/build.py           writes the files; open docs/index.html to look at them
    python3 tools/website/build.py --check   writes nothing and fails when docs/ is out of date
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE), str(HERE.parent)]

import count  # noqa: E402
import drawings  # noqa: E402
import gpus as gpu_table  # noqa: E402
import pages  # noqa: E402


def build():
    gpus = gpu_table.load()
    data = count.collect(gpus)
    credits = json.loads((HERE / "credits.json").read_text(encoding="utf-8"))
    files = {
        "index.html": pages.home(gpus, data, credits),
        "progress.html": pages.progress_page(gpus, data),
        "contribute.html": pages.contribute_page(*((ROOT / name).read_text(encoding="utf-8")
                                                   for name in ("CONTRIBUTING.md", "CONTRIBUTING.zh.md"))),
        "progress.json": json.dumps(data, ensure_ascii=False, indent=1) + "\n",
        "style.css": (HERE / "style.css").read_text(encoding="utf-8"),
        "site.js": (HERE / "site.js").read_text(encoding="utf-8"),
        ".nojekyll": "",
    }
    for gpu in gpus:
        files[pages.file_of(gpu)] = pages.gpu_page(gpu, gpus, data)
    for language in ("en", "zh"):
        for theme in drawings.THEMES:
            name = "images/%%s-%s-%s.svg" % (language, theme)
            files[name % "gpus"] = drawings.gpus_picture(gpus, pages.SHORT[language], language, theme)
            files[name % "design"] = drawings.design_picture(language, theme)
            main_gpu = next(gpu["name"] for gpu in gpus if gpu["state"] == "porting")
            files[name % "progress"] = drawings.progress_picture(
                "Adreno " + main_gpu, data["gpus"][main_gpu], count.FEATURE_STATES, language, theme)
        name = {"en": "README.md", "zh": "README.zh.md"}[language]
        readme, found = re.subn(r"(<!-- credits.json -->\n).*?(\n<!-- end of credits -->)",
                                lambda m: m.group(1) + pages.readme_credits(credits, language) + m.group(2),
                                (ROOT / name).read_text(encoding="utf-8"), flags=re.S)
        if found != 1:
            raise SystemExit(name + ": no place for the credits")
        files["../" + name] = readme
    return files, data


def main():
    files, data = build()
    docs = ROOT / "docs"
    present = {p.relative_to(docs).as_posix() for p in docs.rglob("*") if p.is_file() and p.name != ".DS_Store"}
    present |= {"../README.md", "../README.zh.md"}
    if "--check" in sys.argv:
        old = [name for name, text in files.items()
               if name not in present or (docs / name).read_text(encoding="utf-8") != text]
        old += sorted(present - set(files))
        if old:
            raise SystemExit("run python3 tools/website/build.py, out of date in docs/: " + ", ".join(old))
    else:
        for name, text in files.items():
            (docs / name).parent.mkdir(parents=True, exist_ok=True)
            (docs / name).write_text(text, encoding="utf-8")
        for name in sorted(present - set(files)):
            print("not part of the website any more: docs/" + name)
    for name, features in data["gpus"].items():
        print("Adreno %s: %d of %d features" % (name, features["implemented"], features["total"]))
    print("all GPUs: %d of %d methods" % (data["methods"]["implemented"], data["methods"]["total"]))


if __name__ == "__main__":
    main()

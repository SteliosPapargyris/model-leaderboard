"""The site bundle: the page files of site/ next to the exported data/ (CLI ``bundle``).

Layout of DATA/site_build after ``export`` then ``bundle``::

    index.html  app.js  simple.js  style.css  methodology.html  favicon.svg   (copied from site/)
    data/manifest.json  data/boards/*.json  data/stations.*.json   (written by json_export.build_site)

The page loads ``data/manifest.json`` by a relative path (site/app.js), so this folder can be served
as it is. Copied: the regular top-level files of site/ that are not dot files. Never copied: site/data
(the development output), site/fixtures (synthetic data, requested by the site), any folder, any
symbolic link (the publisher refuses links, server/bin/mlb_publish.py).
"""

from __future__ import annotations

import shutil
from pathlib import Path

from mlb import config

#: Extensions of page files that are copied (every page file at the top of site/).
PAGE_SUFFIXES = (".html", ".js", ".css", ".svg", ".ico", ".png", ".txt", ".webmanifest")


def page_files(site_dir: Path) -> list[Path]:
    """Top-level page files of ``site_dir`` (regular files, no dot files, no links), sorted."""
    out = []
    for p in sorted(Path(site_dir).iterdir()):
        if p.name.startswith(".") or p.is_symlink() or not p.is_file():
            continue
        if p.suffix.lower() in PAGE_SUFFIXES:
            out.append(p)
    return out


def build_bundle(*, out_dir: Path | None = None, site_dir: Path | None = None,
                 data_dir: Path | None = None) -> Path:
    """Copy the page files into ``out_dir`` (None = DATA/site_build) beside its data/ folder; return
    out_dir. Page files no longer in site/ are removed from out_dir; data/ is left alone."""
    out = Path(out_dir or config.data_paths(data_dir).site_build)
    src = Path(site_dir or config.SITE)
    out.mkdir(parents=True, exist_ok=True)
    files = page_files(src)
    if not any(p.name == "index.html" for p in files):
        raise FileNotFoundError(f"{src} has no index.html")
    names = {p.name for p in files}
    for old in out.iterdir():
        if old.is_file() and old.suffix.lower() in PAGE_SUFFIXES and old.name not in names:
            old.unlink()
    for p in files:
        tmp = out / f".{p.name}.tmp"
        shutil.copyfile(p, tmp)
        tmp.chmod(0o644)  # readable by the web server's user, whatever the source mode
        tmp.replace(out / p.name)
    return out

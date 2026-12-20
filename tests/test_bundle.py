"""The site bundle (mlb.export.bundle): page files next to data/, never fixtures, folders or links."""

from __future__ import annotations

import os

import pytest

from mlb import config
from mlb.export import bundle


def make_site(root):
    site = root / "site"
    (site / "fixtures" / "boards").mkdir(parents=True)
    (site / "data").mkdir()
    for name, text in {"index.html": "<!doctype html>", "app.js": "1;", "style.css": "a{}",
                       "methodology.html": "<p>m</p>", ".gitkeep": "", "notes.py": "x = 1"}.items():
        (site / name).write_text(text)
    (site / "fixtures" / "manifest.json").write_text("{}")
    (site / "data" / "manifest.json").write_text("{}")
    os.symlink(site / "index.html", site / "link.html")
    return site


def test_bundle_copies_page_files_only(tmp_path):
    site = make_site(tmp_path)
    out = tmp_path / "build"
    (out / "data").mkdir(parents=True)
    (out / "data" / "manifest.json").write_text('{"real": true}')
    (out / "old.js").write_text("stale")
    got = bundle.build_bundle(out_dir=out, site_dir=site)
    assert got == out
    assert sorted(p.name for p in out.iterdir() if p.is_file()) == ["app.js", "index.html", "methodology.html",
                                                                   "style.css"]
    assert (out / "app.js").read_text() == "1;"
    assert (out / "data" / "manifest.json").read_text() == '{"real": true}'  # export output untouched
    assert not (out / "fixtures").exists() and not (out / "link.html").exists()


def test_bundle_needs_index(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "app.js").write_text("1;")
    with pytest.raises(FileNotFoundError):
        bundle.build_bundle(out_dir=tmp_path / "b", site_dir=site)


def test_real_site_page_files():
    names = [p.name for p in bundle.page_files(config.SITE)]
    assert {"index.html", "app.js", "style.css", "methodology.html"} <= set(names)
    assert not any("fixture" in n for n in names)

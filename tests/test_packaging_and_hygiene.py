"""Packaging, typing, numerical edge cases, Studio HTML quality, and schema hygiene tests for `g3vm`."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import torch

import g3vm

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_py_typed_marker_and_public_exports() -> None:
    pkg_dir = Path(g3vm.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file(), "PEP 561 py.typed marker is missing"
    assert g3vm.__all__, "__all__ must be non-empty"
    for sym in g3vm.__all__:
        assert hasattr(g3vm, sym), f"Missing exported symbol in g3vm.__all__: {sym}"


def test_numerical_edge_case_finiteness_guards() -> None:
    prem = g3vm.PREMEarthModel()
    with pytest.raises(ValueError, match="finite"):
        prem.get_prem_1d(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        prem.get_prem_1d(float("inf"))

    t = torch.tensor([3.0])
    z = torch.tensor([0.0])
    with pytest.raises(ValueError, match="non-zero"):
        g3vm.compute_tti_phase_velocities(t, t, z, z, z, z, z, ray_direction_zyx=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="finite"):
        g3vm.compute_tti_phase_velocities(t, t, z, z, z, z, z, ray_direction_zyx=(float("nan"), 0.0, 1.0))

    empty_r = g3vm.build_kelvin_mandel_so6_rotor(torch.empty((0, 3, 3)))
    assert empty_r.shape == (0, 6, 6)


def test_studio_html_quality_and_zero_cdn() -> None:
    for rel in ("g3vm/static/index.html", "studio/g3vm_portable_studio.html"):
        html_path = REPO_ROOT / rel
        assert html_path.is_file(), f"Missing {rel}"
        html = html_path.read_text(encoding="utf-8")
        assert "devicePixelRatio" in html, f"{rel} missing High-DPI devicePixelRatio scaling"
        assert "@media" in html, f"{rel} missing responsive @media CSS"
        assert "pointerdown" in html, f"{rel} missing Pointer Events touch/mouse controls"
        assert "keydown" in html, f"{rel} missing keyboard shortcuts"
        assert not re.search(r"https?://(?:cdn|unpkg|cdnjs|fonts\.googleapis)", html), f"{rel} contains external CDN"
        assert "webgl" not in html.lower(), f"{rel} uses HTML5 2D Canvas and must not claim WebGL"


def test_results_json_schema_and_zero_leaks() -> None:
    leak_re = re.compile(r"(?:[A-Za-z]:[/\\]Users[/\\]|/home/sneed|stealth)", re.IGNORECASE)
    for json_path in sorted((REPO_ROOT / "results").glob("*.json")):
        raw = json_path.read_text(encoding="utf-8")
        assert not leak_re.search(raw), f"Found forbidden path/prose leak in {json_path.name}"
        data = json.loads(raw)
        assert isinstance(data, dict) and data

    for doc_rel in ("README.md", "docs/ARCHITECTURE.md", "docs/REFEREE_AUDIT_RESPONSE.md"):
        text = (REPO_ROOT / doc_rel).read_text(encoding="utf-8")
        assert not leak_re.search(text), f"Leak found in {doc_rel}"
        assert "webgl" not in text.lower(), f"False WebGL claim in {doc_rel}"

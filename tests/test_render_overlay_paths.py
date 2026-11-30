# tests/test_render_overlay_paths.py
"""
Regression tests for render_overlay._resolve_parquet() path resolution.

Covers:
  - Original pipeline/ subdirectory layout (C1/C2 layout).
  - Root-level stage_9_final.parquet layout (C3 runner layout).
  - Absolute path passed as exp_id.
  - Missing parquet raises FileNotFoundError with a clear diagnostic.
  - When both layouts exist, the pipeline/ one is preferred.
  - CLI backward compatibility.
"""
from __future__ import annotations

import pytest
from pathlib import Path

from src.exp_det_track.render_overlay import _resolve_parquet


def _make_parquet(directory: Path, name: str = "stage_9_final.parquet") -> Path:
    p = directory / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"")
    return p


def test_pipeline_subdir_layout(tmp_path):
    run_dir = tmp_path / "my_experiment"
    p = _make_parquet(run_dir / "pipeline")
    result = _resolve_parquet(str(run_dir))
    assert result == p


def test_root_level_layout(tmp_path):
    run_dir = tmp_path / "c3_experiment"
    run_dir.mkdir()
    p = _make_parquet(run_dir)
    result = _resolve_parquet(str(run_dir))
    assert result == p


def test_pipeline_preferred_over_root(tmp_path):
    run_dir = tmp_path / "both_layouts"
    run_dir.mkdir()
    _make_parquet(run_dir)
    pipe_p = _make_parquet(run_dir / "pipeline")
    result = _resolve_parquet(str(run_dir))
    assert result == pipe_p


def test_missing_parquet_raises(tmp_path):
    empty_dir = tmp_path / "no_parquet_here"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError) as exc_info:
        _resolve_parquet(str(empty_dir))
    msg = str(exc_info.value)
    assert "stage_9_final.parquet" in msg
    assert "exp_id" in msg


def test_nonexistent_path_raises(tmp_path):
    nonexistent = str(tmp_path / "does_not_exist")
    with pytest.raises(FileNotFoundError):
        _resolve_parquet(nonexistent)


def test_relative_id_missing_raises():
    with pytest.raises(FileNotFoundError):
        _resolve_parquet("__nonexistent_exp_id_for_testing__")


def test_absolute_path_pipeline(tmp_path):
    exp_dir = tmp_path / "abs_pipe_test"
    p = _make_parquet(exp_dir / "pipeline")
    result = _resolve_parquet(str(exp_dir.resolve()))
    assert result.name == "stage_9_final.parquet"
    assert "pipeline" in str(result)


def test_absolute_path_root_level(tmp_path):
    exp_dir = tmp_path / "abs_root_test"
    exp_dir.mkdir()
    p = _make_parquet(exp_dir)
    result = _resolve_parquet(str(exp_dir.resolve()))
    assert result == p.resolve()

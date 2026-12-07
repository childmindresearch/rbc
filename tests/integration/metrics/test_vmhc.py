"""Integration tests for VMHC on synthetic 4D data with known answers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import nibabel as nib
import numpy as np
import pytest

from rbc.core.metrics.vmhc import compute_vmhc

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# Odd x size, so there is a midline slice as on the symmetric template grid.
_SHAPE = (9, 8, 7)
_MIDLINE = _SHAPE[0] // 2
_NVOLS = 200
# 2 mm, radiological x, origin on the midline voxel.
_AFFINE = np.diag([-2.0, 2.0, 2.0, 1.0])
_AFFINE[0, 3] = 2.0 * _MIDLINE


def _noise() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.standard_normal((*_SHAPE, _NVOLS)).astype(np.float32)


def _mask() -> np.ndarray:
    """Left-right symmetric mask leaving a one-voxel border outside."""
    mask = np.zeros(_SHAPE, dtype=np.uint8)
    mask[1:-1, 1:-1, 1:-1] = 1
    return mask


def _save(path: Path, data: np.ndarray) -> Path:
    img = nib.nifti1.Nifti1Image(data, affine=_AFFINE)
    img.to_filename(path)
    return path


@pytest.fixture
def run_vmhc(tmp_path: Path) -> Callable[[np.ndarray], np.ndarray]:
    """Return a function computing the VMHC map of a 4D array."""

    def run(data: np.ndarray) -> np.ndarray:
        result = compute_vmhc(
            _save(tmp_path / "bold.nii.gz", data),
            _save(tmp_path / "mask.nii.gz", _mask()),
        )
        img = nib.nifti1.load(result)
        assert img.shape == _SHAPE
        np.testing.assert_allclose(img.affine, _AFFINE)
        vmhc = img.get_fdata()
        assert np.all(vmhc[_mask() == 0] == 0)
        return vmhc

    return run


def _off_midline() -> np.ndarray:
    """In-mask voxels that are not their own mirror."""
    keep = _mask() > 0
    keep[_MIDLINE] = False
    return keep


@pytest.mark.slow
def test_mirror_symmetric_data(
    run_vmhc: Callable[[np.ndarray], np.ndarray],
) -> None:
    """Data equal to its mirror correlates at 1."""
    data = _noise()
    vmhc = run_vmhc((data + data[::-1]) / 2)
    np.testing.assert_allclose(vmhc[_mask() > 0], 1.0, atol=1e-4)


@pytest.mark.slow
def test_antisymmetric_data(
    run_vmhc: Callable[[np.ndarray], np.ndarray],
) -> None:
    """Data equal to its negated mirror correlates at -1."""
    data = _noise()
    vmhc = run_vmhc((data - data[::-1]) / 2)
    np.testing.assert_allclose(vmhc[_off_midline()], -1.0, atol=1e-4)


@pytest.mark.slow
def test_independent_noise(
    run_vmhc: Callable[[np.ndarray], np.ndarray],
) -> None:
    """Independent hemispheres correlate near 0."""
    values = np.abs(run_vmhc(_noise())[_off_midline()])
    assert values.mean() < 0.1
    assert values.max() < 0.4

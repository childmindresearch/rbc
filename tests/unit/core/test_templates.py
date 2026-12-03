"""Tests for bundled symmetric MNI152 templates."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest

from rbc_resources import SYMMETRIC_TEMPLATES


@pytest.mark.parametrize("name", ["brain_2mm", "brain_mask_2mm"])
def test_2mm_grid_mirror_symmetric(name: str) -> None:
    """91 x-voxels, origin at index 45, grid mirror-symmetric about midline."""
    img = nib.nifti1.load(getattr(SYMMETRIC_TEMPLATES, name))
    assert img.shape[0] == 91

    # World x=0 maps to voxel index 45; voxel axis x is aligned with world x.
    inv = np.linalg.inv(img.affine)
    np.testing.assert_allclose(inv[0] @ [0, 0, 0, 1], 45)
    np.testing.assert_allclose(img.affine[0, 1:3], 0)
    np.testing.assert_allclose(img.affine[1:3, 0], 0)


def test_2mm_mask_shares_grid_with_brain() -> None:
    """Mask and brain have identical shape and affine."""
    brain = nib.nifti1.load(SYMMETRIC_TEMPLATES.brain_2mm)
    mask = nib.nifti1.load(SYMMETRIC_TEMPLATES.brain_mask_2mm)
    assert brain.shape == mask.shape
    np.testing.assert_allclose(brain.affine, mask.affine)

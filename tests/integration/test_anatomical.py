"""Integration tests for AFNI methods used across modalities."""

from __future__ import annotations

from typing import TYPE_CHECKING

import nibabel as nib
import numpy as np
import pytest

from rbc.core import anatomical
from rbc_resources import SYMMETRIC_TEMPLATES

if TYPE_CHECKING:
    from conftest import TestSubjectData


@pytest.mark.slow
def test_brain_extraction(test_subject: TestSubjectData) -> None:
    """Test brain extraction."""
    ants_bet_output = anatomical.ants_brain_extraction(in_file=test_subject.t1w)
    # Test extracted brain image exists
    assert ants_bet_output.brain.exists()
    # Test brain mask exists
    assert ants_bet_output.brain_mask.exists()


@pytest.mark.slow
def test_tissue_segmentation(test_subject: TestSubjectData) -> None:
    """Test tissue segmentation."""
    segmentation = anatomical.fsl_segmentation(in_file=test_subject.t1w)
    tissue_mask = anatomical.fsl_tissue_masks(fast_result=segmentation)
    assert tissue_mask.csf.exists()
    assert tissue_mask.gm.exists()
    assert tissue_mask.wm.exists()


@pytest.mark.slow
def test_registration(test_subject: TestSubjectData) -> None:
    """Test anatomical registration."""
    reg_outputs = anatomical.ants_registration(in_file=test_subject.t1w)
    assert reg_outputs.brain.exists()
    assert reg_outputs.anat_to_template.exists()
    assert reg_outputs.template_to_anat.exists()


@pytest.mark.slow
def test_symmetric_registration(test_subject: TestSubjectData) -> None:
    """Test registration to the symmetric template lands on its grid."""
    template = SYMMETRIC_TEMPLATES.brain_1mm
    reg_outputs = anatomical.ants_registration(
        in_file=test_subject.t1w, registration_template=template
    )
    assert reg_outputs.anat_to_template.exists()
    assert reg_outputs.template_to_anat.exists()

    out_img = nib.Nifti1Image.from_filename(reg_outputs.brain)
    tpl_img = nib.Nifti1Image.from_filename(template)
    assert out_img.shape == tpl_img.shape
    np.testing.assert_allclose(out_img.affine, tpl_img.affine)

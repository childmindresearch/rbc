"""Tests for resampling BOLD to template."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import nibabel as nib
import numpy as np
import pytest
from niwrap import afni
from scipy.ndimage import binary_erosion

from rbc.core.anatomical import ants_brain_extraction, ants_registration
from rbc.core.common import deoblique_and_reorient
from rbc.core.functional import (
    bold_masking,
    coregister_bold_to_t1w,
    extract_motion_reference,
    fsl_motion_correction,
    resample_bold_to_template,
    slice_timing_correction,
)
from rbc.core.niwrap import generate_exec_folder
from rbc.workflows.functional import _warp_mask_to_template
from rbc_resources import REGISTRATION_TEMPLATES, SYMMETRIC_TEMPLATES

if TYPE_CHECKING:
    from pathlib import Path

    from conftest import TestSubjectData


def _create_synthetic_wm(t1w: Path) -> Path:
    """Create synthetic WM mask from T1w for testing.

    - Brain mask: AFNI 3dAutomask
    - WM mask: inner core of brain mask (eroded by 3 voxels)
    """
    out_dir = generate_exec_folder("synthetic_wm")

    automask = afni.v_3d_automask(
        in_file=t1w,
        prefix="t1w_brain_mask.nii.gz",
    )

    mask_img = nib.nifti1.load(automask.mask_file)
    mask_data = mask_img.get_fdata() > 0

    wm_file = out_dir / "wm_bbr_mask.nii.gz"
    nib.nifti1.Nifti1Image(
        binary_erosion(mask_data, iterations=3).astype(np.uint8),
        mask_img.affine,
        mask_img.header,
    ).to_filename(str(wm_file))

    return wm_file


def _create_identity_affine() -> Path:
    """Create an ITK-format identity affine transform for testing."""
    out_dir = generate_exec_folder("synthetic_transform")
    mat_file = out_dir / "identity_affine.txt"

    mat_file.write_text(
        "#Insight Transform File V1.0\n"
        "#Transform 0\n"
        "Transform: MatrixOffsetTransformBase_double_3_3\n"
        "Parameters: 1 0 0 0 1 0 0 0 1 0 0 0\n"
        "FixedParameters: 0 0 0\n"
    )

    return mat_file


class _PreparedBold(NamedTuple):
    """Inputs to single-step resampling, apart from the anat-to-template warp."""

    stc: Path
    motion_mat_dir: Path
    bold_to_anat: Path
    bold_ref: Path


def _prepare_bold(test_subject: TestSubjectData) -> _PreparedBold:
    """Run the steps preceding resampling on a truncated BOLD."""
    reoriented = deoblique_and_reorient(in_file=test_subject.bold)
    truncated = afni.v_3dcalc(
        dataset_a=afni.v_3dcalc_dataset_a_file(
            file=reoriented.out_file, selectors_="[0..49]"
        ),
        expression="a",
        prefix="test_bold.nii.gz",
    )
    assert truncated.output_file is not None

    bold_ref = extract_motion_reference(in_file=truncated.output_file)
    mc = fsl_motion_correction(in_file=truncated.output_file, ref_file=bold_ref)
    stc = slice_timing_correction(in_file=truncated.output_file)
    masking = bold_masking(
        bold_ref=bold_ref,
        template_mask=REGISTRATION_TEMPLATES.brain_mask_2mm,
        template_ref=REGISTRATION_TEMPLATES.bold_ref,
    )
    bbr = coregister_bold_to_t1w(
        in_file=masking.skull_stripped_bold,
        reference=test_subject.t1w,
        wm_seg=_create_synthetic_wm(test_subject.t1w),
    )
    return _PreparedBold(
        stc=stc,
        motion_mat_dir=mc.mat_dir,
        bold_to_anat=bbr.out_matrix_file,
        bold_ref=masking.skull_stripped_bold,
    )


@pytest.mark.slow
def test_resample_bold_to_template(test_subject: TestSubjectData) -> None:
    """Test single-step resampling of STC BOLD to template space."""
    template_mni = REGISTRATION_TEMPLATES.brain_2mm
    anat_to_template = _create_identity_affine()

    bold = _prepare_bold(test_subject)
    template_bold = resample_bold_to_template(
        stc_bold=bold.stc,
        motion_mat_dir=bold.motion_mat_dir,
        bold_to_anat=bold.bold_to_anat,
        anat_to_template=anat_to_template,
        bold_ref=bold.bold_ref,
        template=template_mni,
        t1w_brain=test_subject.t1w,
    )
    assert template_bold.exists()

    out_img = nib.nifti1.load(template_bold)
    in_img = nib.nifti1.load(bold.stc)
    template_img = nib.nifti1.load(template_mni)

    out_voxel_size = out_img.header.get_zooms()[:3]
    in_voxel_size = in_img.header.get_zooms()[:3]
    template_voxel_size = template_img.header.get_zooms()[:3]

    # Check that voxel sizes differ between input and output
    assert in_voxel_size != out_voxel_size
    # Check that output voxel size matches template voxel size
    assert out_voxel_size == template_voxel_size
    # Check that TR is preserved from the source BOLD (not overwritten by the
    # template's pixdim[4])
    assert out_img.header.get_zooms()[3] == in_img.header.get_zooms()[3]


@pytest.mark.slow
def test_symmetric_registration_and_resampling(
    test_subject: TestSubjectData,
) -> None:
    """BOLD and mask land on the symmetric 2 mm grid via a real symmetric warp."""
    template = SYMMETRIC_TEMPLATES.brain_2mm
    extraction = ants_brain_extraction(in_file=test_subject.t1w)
    anat_to_symtemplate = ants_registration(
        in_file=extraction.brain,
        registration_template=SYMMETRIC_TEMPLATES.brain_1mm,
    ).anat_to_template
    bold = _prepare_bold(test_subject)

    sym_bold = resample_bold_to_template(
        stc_bold=bold.stc,
        motion_mat_dir=bold.motion_mat_dir,
        bold_to_anat=bold.bold_to_anat,
        anat_to_template=anat_to_symtemplate,
        bold_ref=bold.bold_ref,
        template=template,
        t1w_brain=test_subject.t1w,
    )
    sym_mask = _warp_mask_to_template(
        extraction.brain_mask, template, anat_to_symtemplate
    )

    template_img = nib.nifti1.load(template)
    bold_img = nib.nifti1.load(sym_bold)
    mask_img = nib.nifti1.load(sym_mask)
    in_img = nib.nifti1.load(bold.stc)

    assert bold_img.shape == (*template_img.shape, in_img.shape[3])
    np.testing.assert_allclose(bold_img.affine, template_img.affine)
    assert bold_img.header.get_zooms()[:3] == template_img.header.get_zooms()[:3]
    assert bold_img.header.get_zooms()[3] == in_img.header.get_zooms()[3]

    assert mask_img.shape == template_img.shape
    np.testing.assert_allclose(mask_img.affine, template_img.affine)

    # A grid match alone would pass for an empty or badly misaligned image.
    mask = np.asarray(mask_img.dataobj) > 0
    template_brain = np.asarray(template_img.dataobj) > 0
    dice = 2 * (mask & template_brain).sum() / (mask.sum() + template_brain.sum())
    assert dice > 0.7
    assert np.any(np.asarray(bold_img.dataobj)[mask])

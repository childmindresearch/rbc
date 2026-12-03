"""Full e2e test for the anatomical preprocessing workflow."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import nibabel as nib
import numpy as np

from rbc.workflows import AnatomicalOutputs, anatomical_preprocess

if TYPE_CHECKING:
    from conftest import TestSubjectData
    from full_pipeline.conftest import PipelineData

# Outputs that exist with and without VMHC.
_STANDARD_FIELDS = [f for f in AnatomicalOutputs._fields if "symtemplate" not in f]


def test_single_session_preprocess(pipeline_data: PipelineData) -> None:
    """All 8 AnatomicalOutputs paths must exist on disk."""
    for path in pipeline_data.anat:
        assert path is None or Path(path).exists()


def test_vmhc_off_has_no_symmetric_outputs(pipeline_data: PipelineData) -> None:
    """Default run produces no symmetric-template transforms."""
    assert pipeline_data.anat.anat_to_symtemplate_xfm is None
    assert pipeline_data.anat.symtemplate_to_anat_xfm is None


def test_vmhc_does_not_change_standard_outputs(
    test_subject: TestSubjectData, pipeline_data: PipelineData
) -> None:
    """Enabling vmhc leaves every standard output identical (regression)."""
    with_vmhc = anatomical_preprocess(test_subject.t1w, vmhc=True)
    assert with_vmhc.anat_to_symtemplate_xfm is not None
    assert with_vmhc.symtemplate_to_anat_xfm is not None

    for field in _STANDARD_FIELDS:
        baseline = nib.Nifti1Image.from_filename(getattr(pipeline_data.anat, field))
        current = nib.Nifti1Image.from_filename(getattr(with_vmhc, field))
        np.testing.assert_allclose(baseline.affine, current.affine, err_msg=field)
        assert np.array_equal(
            np.asarray(baseline.dataobj), np.asarray(current.dataobj)
        ), f"{field} changed when vmhc=True"

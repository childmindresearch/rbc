"""Full e2e test for the functional preprocessing workflow."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import nibabel as nib
import numpy as np
import pytest

from rbc.metadata import FunctionalMetadata
from rbc.workflows import anatomical_preprocess, functional_preprocess
from rbc_resources import SYMMETRIC_TEMPLATES

if TYPE_CHECKING:
    import niwrap
    from conftest import TestSubjectData
    from full_pipeline.conftest import PipelineData


def test_single_session_preprocess(pipeline_data: PipelineData) -> None:
    """All non-None FunctionalOutputs paths must exist on disk."""
    for output in pipeline_data.func:
        paths = output.values() if isinstance(output, dict) else [output]
        for path in paths:
            if path is not None:
                assert Path(path).exists()


def test_single_session_preprocess_vmhc(
    test_subject: TestSubjectData,
    niwrap_runner: niwrap.Runner,  # noqa: ARG001 — ensures runner is configured
) -> None:
    """Symmetric-space outputs lie on the symmetric 2 mm grid."""
    anat = anatomical_preprocess(test_subject.t1w, vmhc=True)
    assert anat.anat_to_symtemplate_xfm is not None
    metadata = FunctionalMetadata.load(test_subject.bold)
    func = functional_preprocess(
        in_bold=test_subject.bold,
        t1w_brain=anat.brain,
        wm_bbr_mask=anat.wm_bbr_mask,
        brain_mask=anat.brain_mask,
        csf_mask=anat.csf_mask,
        wm_mask=anat.wm_mask,
        anat_to_template=anat.anat_to_template_xfm,
        metadata=metadata,
        anat_to_symtemplate=anat.anat_to_symtemplate_xfm,
    )
    assert func.sym_cleaned_bold is not None
    assert func.sym_brain_mask is not None

    template = nib.nifti1.load(SYMMETRIC_TEMPLATES.brain_2mm)
    mask = nib.nifti1.load(func.sym_brain_mask)
    assert mask.shape == template.shape
    np.testing.assert_allclose(mask.affine, template.affine)
    for path in func.sym_cleaned_bold.values():
        bold = nib.nifti1.load(path)
        assert bold.shape[:3] == template.shape
        np.testing.assert_allclose(bold.affine, template.affine)
        assert bold.header.get_zooms()[3] == pytest.approx(metadata.tr)

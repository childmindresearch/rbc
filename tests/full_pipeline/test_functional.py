"""Full e2e test for the functional preprocessing workflow."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import nibabel as nib
import numpy as np
import pytest

from rbc.metadata import FunctionalMetadata
from rbc.workflows import FunctionalOutputs, anatomical_preprocess
from rbc_resources import SYMMETRIC_TEMPLATES

if TYPE_CHECKING:
    from collections.abc import Callable

    from conftest import TestSubjectData
    from full_pipeline.conftest import PipelineData

# Outputs that exist with and without VMHC.
_STANDARD_FIELDS = [f for f in FunctionalOutputs._fields if not f.startswith("sym_")]


def _assert_same(baseline: object, current: object, label: str) -> None:
    """Assert two workflow outputs have identical content."""
    if baseline is None:
        assert current is None, label
    elif isinstance(baseline, dict):
        assert isinstance(current, dict), label
        assert baseline.keys() == current.keys(), label
        for key, value in baseline.items():
            _assert_same(value, current[key], f"{label}[{key}]")
    else:
        old, new = Path(str(baseline)), Path(str(current))
        if old.is_dir():
            names = sorted(p.name for p in old.iterdir())
            assert names == sorted(p.name for p in new.iterdir()), label
            for name in names:
                _assert_same(old / name, new / name, f"{label}/{name}")
        elif old.name.endswith((".nii", ".nii.gz")):
            old_img = nib.nifti1.load(old)
            new_img = nib.nifti1.load(new)
            np.testing.assert_allclose(old_img.affine, new_img.affine, err_msg=label)
            assert np.array_equal(
                np.asarray(old_img.dataobj), np.asarray(new_img.dataobj)
            ), f"{label} changed when vmhc is enabled"
        else:
            # Skip comment lines: tools may record paths or timestamps there.
            old_lines, new_lines = (
                [ln for ln in p.read_text().splitlines() if not ln.startswith("#")]
                for p in (old, new)
            )
            assert old_lines == new_lines, f"{label} changed when vmhc is enabled"


@pytest.fixture(scope="module")
def vmhc_func(
    test_subject: TestSubjectData,
    pipeline_data: PipelineData,
    run_functional: Callable[..., FunctionalOutputs],
) -> FunctionalOutputs:
    """Functional run with VMHC, otherwise same inputs as ``pipeline_data``."""
    sym_xfm = anatomical_preprocess(test_subject.t1w, vmhc=True).anat_to_symtemplate_xfm
    assert sym_xfm is not None
    return run_functional(pipeline_data.anat, anat_to_symtemplate=sym_xfm)


def test_single_session_preprocess(pipeline_data: PipelineData) -> None:
    """All non-None FunctionalOutputs paths must exist on disk."""
    for output in pipeline_data.func:
        paths = output.values() if isinstance(output, dict) else [output]
        for path in paths:
            if path is not None:
                assert Path(path).exists()


def test_vmhc_off_has_no_symmetric_outputs(pipeline_data: PipelineData) -> None:
    """Default run produces no symmetric-space outputs."""
    assert pipeline_data.func.sym_cleaned_bold is None
    assert pipeline_data.func.sym_brain_mask is None


def test_vmhc_does_not_change_standard_outputs(
    pipeline_data: PipelineData, vmhc_func: FunctionalOutputs
) -> None:
    """Enabling vmhc leaves every standard output identical (regression)."""
    for field in _STANDARD_FIELDS:
        _assert_same(
            getattr(pipeline_data.func, field), getattr(vmhc_func, field), field
        )


def test_vmhc_outputs_on_symmetric_grid(
    test_subject: TestSubjectData, vmhc_func: FunctionalOutputs
) -> None:
    """Symmetric-space outputs lie on the symmetric 2 mm grid."""
    assert vmhc_func.sym_cleaned_bold is not None
    assert vmhc_func.sym_brain_mask is not None
    tr = FunctionalMetadata.load(test_subject.bold).tr

    template = nib.nifti1.load(SYMMETRIC_TEMPLATES.brain_2mm)
    mask = nib.nifti1.load(vmhc_func.sym_brain_mask)
    assert mask.shape == template.shape
    np.testing.assert_allclose(mask.affine, template.affine)
    for path in vmhc_func.sym_cleaned_bold.values():
        bold = nib.nifti1.load(path)
        assert bold.shape[:3] == template.shape
        np.testing.assert_allclose(bold.affine, template.affine)
        assert bold.header.get_zooms()[3] == pytest.approx(tr)

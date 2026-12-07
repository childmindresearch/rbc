"""Full e2e test for the derivative metrics workflow."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import nibabel as nib
import numpy as np

from rbc.workflows import metrics_pipeline
from rbc_resources import get_atlas

if TYPE_CHECKING:
    from full_pipeline.conftest import PipelineData

    from rbc.workflows import FunctionalOutputs, MetricsOutputs

_REGRESSOR = "36-parameter"  # default regressor


def _to_dict(obj: object) -> dict | str | None:
    """Convert workflow NamedTuple object to dict recursively."""
    if hasattr(obj, "_asdict"):
        return {k: _to_dict(v) for k, v in obj._asdict().items()}
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    return str(obj) if obj is not None else None


def _run_metrics(pipeline_data: PipelineData, **kwargs: object) -> MetricsOutputs:
    regressed_bold = pipeline_data.func.regressed_bold[_REGRESSOR]
    tr = float(nib.nifti1.load(regressed_bold).header["pixdim"][4])
    return metrics_pipeline(
        regressed_bold=regressed_bold,
        cleaned_bold=pipeline_data.func.cleaned_bold[_REGRESSOR],
        template_brain_mask=pipeline_data.template_brain_mask,
        tr=tr,
        atlas_files={"schaefer_200": get_atlas("schaefer_200")},
        **kwargs,  # type: ignore[arg-type]
    )


def test_single_session_metrics(
    pipeline_data: PipelineData,
    manifest: dict[str, object],
) -> None:
    """All 11 default MetricsOutputs paths must exist on disk."""
    result = _run_metrics(pipeline_data)
    assert result.vmhc is None
    for output in result:
        if output is None:  # optional outputs, e.g. VMHC when disabled
            continue
        paths = output.values() if isinstance(output, dict) else [output]
        for path in paths:
            assert Path(path).exists()

    manifest["metrics"] = _to_dict(result)


def test_vmhc_metrics(
    pipeline_data: PipelineData, vmhc_func: FunctionalOutputs
) -> None:
    """VMHC is a valid correlation map and leaves other metrics unchanged."""
    assert vmhc_func.sym_cleaned_bold is not None
    assert vmhc_func.sym_brain_mask is not None

    baseline = _run_metrics(pipeline_data)
    result = _run_metrics(
        pipeline_data,
        vmhc=True,
        sym_cleaned_bold=vmhc_func.sym_cleaned_bold[_REGRESSOR],
        sym_brain_mask=vmhc_func.sym_brain_mask,
    )

    assert result.vmhc is not None
    mask = nib.nifti1.load(vmhc_func.sym_brain_mask)
    vmhc = nib.nifti1.load(result.vmhc)
    assert vmhc.shape == mask.shape
    np.testing.assert_allclose(vmhc.affine, mask.affine)
    values = vmhc.get_fdata()
    assert np.all(np.abs(values) <= 1 + 1e-6)
    assert np.any(values != 0)

    for field in ("alff_zscored", "falff_zscored", "reho_zscored"):
        np.testing.assert_array_equal(
            nib.nifti1.load(getattr(result, field)).get_fdata(),
            nib.nifti1.load(getattr(baseline, field)).get_fdata(),
            err_msg=field,
        )

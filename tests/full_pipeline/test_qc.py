"""Full e2e test for the QC metrics workflow."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from rbc.core.qc.xcp import XCPQCMetrics
from rbc.workflows import qc_pipeline

if TYPE_CHECKING:
    from conftest import TestSubjectData
    from full_pipeline.conftest import PipelineData

    from rbc.workflows.functional import FunctionalOutputs


def test_single_session_qc(
    pipeline_data: PipelineData,
    test_subject: TestSubjectData,
    manifest: dict[str, object],
) -> None:
    """QC pipeline returns metrics, a TSV file, and a pass/fail flag."""
    result = qc_pipeline(
        template_bold=pipeline_data.func.template_bold,
        cleaned_bold=pipeline_data.func.cleaned_bold,
        motion_params=pipeline_data.func.motion_params,
        rms_rel=pipeline_data.func.rms_rel,
        bold_mask=pipeline_data.func.bold_mask,
        brain_mask=pipeline_data.anat.brain_mask,
        bold_to_anat_matrix=pipeline_data.func.bold_to_anat_matrix,
        template_brain_mask=pipeline_data.template_brain_mask,
        sub=test_subject.subject_id,
        ses="001",
        task="balloonanalogrisktask",
        run=1,
    )
    assert all(isinstance(v, XCPQCMetrics) for v in result.metrics.values())
    assert all(path.exists() for path in result.qc_file.values())
    assert isinstance(result.passed, bool)

    manifest["qc"] = {
        regressor: {
            "qc_file": str(result.qc_file[regressor]),
            "passed": result.passed,
            "metrics": result.metrics[regressor]._asdict(),
        }
        for regressor in result.metrics
    }


def test_single_session_qc_vmhc(
    pipeline_data: PipelineData,
    vmhc_func: FunctionalOutputs,
    test_subject: TestSubjectData,
) -> None:
    """A symmetric brain mask adds a normalization TSV."""
    assert vmhc_func.sym_brain_mask is not None
    result = qc_pipeline(
        template_bold=vmhc_func.template_bold,
        cleaned_bold=vmhc_func.cleaned_bold,
        motion_params=vmhc_func.motion_params,
        rms_rel=vmhc_func.rms_rel,
        bold_mask=vmhc_func.bold_mask,
        brain_mask=pipeline_data.anat.brain_mask,
        bold_to_anat_matrix=vmhc_func.bold_to_anat_matrix,
        template_brain_mask=pipeline_data.template_brain_mask,
        sub=test_subject.subject_id,
        ses="001",
        task="balloonanalogrisktask",
        run=1,
        sym_brain_mask=vmhc_func.sym_brain_mask,
    )
    assert result.sym_qc_file is not None
    table = pl.read_csv(result.sym_qc_file, separator="\t")
    assert table["normCrossCorr"][0] >= 0.8

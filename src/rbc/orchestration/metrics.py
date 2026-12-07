"""Orchestration for the cross-sectional metrics workflow."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import nibabel as nib
import polars as pl
from tqdm import tqdm

from rbc.bids import SUB_SES_QUERY, Datatype, TemplateSpace, load_table
from rbc.bids.metrics import export_metrics, resolve_metrics
from rbc.bids.session import discover_derivative_runs
from rbc.context import RunContext
from rbc.orchestration import Filters, RunnerConfig, init_runner
from rbc.workflows.metrics import single_session_metrics

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from rbc.bids import Bids
    from rbc.bids.metrics import MetricsInputs
    from rbc.workflows.functional import FunctionalOutputs
    from rbc.workflows.metrics import MetricsOutputs

_logger = logging.getLogger(__name__)


def _read_header_tr(nifti_path: Path) -> float:
    """Read TR from a NIfTI header, raising on missing/zero values."""
    hdr = nib.nifti1.load(nifti_path).header
    tr = float(hdr["pixdim"][4])  # type: ignore[index]
    if tr <= 0:
        msg = (
            f"NIfTI header TR is {tr} for {nifti_path}. Pass --tr to specify manually."
        )
        raise ValueError(msg)
    _logger.info("TR: %.4f s (from NIfTI header)", tr)
    return tr


def process_run(
    mni: Bids,
    *,
    func_outputs: FunctionalOutputs,
    tr: float,
    regressor: str,
    atlas_files: Mapping[str, Path],
    fwhm: float,
) -> MetricsOutputs:
    """Run metrics for a single regressor on a single BOLD run.

    Used by ``orchestration.all`` to process in-memory functional outputs.

    Args:
        mni: MNI-space Bids builder for this run.
        func_outputs: Functional outputs (in-memory from ``all`` pipeline).
        tr: Repetition time in seconds.
        regressor: Regressor name.
        atlas_files: Mapping of atlas labels to resolved NIfTI file paths.
        fwhm: Smoothing kernel FWHM in mm.

    Returns:
        Metrics outputs for this run/regressor.
    """
    outputs = single_session_metrics(
        regressed_bold=func_outputs.regressed_bold[regressor],
        cleaned_bold=func_outputs.cleaned_bold[regressor],
        template_brain_mask=func_outputs.template_brain_mask,
        tr=tr,
        atlas_files=atlas_files,
        fwhm=fwhm,
    )
    export_metrics(mni, outputs, regressor=regressor, atlases=list(atlas_files))
    return outputs


def _resolve_sessions(
    df: pl.DataFrame,
    full_df: pl.DataFrame,
    *,
    output_dir: Path,
    regressors: Sequence[str],
    vmhc: bool,
) -> list[tuple[RunContext, list[tuple[Bids, str, MetricsInputs]]]]:
    """Resolve every input up front, failing before any processing.

    Args:
        df: Filtered table of the BOLD derivatives to process.
        full_df: Table of all derivatives, to resolve inputs from.
        output_dir: Directory containing functional derivatives.
        regressors: Regressor names.
        vmhc: Also require the symmetric-template BOLD and brain mask.

    Returns:
        Per session, its context and the ``(mni_q, regressor, inputs)`` of
        each metrics run.

    Raises:
        FileNotFoundError: Lists every missing derivative.
    """
    sessions = []
    errors: dict[str, None] = {}  # ordered set: regressors often share a mask
    for _, group in df.group_by(SUB_SES_QUERY):
        sub: str = group["sub"][0]
        ses: str | None = group["ses"][0] or None
        pipe_ctx = RunContext(sub=sub, ses=ses, output_dir=output_dir)

        jobs = []
        for deriv_run in discover_derivative_runs(group):
            mni_q = pipe_ctx.bids(
                datatype=Datatype.FUNC,
                entities=deriv_run.entities,
                space=TemplateSpace.MNI152NLIN6ASYM,
            )
            for regressor in regressors:
                try:
                    resolved = resolve_metrics(
                        mni_q, full_df, regressor=regressor, vmhc=vmhc
                    )
                except FileNotFoundError as err:
                    errors[f"sub-{sub} ses-{ses}: {err}"] = None
                else:
                    jobs.append((mni_q, regressor, resolved))
        sessions.append((pipe_ctx, jobs))

    if errors:
        msg = "Missing functional derivatives:\n" + "\n".join(errors)
        raise FileNotFoundError(msg)
    return sessions


def run(
    output_dir: Path,
    *,
    filters: Filters,
    regressors: Sequence[str],
    atlas_files: Mapping[str, Path],
    fwhm: float,
    tr: float | None = None,
    vmhc: bool = False,
    runner_config: RunnerConfig | None = None,
) -> None:
    """Run the metrics pipeline for all matching subjects/sessions.

    Args:
        output_dir: Directory containing functional derivatives.
        filters: Participant/session/task filters.
        regressors: Regressor names.
        atlas_files: Mapping of atlas labels to resolved NIfTI file paths.
        fwhm: Smoothing kernel FWHM in mm.
        tr: TR override in seconds, or ``None`` to read from headers.
        vmhc: Also compute VMHC from the symmetric-space derivatives.
        runner_config: Execution backend configuration.
    """
    config = runner_config or RunnerConfig()
    init_runner(config)
    verbose = config.verbose

    tr_msg = f" (TR override: {tr}s)" if tr is not None else ""
    _logger.info("Preparing to run RBC metrics workflow%s", tr_msg)
    full_df = load_table(
        dataset_dirs=output_dir, index_fpath=None, max_workers=0, verbose=verbose
    )

    df = filters.apply(
        full_df,
        pl.col("datatype") == "func",
        pl.col("suffix") == "bold",
        pl.col("desc") == "preproc",
        pl.col("space") == TemplateSpace.MNI152NLIN6ASYM,
    )

    sessions = _resolve_sessions(
        df,
        full_df,
        output_dir=output_dir,
        regressors=regressors,
        vmhc=vmhc,
    )

    for pipe_ctx, jobs in tqdm(sessions, disable=not verbose):
        for mni_q, regressor, resolved in jobs:
            run_tr = (
                tr if tr is not None else _read_header_tr(resolved["regressed_bold"])
            )
            outputs = single_session_metrics(
                regressed_bold=resolved["regressed_bold"],
                cleaned_bold=resolved["cleaned_bold"],
                template_brain_mask=resolved["template_brain_mask"],
                tr=run_tr,
                atlas_files=atlas_files,
                fwhm=fwhm,
                vmhc=vmhc,
                sym_cleaned_bold=resolved.get("sym_cleaned_bold"),
                sym_brain_mask=resolved.get("sym_brain_mask"),
            )
            export_metrics(
                mni_q,
                outputs,
                regressor=regressor,
                atlases=list(atlas_files),
            )

        pipe_ctx.ensure_dataset_description()

    _logger.info("RBC metrics workflow complete")

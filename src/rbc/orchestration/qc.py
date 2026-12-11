"""Orchestration for the cross-sectional QC workflow."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import polars as pl
from tqdm import tqdm

from rbc.bids import SUB_SES_QUERY, Datatype, TemplateSpace, load_table
from rbc.bids.qc import export_qc, resolve_qc
from rbc.bids.session import discover_derivative_runs
from rbc.context import RunContext
from rbc.core.niwrap import generate_exec_folder
from rbc.core.qc.report import ReportSection, generate_qc_report
from rbc.orchestration import Filters, RunnerConfig, init_runner
from rbc.workflows.qc import single_session_qc
from rbc_resources import REGISTRATION_TEMPLATES

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from rbc.bids import Bids
    from rbc.workflows.qc import QCOutputs

_logger = logging.getLogger(__name__)


def write_qc_report(
    func_mni: Bids,
    qc_outputs: QCOutputs,
    *,
    sub: str,
    ses: str,
    task: str,
    run: int,
    regressors: Sequence[str],
    cleaned_bold: Mapping[str, Path],
    template_brain_mask: Path,
    bold_mask: Path,
    brain_mask: Path,
    bold_to_anat_matrix: Path,
    motion_params: Path,
    rms_rel: Path,
    mni_brain_mask: Path,
    func_template: Path,
) -> Path | None:
    """Render the HTML QC report for one run and save it next to the QC TSVs.

    The report is a convenience view of metrics that are already exported,
    so it is best-effort: any failure is logged and the pipeline continues
    with the remaining runs.

    Args:
        func_mni: Template-space functional Bids context to save under.
        qc_outputs: QC metrics and pass/fail status for this run.
        sub: Subject label.
        ses: Session label (empty string for single-session data).
        task: Task label.
        run: Run number (0 if absent).
        regressors: Regressor names, in display order.
        cleaned_bold: Template-space cleaned BOLD per regressor.
        template_brain_mask: Brain mask in template space.
        bold_mask: Native-space BOLD brain mask.
        brain_mask: Anatomical (T1w-space) brain mask.
        bold_to_anat_matrix: BOLD-to-T1w FSL matrix.
        motion_params: Six-column motion ``.1D`` file.
        rms_rel: MCFLIRT relative RMS ``.rms`` file.
        mni_brain_mask: Template brain mask for the normalization panel.
        func_template: Template brain for the normalization panel background.

    Returns:
        The exported report path, or ``None`` if rendering failed.
    """
    try:
        report_html = generate_qc_report(
            sub=sub,
            ses=ses,
            task=task,
            run=run,
            sections=[
                ReportSection(
                    regressor=reg,
                    metrics=qc_outputs.metrics[reg],
                    passed=qc_outputs.passed,
                    cleaned_bold=cleaned_bold[reg],
                )
                for reg in regressors
            ],
            template_brain_mask=template_brain_mask,
            bold_mask=bold_mask,
            brain_mask=brain_mask,
            bold_to_anat_matrix=bold_to_anat_matrix,
            motion_params=motion_params,
            rms_rel=rms_rel,
            out_path=generate_exec_folder("qc") / "quality_report.html",
            mni_brain_mask=mni_brain_mask,
            func_template=func_template,
        )
    except Exception:  # the report must never abort QC
        _logger.warning(
            "QC report failed for sub-%s ses-%s task-%s run-%s; continuing",
            sub,
            ses,
            task,
            run,
            exc_info=True,
        )
        return None
    return func_mni.save(report_html, suffix="QC", extension=".html")


def run(
    output_dir: Path,
    *,
    filters: Filters,
    regressors: Sequence[str],
    start_tr: int,
    mni_brain_mask_2mm: Path = REGISTRATION_TEMPLATES.brain_mask_2mm,
    func_template: Path = REGISTRATION_TEMPLATES.brain_2mm,
    runner_config: RunnerConfig | None = None,
    vmhc: bool = False,
) -> None:
    """Run the QC pipeline for all matching subjects/sessions.

    Args:
        output_dir: Directory containing functional derivatives.
        filters: Participant/session/task filters.
        regressors: Regressor names.
        start_tr: Number of initial TRs discarded during preprocessing.
        mni_brain_mask_2mm: Brain mask for normalization QC (default: MNI152 2 mm).
        func_template: Template brain used as the report's normalization
            background (default: MNI152 2 mm).
        runner_config: Execution backend configuration.
        vmhc: Also report normalization overlap for the symmetric template.

    Raises:
        FileNotFoundError: If any matched run is missing a required derivative.
            Raised before QC is computed for any run.
    """
    config = runner_config or RunnerConfig()
    init_runner(config)
    verbose = config.verbose

    _logger.info("Preparing to run RBC QC workflow")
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

    # Resolve every run's inputs up front so missing derivatives fail early
    sessions = []
    for _, group in df.group_by(SUB_SES_QUERY):
        sub: str = group["sub"][0]
        ses: str | None = group["ses"][0] or None
        pipe_ctx = RunContext(sub=sub, ses=ses, output_dir=output_dir)

        runs = []
        for deriv_run in discover_derivative_runs(group):
            func = pipe_ctx.bids(datatype=Datatype.FUNC, entities=deriv_run.entities)
            func_mni = func.derive(space=TemplateSpace.MNI152NLIN6ASYM)

            resolved = resolve_qc(
                func,
                func_mni,
                pipe_ctx,
                full_df,
                regressors=regressors,
                vmhc=vmhc,
            )
            runs.append((deriv_run, func_mni, resolved))
        sessions.append((pipe_ctx, runs))

    for pipe_ctx, runs in tqdm(sessions, disable=not verbose):
        sub = pipe_ctx.sub
        ses = pipe_ctx.ses
        for deriv_run, func_mni, resolved in runs:
            task = str(deriv_run.entities.get("task", ""))
            run_idx = int(deriv_run.entities.get("run", 0))
            qc_outputs = single_session_qc(
                **resolved,
                sub=sub,
                ses=ses or "",
                task=task,
                run=run_idx,
                start_tr=start_tr,
                regressor_set=regressors,
                mni_brain_mask_2mm=mni_brain_mask_2mm,
            )

            export_qc(func_mni, qc_outputs, regressors=regressors)

            write_qc_report(
                func_mni,
                qc_outputs,
                sub=sub,
                ses=ses or "",
                task=task,
                run=run_idx,
                regressors=regressors,
                cleaned_bold=resolved["cleaned_bold"],
                template_brain_mask=resolved["template_brain_mask"],
                bold_mask=resolved["bold_mask"],
                brain_mask=resolved["brain_mask"],
                bold_to_anat_matrix=resolved["bold_to_anat_matrix"],
                motion_params=resolved["motion_params"],
                rms_rel=resolved["rms_rel"],
                mni_brain_mask=mni_brain_mask_2mm,
                func_template=func_template,
            )

            status = "PASSED" if qc_outputs.passed else "FAILED"
            _logger.info(
                "QC %s for sub-%s ses-%s task-%s run-%s",
                status,
                sub,
                ses,
                task,
                run_idx,
            )

        pipe_ctx.ensure_dataset_description()

    _logger.info("RBC QC workflow complete")

"""Orchestration for the longitudinal QC workflow.

Computes Dice/Jaccard overlap between the anatomical brain mask and BOLD
brain mask in longitudinal template space (per run), then assembles one
self-contained HTML QC report per subject summarizing every session's
alignment (see ``rbc.core.longitudinal.report``). The report is built
from the QC results exported to disk, so it always covers all of the
subject's sessions, and its generation is best-effort.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import nibabel as nib
import polars as pl

from rbc.bids import (
    FUNC_GROUP_ENTITIES,
    Datatype,
    Suffix,
    bids_safe_label,
    extract_entities,
    load_table,
)
from rbc.bids.longitudinal.qc import (
    LongitudinalQCOutputs,
    export_longitudinal_qc,
    find_longitudinal_qc,
    read_longitudinal_qc_tsv,
    resolve_longitudinal_qc,
    write_longitudinal_qc_tsv,
)
from rbc.bids.session import _FUNC_ENTITY_KEYS, iter_session_files
from rbc.context import RunContext
from rbc.core.longitudinal.report import ReportSection, generate_qc_report
from rbc.core.longitudinal.resampling import resample_img_to_bold_res
from rbc.core.niwrap import generate_exec_folder
from rbc.core.qc.registration import (
    DICE_THRESHOLD,
    RegistrationQCMetrics,
    registration_qc_metrics,
)
from rbc.orchestration import Filters, RunnerConfig, init_runner
from rbc.orchestration.longitudinal._iter import iter_sessions_with_template

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from rbc.bids import Bids
    from rbc.bids.longitudinal.qc import LongitudinalQCRecord

__all__ = [
    "collect_report_sections",
    "generate_subject_report",
    "process_qc",
    "run",
    "write_subject_reports",
]

_logger = logging.getLogger(__name__)


def process_qc(
    func_long: Bids,
    *,
    anat_brain_mask: Path,
    bold_mask: Path,
    sub: str,
    ses: str,
    task: str,
    run: int | str,
) -> LongitudinalQCOutputs:
    """Compute longitudinal registration QC for a single BOLD run.

    Compares the anatomical brain mask with the BOLD brain mask, both in
    longitudinal template space, and writes a single-row QC TSV.

    Args:
        func_long: Bids builder with ``space="longitudinal"`` for this run.
        anat_brain_mask: Anatomical brain mask in longitudinal space.
        bold_mask: BOLD brain mask in longitudinal space.
        sub: Subject ID.
        ses: Session label.
        task: Task label.
        run: Run number.

    Returns:
        QC outputs with overlap metrics and pass/fail flag.
    """
    # Resample longitudinal anatomical mask to bold grid for QC purposes.
    # Longitudinal processed data are registered to the longitudinal template with
    # respective modality's native resolution
    anat_brain_mask = resample_img_to_bold_res(bold_mask, anat_brain_mask, order=0)
    anat_mask_arr = nib.nifti1.load(anat_brain_mask).get_fdata()
    bold_mask_arr = nib.nifti1.load(bold_mask).get_fdata()
    reg_metrics = registration_qc_metrics(anat_mask_arr, bold_mask_arr)

    passed = reg_metrics.dice >= DICE_THRESHOLD

    work_dir = generate_exec_folder("longitudinal_qc")
    qc_file = write_longitudinal_qc_tsv(
        work_dir / "registration_quality.tsv",
        sub=sub,
        ses=ses,
        task=task,
        run=run,
        dice=reg_metrics.dice,
        jaccard=reg_metrics.jaccard,
        coverage=reg_metrics.coverage,
        cross_corr=reg_metrics.cross_corr,
        passed=passed,
    )

    outputs = LongitudinalQCOutputs(
        dice=reg_metrics.dice,
        jaccard=reg_metrics.jaccard,
        coverage=reg_metrics.coverage,
        cross_corr=reg_metrics.cross_corr,
        passed=passed,
        qc_file=qc_file,
    )
    export_longitudinal_qc(func_long, outputs)

    status = "PASSED" if passed else "FAILED"
    _logger.info(
        "Longitudinal QC %s (Dice=%.4f) for sub-%s ses-%s task-%s run-%s",
        status,
        reg_metrics.dice,
        sub,
        ses,
        task,
        run,
    )
    return outputs


def _resolve_report_inputs(
    pipe_ctx: RunContext,
    func_q: Bids,
    func_df: pl.DataFrame,
    tpl_df: pl.DataFrame,
    task: str,
) -> tuple[Path, Path]:
    """Resolve the (template, rms_rel) paths the report needs for one run.

    The template is the per-task longitudinal T1w (BOLD grid) when present,
    falling back to the plain longitudinal T1w (no ``res`` entity, so the
    other tasks' grids do not make the fallback ambiguous). The
    relative-RMS motion trace comes from the native cross-sectional
    functional derivatives.

    Args:
        pipe_ctx: RunContext bound to this subject/session.
        func_q: Bids builder for this BOLD run (func datatype).
        func_df: Functional derivative rows for this run.
        tpl_df: Longitudinal template rows for this subject.
        task: Task label (selects the matching template grid).

    Returns:
        Tuple of ``(template, rms_rel)`` paths.
    """
    anat_q = pipe_ctx.bids(datatype=Datatype.ANAT)
    tpl_q = anat_q.derive(ses="longitudinal")
    try:
        template = tpl_q.expect(tpl_df, suffix="T1w", res=bids_safe_label(task))
    except FileNotFoundError:
        template = tpl_q.expect(tpl_df, suffix="T1w", without=["res"])
    rms_rel = func_q.expect(
        func_df, suffix=Suffix.MOTION, desc="relsDisplacement", extension=".rms"
    )
    return template, rms_rel


def generate_subject_report(
    sub: str,
    output_dir: Path,
    *,
    sections: Sequence[ReportSection],
) -> Path:
    """Render and save the per-subject longitudinal QC HTML report.

    Writes the self-contained report to a work directory and exports it to
    the derivatives under the longitudinal session directory
    (``sub-<sub>/ses-longitudinal/func/
    sub-<sub>_ses-longitudinal_space-longitudinal_QC.html``).

    Args:
        sub: Subject ID (without ``sub-``).
        output_dir: Output directory for derivatives.
        sections: One :class:`ReportSection` per processed (session, run).

    Returns:
        The path to the saved HTML report.
    """
    if not sections:
        raise ValueError(f"No QC sections available for sub-{sub}")
    html_path = generate_qc_report(
        sub=sub,
        sessions=sections,
        out_path=generate_exec_folder("longitudinal_qc") / "quality_report.html",
    )
    pipe_ctx = RunContext(sub=sub, ses="longitudinal", output_dir=output_dir)
    builder = pipe_ctx.bids(datatype=Datatype.FUNC).derive(space="longitudinal")
    saved = builder.save(html_path, suffix="QC", extension=".html")
    pipe_ctx.ensure_dataset_description()
    _logger.info("Longitudinal QC report for sub-%s saved to %s", sub, saved)
    return saved


def _build_report_section(
    sub: str,
    record: LongitudinalQCRecord,
    sub_df: pl.DataFrame,
    output_dir: Path,
) -> ReportSection:
    """Assemble one report section from an exported QC TSV and its inputs.

    Raises:
        FileNotFoundError: If a mask, template, or motion trace is missing.
    """
    pipe_ctx = RunContext(sub=sub, ses=record.ses, output_dir=output_dir)
    func_q = pipe_ctx.bids(datatype=Datatype.FUNC, entities=record.entities)
    anat_long_q = pipe_ctx.bids(datatype=Datatype.ANAT).derive(space="longitudinal")
    masks = resolve_longitudinal_qc(
        anat_long_q, func_q.derive(space="longitudinal"), sub_df, sub_df
    )
    task = record.entities.get("task", "")
    template, rms_rel = _resolve_report_inputs(pipe_ctx, func_q, sub_df, sub_df, task)
    qc = read_longitudinal_qc_tsv(record.qc_file)
    return ReportSection(
        ses=record.ses,
        task=task,
        run=record.entities.get("run"),
        metrics=RegistrationQCMetrics(
            dice=qc.dice,
            jaccard=qc.jaccard,
            cross_corr=qc.cross_corr,
            coverage=qc.coverage,
        ),
        passed=qc.passed,
        anat_mask=masks["anat_brain_mask"],
        bold_mask=masks["bold_mask"],
        template=template,
        rms_rel=rms_rel,
    )


def collect_report_sections(
    sub: str,
    df: pl.DataFrame,
    output_dir: Path,
) -> list[ReportSection]:
    """Build report sections for every exported QC result of *sub* on disk.

    Covers all sessions and tasks with a longitudinal QC TSV in *df*, not
    just those processed in the current call, so a filtered rerun does not
    shrink the report. A run whose report inputs are missing is logged and
    left out rather than failing the whole report.

    Args:
        sub: Subject ID (without ``sub-``).
        df: bids2table index covering the QC outputs and their inputs
            (longitudinal masks and templates, native motion traces).
        output_dir: Output directory for derivatives.

    Returns:
        One section per resolvable QC result, ordered by session, task, run.
    """
    sub_df = df.filter(pl.col("sub") == sub)
    sections: list[ReportSection] = []
    for record in find_longitudinal_qc(sub_df, sub):
        try:
            sections.append(_build_report_section(sub, record, sub_df, output_dir))
        except FileNotFoundError as err:
            _logger.warning(
                "Leaving %s out of the longitudinal QC report for sub-%s: %s",
                record.qc_file.name,
                sub,
                err,
            )
    return sections


def write_subject_reports(
    subjects: Iterable[str],
    input_dirs: Sequence[Path],
    output_dir: Path,
    *,
    verbose: bool = False,
) -> list[Path]:
    """Best-effort: write one longitudinal QC report per subject from disk.

    Re-indexes *input_dirs* plus *output_dir* once (so QC results written
    in this call are visible), then renders each subject's report from all
    of its exported QC results. Failures are logged as warnings and never
    raised, so one subject's problem does not block the others' reports or
    fail a run whose QC metrics were already exported.

    Args:
        subjects: Subject IDs (without ``sub-``) to report on.
        input_dirs: BIDS dataset directories holding the report inputs.
        output_dir: Output directory for derivatives (holds the QC TSVs).
        verbose: Whether to show indexing progress.

    Returns:
        Paths of the reports that were saved.
    """
    subs = list(subjects)
    if not subs:
        return []
    try:
        df = load_table(
            dataset_dirs=[*input_dirs, output_dir],
            index_fpath=None,
            max_workers=0,
            verbose=verbose,
        )
    except Exception:  # best-effort: the QC TSVs are already exported
        _logger.warning(
            "Could not index derivatives; skipping longitudinal QC reports",
            exc_info=True,
        )
        return []

    saved: list[Path] = []
    for sub in subs:
        try:
            sections = collect_report_sections(sub, df, output_dir)
            if not sections:
                _logger.warning(
                    "No reportable longitudinal QC results for sub-%s; skipping report",
                    sub,
                )
                continue
            saved.append(generate_subject_report(sub, output_dir, sections=sections))
        except Exception:  # best-effort: one subject must not block the others
            _logger.warning(
                "Failed to generate longitudinal QC report for sub-%s",
                sub,
                exc_info=True,
            )
    return saved


def run(
    input_dirs: Sequence[Path],
    output_dir: Path,
    *,
    filters: Filters,
    runner_config: RunnerConfig | None = None,
) -> None:
    """Run registration QC and generate the per-subject report.

    For each BOLD run, computes Dice/Jaccard overlap between the
    anatomical brain mask and BOLD brain mask in longitudinal space, then
    assembles one HTML report per subject across all of its sessions
    (see :func:`write_subject_reports`; session/task filters narrow what
    is computed, not what the report covers).

    Args:
        input_dirs: BIDS dataset directories (must include longitudinal
            anatomical and functional derivatives).
        output_dir: Output directory for derivatives.
        filters: Participant/session/task filters.
        runner_config: Execution backend configuration.
    """
    config = runner_config or RunnerConfig()
    init_runner(config)
    verbose = config.verbose

    _logger.info("Preparing to run RBC longitudinal QC workflow")
    full_df = load_table(
        dataset_dirs=input_dirs, index_fpath=None, max_workers=0, verbose=verbose
    )

    # Ordered set of subjects with at least one QC'd run in this call.
    subjects: dict[str, None] = {}
    for pipe_ctx, session, _ in iter_sessions_with_template(
        input_dirs, output_dir, filters=filters, verbose=verbose
    ):
        anat_q = pipe_ctx.bids(datatype=Datatype.ANAT)
        anat_long_q = anat_q.derive(space="longitudinal")
        anat_long_df = full_df.filter(
            pl.col("datatype") == "anat",
            pl.col("space") == "longitudinal",
        )

        func_long_df = full_df.filter(
            pl.col("datatype") == "func",
            pl.col("space") == "longitudinal",
        )

        for func_df, _ in iter_session_files(session, groupby=FUNC_GROUP_ENTITIES):
            row = func_df.filter(suffix=Suffix.BOLD).row(0, named=True)
            ents = extract_entities(row, _FUNC_ENTITY_KEYS)

            func_q = pipe_ctx.bids(datatype=Datatype.FUNC, entities=ents)
            func_long_q = func_q.derive(space="longitudinal")

            resolved = resolve_longitudinal_qc(
                anat_long_q, func_long_q, anat_long_df, func_long_df
            )

            process_qc(
                func_long_q,
                anat_brain_mask=resolved["anat_brain_mask"],
                bold_mask=resolved["bold_mask"],
                sub=pipe_ctx.sub,
                ses=pipe_ctx.ses or "",
                task=ents.get("task", ""),
                run=ents.get("run", 0),
            )
            subjects[pipe_ctx.sub] = None

        pipe_ctx.ensure_dataset_description()

    write_subject_reports(subjects, input_dirs, output_dir, verbose=verbose)

    _logger.info("RBC longitudinal QC workflow complete")

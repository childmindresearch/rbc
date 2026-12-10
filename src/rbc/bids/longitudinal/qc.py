"""BIDS resolve and export for the longitudinal QC workflow.

Longitudinal QC is minimal: Dice/Jaccard overlap between the anatomical
brain mask and BOLD brain mask, both in longitudinal template space.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, TypedDict

import polars as pl

from rbc.bids import Suffix, extract_entities
from rbc.bids.session import _FUNC_ENTITY_KEYS

if TYPE_CHECKING:
    from rbc.bids import Bids, EntityKwargs

_QC_SUFFIX = "quality"
_QC_DESC = "registration"
_QC_EXTENSION = ".tsv"


class QCLongInputs(TypedDict):
    """Resolved inputs for the longitudinal registration QC."""

    anat_brain_mask: Path
    bold_mask: Path


class LongitudinalQCOutputs(NamedTuple):
    """QC outputs from the longitudinal registration overlap check.

    Attributes:
        dice: Dice coefficient between anat and BOLD masks.
        jaccard: Jaccard index between anat and BOLD masks.
        coverage: Coverage of the smaller mask by the overlap.
        cross_corr: Pearson correlation between flattened masks.
        passed: Whether the run passes the Dice threshold.
        qc_file: Path to the written single-row QC TSV.
    """

    dice: float
    jaccard: float
    coverage: float
    cross_corr: float
    passed: bool
    qc_file: Path


def resolve_longitudinal_qc(
    anat_long_q: Bids,
    func_long_q: Bids,
    anat_long_df: pl.DataFrame,
    func_long_df: pl.DataFrame,
) -> QCLongInputs:
    """Resolve longitudinal-space masks for registration QC.

    Args:
        anat_long_q: Bids builder for ``space=longitudinal`` anat queries.
        func_long_q: Bids builder for ``space=longitudinal`` func queries.
        anat_long_df: DataFrame of longitudinal anatomical derivatives.
        func_long_df: DataFrame of longitudinal functional derivatives.

    Returns:
        Dict with ``anat_brain_mask`` and ``bold_mask`` paths.
    """
    return {
        "anat_brain_mask": anat_long_q.expect(
            anat_long_df, suffix=Suffix.MASK, desc="T1w"
        ),
        "bold_mask": func_long_q.expect(func_long_df, suffix=Suffix.MASK, desc="brain"),
    }


def export_longitudinal_qc(
    func_long: Bids,
    outputs: LongitudinalQCOutputs,
) -> None:
    """Export longitudinal QC results as a single-row TSV.

    Args:
        func_long: Bids builder with ``space="longitudinal"`` for func.
        outputs: QC overlap metrics.
    """
    func_long.save(
        outputs.qc_file,
        suffix=_QC_SUFFIX,
        desc=_QC_DESC,
        extension=_QC_EXTENSION,
    )


class LongitudinalQCRecord(NamedTuple):
    """An exported longitudinal QC TSV found in a BIDS table.

    Attributes:
        ses: Session label of the QC'd run.
        entities: Functional run entities (``task``, ``run``, ``acq``, ...).
        qc_file: Path to the exported single-row QC TSV.
    """

    ses: str
    entities: EntityKwargs
    qc_file: Path


def find_longitudinal_qc(df: pl.DataFrame, sub: str) -> list[LongitudinalQCRecord]:
    """Find every exported longitudinal QC TSV for a subject, across sessions.

    Counterpart of :func:`export_longitudinal_qc`: matches the
    ``space-longitudinal_desc-registration_quality.tsv`` files it writes.

    Args:
        df: bids2table DataFrame to search.
        sub: Subject label (without ``sub-``).

    Returns:
        One record per QC TSV, ordered by session, task, and run.
    """
    rows = df.filter(
        pl.col("sub") == sub,
        pl.col("ses").is_not_null(),
        pl.col("ses") != "longitudinal",
        pl.col("datatype") == "func",
        pl.col("space") == "longitudinal",
        pl.col("suffix") == _QC_SUFFIX,
        pl.col("desc") == _QC_DESC,
        pl.col("ext") == _QC_EXTENSION,
    ).sort(["ses", "task", "run"], nulls_last=False, maintain_order=True)
    return [
        LongitudinalQCRecord(
            ses=row["ses"],
            entities=extract_entities(row, _FUNC_ENTITY_KEYS),
            qc_file=Path(row["root"]) / row["path"],
        )
        for row in rows.iter_rows(named=True)
    ]


def read_longitudinal_qc_tsv(qc_file: Path) -> LongitudinalQCOutputs:
    """Read a single-row longitudinal QC TSV written by the QC workflow.

    Inverse of :func:`write_longitudinal_qc_tsv`.

    Args:
        qc_file: Path to the QC TSV.

    Returns:
        QC outputs with ``qc_file`` set to *qc_file*.

    Raises:
        ValueError: If the TSV does not hold exactly one data row.
    """
    with qc_file.open(newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if len(rows) != 1:
        raise ValueError(f"Expected one QC row in {qc_file}, found {len(rows)}")
    row = rows[0]
    return LongitudinalQCOutputs(
        dice=float(row["dice"]),
        jaccard=float(row["jaccard"]),
        coverage=float(row["coverage"]),
        cross_corr=float(row["cross_corr"]),
        passed=row["passed"] == "True",
        qc_file=qc_file,
    )


def write_longitudinal_qc_tsv(
    out_path: Path,
    *,
    sub: str,
    ses: str,
    task: str,
    run: int | str,
    dice: float,
    jaccard: float,
    coverage: float,
    cross_corr: float,
    passed: bool,
) -> Path:
    """Write a single-row longitudinal QC TSV.

    Args:
        out_path: Destination file path.
        sub: Subject ID.
        ses: Session label.
        task: Task label.
        run: Run number.
        dice: Dice coefficient.
        jaccard: Jaccard index.
        coverage: Coverage metric.
        cross_corr: Cross-correlation.
        passed: Pass/fail flag.

    Returns:
        The written file path.
    """
    fieldnames = [
        "sub",
        "ses",
        "task",
        "run",
        "dice",
        "jaccard",
        "coverage",
        "cross_corr",
        "passed",
    ]
    row = {
        "sub": sub,
        "ses": ses,
        "task": task,
        "run": run,
        "dice": f"{dice:.6f}",
        "jaccard": f"{jaccard:.6f}",
        "coverage": f"{coverage:.6f}",
        "cross_corr": f"{cross_corr:.6f}",
        "passed": str(passed),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerow(row)
    return out_path

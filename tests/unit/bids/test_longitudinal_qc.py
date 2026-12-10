"""Unit tests for ``rbc.bids.longitudinal.qc``."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
import pytest

from rbc.bids import Datatype, load_table
from rbc.bids.longitudinal.qc import (
    LongitudinalQCOutputs,
    export_longitudinal_qc,
    find_longitudinal_qc,
    read_longitudinal_qc_tsv,
    write_longitudinal_qc_tsv,
)
from rbc.context import RunContext

if TYPE_CHECKING:
    from rbc.bids import EntityKwargs


def _export(
    output_dir: Path,
    work_dir: Path,
    *,
    ses: str,
    task: str,
    run: int | None,
    dice: float = 0.9,
) -> None:
    """Write and export one QC TSV like the longitudinal QC workflow does."""
    pipe_ctx = RunContext(sub="01", ses=ses, output_dir=output_dir)
    ents: EntityKwargs = {"task": task}
    if run is not None:
        ents["run"] = run
    func_long = pipe_ctx.bids(datatype=Datatype.FUNC, entities=ents).derive(
        space="longitudinal"
    )
    qc_file = write_longitudinal_qc_tsv(
        work_dir / f"{ses}_{task}_{run}.tsv",
        sub="01",
        ses=ses,
        task=task,
        run=run or 0,
        dice=dice,
        jaccard=0.8,
        coverage=0.95,
        cross_corr=0.88,
        passed=dice >= 0.85,
    )
    export_longitudinal_qc(
        func_long,
        LongitudinalQCOutputs(
            dice=dice,
            jaccard=0.8,
            coverage=0.95,
            cross_corr=0.88,
            passed=dice >= 0.85,
            qc_file=qc_file,
        ),
    )
    pipe_ctx.ensure_dataset_description()


class TestReadLongitudinalQcTsv:
    """Round trip with ``write_longitudinal_qc_tsv``."""

    @pytest.mark.parametrize("dice", [0.9, 0.5])
    def test_round_trip(self, tmp_path: Path, dice: float) -> None:
        """Values written by the workflow are read back unchanged."""
        path = write_longitudinal_qc_tsv(
            tmp_path / "qc.tsv",
            sub="01",
            ses="a",
            task="rest",
            run=1,
            dice=dice,
            jaccard=0.8,
            coverage=0.95,
            cross_corr=0.88,
            passed=dice >= 0.85,
        )
        out = read_longitudinal_qc_tsv(path)
        assert out == LongitudinalQCOutputs(
            dice=dice,
            jaccard=0.8,
            coverage=0.95,
            cross_corr=0.88,
            passed=dice >= 0.85,
            qc_file=path,
        )

    def test_empty_table_raises(self, tmp_path: Path) -> None:
        """A header-only TSV is not a valid QC result."""
        path = tmp_path / "qc.tsv"
        path.write_text("sub\tses\tdice\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Expected one QC row"):
            read_longitudinal_qc_tsv(path)


class TestFindLongitudinalQc:
    """Discovery of exported QC TSVs from an indexed derivatives dataset."""

    def test_finds_all_sessions_and_tasks(self, tmp_path: Path) -> None:
        """Every exported QC TSV of the subject is found, in a stable order."""
        out = tmp_path / "deriv"
        work = tmp_path / "work"
        _export(out, work, ses="test", task="rest", run=None)
        _export(out, work, ses="retest", task="rest", run=None, dice=0.5)
        _export(out, work, ses="retest", task="nback", run=1)
        # Another subject's derivative must not leak in.
        other = RunContext(sub="02", ses="test", output_dir=out)
        other_q = other.bids(datatype=Datatype.FUNC, entities={"task": "rest"})
        export_longitudinal_qc(
            other_q.derive(space="longitudinal"),
            read_longitudinal_qc_tsv(next(work.glob("test_rest_*.tsv"))),
        )

        records = find_longitudinal_qc(load_table(out), "01")

        assert [(r.ses, r.entities) for r in records] == [
            ("retest", {"task": "nback", "run": 1}),
            ("retest", {"task": "rest"}),
            ("test", {"task": "rest"}),
        ]
        for record in records:
            assert record.qc_file.is_file()
            assert record.qc_file.name.endswith(
                "_space-longitudinal_desc-registration_quality.tsv"
            )
        assert not read_longitudinal_qc_tsv(records[1].qc_file).passed

    def test_ignores_other_derivatives(self) -> None:
        """Non-QC and non-longitudinal rows are not matched."""
        base = {
            "sub": "01",
            "ses": "a",
            "datatype": "func",
            "task": "rest",
            "run": None,
            "space": "longitudinal",
            "desc": "registration",
            "suffix": "quality",
            "ext": ".tsv",
            "root": "/data",
            "path": "qc.tsv",
        }
        df = pl.DataFrame(
            [
                base,
                {**base, "space": None, "path": "native.tsv"},
                {**base, "desc": "other", "path": "other.tsv"},
                {**base, "ses": "longitudinal", "path": "tpl.tsv"},
            ]
        )
        records = find_longitudinal_qc(df, "01")
        assert [r.qc_file for r in records] == [Path("/data") / "qc.tsv"]

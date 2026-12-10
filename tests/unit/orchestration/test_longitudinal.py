"""Unit tests for longitudinal orchestration helpers and dispatch."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

import nibabel as nib
import numpy as np
import polars as pl
import pytest

from rbc.bids import Datatype, load_table
from rbc.bids.longitudinal.qc import (
    LongitudinalQCOutputs,
    export_longitudinal_qc,
    write_longitudinal_qc_tsv,
)
from rbc.context import RunContext
from rbc.core.longitudinal.report import ReportSection
from rbc.core.qc.registration import RegistrationQCMetrics
from rbc.orchestration import Filters
from rbc.orchestration.longitudinal import process_anat, process_func
from rbc.orchestration.longitudinal.qc import (
    _resolve_report_inputs,
    collect_report_sections,
    generate_subject_report,
    write_subject_reports,
)
from rbc.workflows.longitudinal.anatomical import AnatomicalLongOutputs

_SCHEMA = [
    "datatype",
    "suffix",
    "ext",
    "sub",
    "ses",
    "space",
    "task",
    "run",
    "desc",
    "root",
    "path",
]


def _df(*rows: tuple) -> pl.DataFrame:
    """Build a DataFrame from row tuples using the shared BIDS schema."""
    return pl.DataFrame(dict(zip(_SCHEMA, zip(*rows, strict=True), strict=True)))


def _anat_row(sub: str, ses: str, *, suffix: str = "T1w") -> tuple:
    path = f"sub-{sub}/ses-{ses}/anat/sub-{sub}_ses-{ses}_{suffix}.nii.gz"
    return ("anat", suffix, ".nii.gz", sub, ses, None, None, None, None, "/data", path)


def _func_row(sub: str, ses: str, task: str = "rest") -> tuple:
    path = f"sub-{sub}/ses-{ses}/func/sub-{sub}_ses-{ses}_task-{task}_bold.nii.gz"
    return ("func", "bold", ".nii.gz", sub, ses, None, task, None, None, "/data", path)


def _mock_anat_outputs() -> AnatomicalLongOutputs:
    """Build a real AnatomicalLongOutputs so typos on missing attrs fail loudly."""
    fake = Path("fake_workdir")
    return AnatomicalLongOutputs(
        brain=fake / "brain.nii.gz",
        brain_mask=fake / "brain_mask.nii.gz",
        long_to_template_xfm=fake / "long_to_template_xfm.nii.gz",
        template_to_long_xfm=fake / "template_to_long_xfm.nii.gz",
    )


def _mock_func_outputs(*, with_bold_mask: bool = True) -> Mock:
    fake = Path("fake_workdir")
    m = Mock()
    m.sbref = fake / "sbref.nii.gz"
    m.bold = fake / "bold.nii.gz"
    m.bold_to_long_xfm = fake / "bold_to_long_xfm.nii.gz"
    m.bold_mask = (fake / "bold_mask.nii.gz") if with_bold_mask else None
    m.regressed_bold = {"36-parameter": fake / "regressed_36.nii.gz"}
    m.cleaned_bold = {"36-parameter": fake / "cleaned_36.nii.gz"}
    return m


def _none_for(**match: str) -> Callable[..., Path | None]:
    """Return side-effect that returns None for matched kwargs.

    Checks both top-level kwargs and the ``entities`` dict.
    """

    def _side_effect(*_args: object, **kwargs: object) -> Path | None:
        merged = {**kwargs, **(kwargs.get("entities") or {})}  # type: ignore[dict-item]
        if all(merged.get(k) == v for k, v in match.items()):
            return None
        return Path("fake_workdir/file.nii.gz")

    return _side_effect


@pytest.fixture
def anat_df() -> pl.DataFrame:
    """Fixture for anatomical dataframe."""
    return _df(_anat_row("01", "baseline"))


@pytest.fixture
def func_df() -> pl.DataFrame:
    """Fixture for functional dataframe."""
    return _df(_func_row("01", "baseline"))


@pytest.fixture
def tpl_df() -> pl.DataFrame:
    """Fixture for template dataframe."""
    return _df(_anat_row("01", "longitudinal"))


@pytest.fixture
def anat_df_full() -> pl.DataFrame:
    """Anat-only dataframe with longitudinal templates."""
    return _df(
        _anat_row("01", "baseline"),
        _anat_row("01", "vis2"),
        _anat_row("02", "baseline"),
        _anat_row("02", "vis2"),
        _anat_row("01", "longitudinal"),
        _anat_row("02", "longitudinal"),
    )


@pytest.fixture
def func_df_full() -> pl.DataFrame:
    """Func dataframe with longitudinal templates."""
    return _df(
        _func_row("01", "baseline"),
        _func_row("01", "vis2"),
        _func_row("02", "baseline"),
        _func_row("02", "vis2"),
        _anat_row("01", "longitudinal"),
        _anat_row("02", "longitudinal"),
    )


def _make_groups(
    df: pl.DataFrame, participant: list[str], session: list[str]
) -> list[tuple]:
    filtered = df.filter(
        *([pl.col("sub").is_in(participant)] if participant else []),
        *([pl.col("ses").is_in(session)] if session else []),
        pl.col("ses") != "longitudinal",
    )
    return [
        (
            filtered.filter(pl.col("sub") == r["sub"], pl.col("ses") == r["ses"]),
            filtered.filter(
                pl.col("sub") == r["sub"],
                pl.col("ses") == r["ses"],
                pl.col("suffix") == "T1w",
            ),
        )
        for r in filtered.unique(["sub", "ses"]).iter_rows(named=True)
    ]


def _build_iter_side_effect(groups: list[tuple]) -> Callable[..., list]:
    sub_ses_groups: dict[tuple, list] = {}
    for func_df, anat_df in groups:
        if func_df.is_empty() and anat_df.is_empty():
            continue
        ref = func_df if not func_df.is_empty() else anat_df
        key = (ref["sub"][0], ref["ses"][0])
        sub_ses_groups.setdefault(key, []).append((func_df, anat_df))

    call_count = 0

    def _side_effect(*_args, **_kwargs) -> list:  # noqa: ANN002, ANN003
        nonlocal call_count
        values = list(sub_ses_groups.values())
        result = values[call_count] if call_count < len(values) else []
        call_count += 1
        return result

    return _side_effect


@contextmanager
def _patch_anat_run(
    full_df: pl.DataFrame,
) -> Generator[tuple[Mock, Mock], None, None]:
    """Patch external calls made by orchestration.longitudinal.anatomical.run()."""
    from rbc.bids.session import SessionTables

    mock_anat_df = pl.DataFrame(
        {
            "suffix": ["T1w"],
            "ext": [".nii.gz"],
            "run": [None],
            "acq": [None],
            "space": [None],
            "desc": [None],
            "root": ["/data"],
            "path": ["sub-01/ses-baseline/anat/sub-01_ses-baseline_T1w.nii.gz"],
        }
    )
    mock_session = SessionTables(anat=mock_anat_df, func=None)
    with (
        patch("rbc.orchestration.longitudinal.anatomical.init_runner"),
        patch("rbc.orchestration.longitudinal._iter.load_table", return_value=full_df),
        patch(
            "rbc.orchestration.longitudinal._iter.load_session",
            return_value=mock_session,
        ),
        patch(
            "rbc.bids.query.find_file",
            return_value=Path("fake_workdir/file.nii.gz"),
        ),
        patch(
            "rbc.orchestration.longitudinal.anatomical.anatomical_longitudinal",
            return_value=_mock_anat_outputs(),
        ) as mock_anat,
        patch("rbc.orchestration.longitudinal._iter.RunContext") as mock_ctx_cls,
    ):
        yield mock_anat, mock_ctx_cls


@contextmanager
def _patch_func_run(
    full_df: pl.DataFrame,
    groups: list[tuple],
    *,
    with_bold_mask: bool = True,
) -> Generator[tuple[Mock, Mock], None, None]:
    """Patch external calls made by orchestration.longitudinal.functional.run()."""
    from rbc.bids.session import SessionTables

    mock_anat_df = pl.DataFrame(
        {
            "suffix": ["T1w"],
            "ext": [".nii.gz"],
            "run": [None],
            "acq": [None],
            "space": [None],
            "desc": [None],
            "root": ["/data"],
            "path": ["sub-01/ses-baseline/anat/sub-01_ses-baseline_T1w.nii.gz"],
        }
    )
    mock_session = SessionTables(anat=mock_anat_df, func=None)
    with (
        patch("rbc.orchestration.longitudinal.functional.init_runner"),
        patch("rbc.orchestration.longitudinal._iter.load_table", return_value=full_df),
        patch(
            "rbc.orchestration.longitudinal._iter.load_session",
            return_value=mock_session,
        ),
        patch(
            "rbc.orchestration.longitudinal.functional.iter_session_files",
            side_effect=_build_iter_side_effect(groups),
        ),
        patch(
            "rbc.bids.query.find_file",
            return_value=Path("fake_workdir/file.nii.gz"),
        ),
        patch(
            "rbc.orchestration.longitudinal.functional.functional_longitudinal",
            return_value=_mock_func_outputs(with_bold_mask=with_bold_mask),
        ) as mock_func,
        patch("rbc.orchestration.longitudinal._iter.RunContext") as mock_ctx_cls,
    ):
        yield mock_func, mock_ctx_cls


class TestProcessAnat:
    """Tests for process_anat helper."""

    def test_calls_anatomical_longitudinal(
        self, anat_df: pl.DataFrame, tpl_df: pl.DataFrame, tmp_path: Path
    ) -> None:
        """Test anatomical longitudinal is called."""
        pipe_ctx = RunContext(sub="01", ses="baseline", output_dir=tmp_path)
        with (
            patch(
                "rbc.orchestration.longitudinal.anatomical.anatomical_longitudinal",
                return_value=_mock_anat_outputs(),
            ) as mock_long,
            patch(
                "rbc.bids.query.find_file",
                return_value=Path("fake_workdir/file.nii.gz"),
            ),
            patch("rbc.bids.builder.shutil.copy2"),
        ):
            process_anat(pipe_ctx=pipe_ctx, anat_df=anat_df, tpl_df=tpl_df)
            assert mock_long.call_count == 1

    @pytest.mark.parametrize(
        ("null_field", "side_effect", "expected_error"),
        [
            ("brain", _none_for(suffix="T1w", desc="brain"), FileNotFoundError),
            ("brain_mask", None, ValueError),
        ],
        ids=["missing_brain_file", "missing_brain_mask_output"],
    )
    def test_missing_required_output_raises(
        self,
        anat_df: pl.DataFrame,
        tpl_df: pl.DataFrame,
        null_field: str,
        side_effect,  # noqa: ANN001
        expected_error: type,
        tmp_path: Path,
    ) -> None:
        """Test error raised if required anatomical outputs missing."""
        pipe_ctx = RunContext(sub="01", ses="baseline", output_dir=tmp_path)
        outputs = _mock_anat_outputs()
        if side_effect is None:
            outputs = outputs._replace(**{null_field: None})  # type: ignore[arg-type]
            get_patch = patch(
                "rbc.bids.query.find_file",
                return_value=Path("fake_workdir/file.nii.gz"),
            )
        else:
            get_patch = patch("rbc.bids.query.find_file", side_effect=side_effect)

        with (
            patch(
                "rbc.orchestration.longitudinal.anatomical.anatomical_longitudinal",
                return_value=outputs,
            ),
            get_patch,
            patch("rbc.bids.builder.shutil.copy2"),
            pytest.raises(expected_error, match=null_field),
        ):
            process_anat(pipe_ctx=pipe_ctx, anat_df=anat_df, tpl_df=tpl_df)


class TestProcessFunc:
    """Tests for process_func helper."""

    def test_calls_functional_longitudinal(
        self, func_df: pl.DataFrame, tpl_df: pl.DataFrame, tmp_path: Path
    ) -> None:
        """Test functional longitudinal is called."""
        pipe_ctx = RunContext(sub="01", ses="baseline", output_dir=tmp_path)
        with (
            patch(
                "rbc.orchestration.longitudinal.functional.functional_longitudinal",
                return_value=_mock_func_outputs(),
            ) as mock_func,
            patch(
                "rbc.bids.query.find_file",
                return_value=Path("fake_workdir/file.nii.gz"),
            ),
            patch("rbc.bids.builder.shutil.copy2"),
        ):
            process_func(pipe_ctx=pipe_ctx, func_df=func_df, tpl_df=tpl_df)
            assert mock_func.call_count == 1

    @pytest.mark.parametrize(
        ("match_field", "match_kwargs"),
        [
            ("bold", {"suffix": "bold", "desc": "preproc"}),
            ("sbref", {"suffix": "sbref"}),
            (
                "bold_to_anat_xfm",
                {
                    "suffix": "xfm",
                    "desc": "linear",
                    "extension": ".txt",
                    "extra": {"from": "bold", "to": "T1w", "mode": "image"},
                },
            ),
        ],
    )
    def test_missing_required_file_raises(
        self,
        func_df: pl.DataFrame,
        tpl_df: pl.DataFrame,
        match_field: str,  # noqa: ARG002
        match_kwargs: dict,
        tmp_path: Path,
    ) -> None:
        """Test missing required functional outputs raises error."""
        pipe_ctx = RunContext(sub="01", ses="baseline", output_dir=tmp_path)
        with (
            patch(
                "rbc.orchestration.longitudinal.functional.functional_longitudinal",
                return_value=_mock_func_outputs(),
            ),
            patch(
                "rbc.bids.query.find_file",
                side_effect=_none_for(**match_kwargs),
            ),
            pytest.raises(FileNotFoundError),
        ):
            process_func(pipe_ctx=pipe_ctx, func_df=func_df, tpl_df=tpl_df)

    def test_missing_bold_mask_raises(
        self, func_df: pl.DataFrame, tpl_df: pl.DataFrame, tmp_path: Path
    ) -> None:
        """bold_mask is now mandatory; missing file raises FileNotFoundError."""
        pipe_ctx = RunContext(sub="01", ses="baseline", output_dir=tmp_path)
        with (
            patch(
                "rbc.orchestration.longitudinal.functional.functional_longitudinal",
                return_value=_mock_func_outputs(),
            ),
            patch(
                "rbc.bids.query.find_file",
                side_effect=_none_for(suffix="mask", desc="brain"),
            ),
            pytest.raises(FileNotFoundError),
        ):
            process_func(pipe_ctx=pipe_ctx, func_df=func_df, tpl_df=tpl_df)


class TestLongitudinalAnatomicalRun:
    """Tests for the longitudinal anatomical orchestration entrypoint."""

    def test_missing_template_raises(
        self,
        anat_df_full: pl.DataFrame,
        tmp_path: Path,
    ) -> None:
        """Missing longitudinal template raises ValueError."""
        from rbc.orchestration.longitudinal.anatomical import run

        df_no_tpl = anat_df_full.filter(pl.col("ses") != "longitudinal")
        with _patch_anat_run(df_no_tpl) as (_, mock_ctx_cls):
            mock_ctx_cls.return_value = Mock(sub="01", ses="baseline")
            with pytest.raises(ValueError, match="No longitudinal template found"):
                run(
                    input_dirs=[tmp_path],
                    output_dir=tmp_path,
                    filters=Filters(),
                )

    def test_dispatches_anat_processing(
        self,
        anat_df_full: pl.DataFrame,
        tmp_path: Path,
    ) -> None:
        """Anatomical processing dispatches for each matching session."""
        from rbc.orchestration.longitudinal.anatomical import run

        with _patch_anat_run(anat_df_full) as (mock_anat, mock_ctx_cls):
            mock_ctx_cls.return_value = Mock(sub="01", ses="baseline")
            run(
                input_dirs=[tmp_path],
                output_dir=tmp_path,
                filters=Filters(participant_label=["01"], session_label=["baseline"]),
            )
            mock_anat.assert_called_once()


class TestLongitudinalFunctionalRun:
    """Tests for the longitudinal functional orchestration entrypoint."""

    def test_dispatches_func_processing(
        self,
        func_df_full: pl.DataFrame,
        tmp_path: Path,
    ) -> None:
        """Functional processing dispatches for each matching BOLD run."""
        from rbc.orchestration.longitudinal.functional import run

        groups = _make_groups(func_df_full, ["01"], ["baseline"])
        with _patch_func_run(func_df_full, groups) as (mock_func, mock_ctx_cls):
            mock_ctx_cls.return_value = Mock(sub="01", ses="baseline")
            run(
                input_dirs=[tmp_path],
                output_dir=tmp_path,
                filters=Filters(participant_label=["01"], session_label=["baseline"]),
            )
            mock_func.assert_called_once()

    def test_experimental_warning_emitted(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Experimental warning is logged when run() starts."""
        from rbc.orchestration.longitudinal.functional import run

        empty_df = pl.DataFrame(
            {c: [] for c in ["sub", "ses", "datatype", "suffix", "space", "task"]}
        )
        with (
            caplog.at_level(logging.WARNING),
            patch("rbc.orchestration.longitudinal.functional.init_runner"),
            patch(
                "rbc.orchestration.longitudinal._iter.load_table", return_value=empty_df
            ),
        ):
            run(
                input_dirs=[tmp_path],
                output_dir=tmp_path,
                filters=Filters(),
            )
            assert any("experimental" in msg.lower() for msg in caplog.messages)


def _report_section() -> ReportSection:
    """Build a minimal passing ReportSection for wiring tests."""
    fake = Path("fake_workdir")
    return ReportSection(
        ses="baseline",
        task="rest",
        run=None,
        metrics=RegistrationQCMetrics(
            dice=0.9, jaccard=0.8, cross_corr=0.88, coverage=0.95
        ),
        passed=True,
        anat_mask=fake / "anat_mask.nii.gz",
        bold_mask=fake / "bold_mask.nii.gz",
        template=fake / "template.nii.gz",
        rms_rel=fake / "rel.rms",
    )


class TestResolveReportInputs:
    """Tests for the (template, rms_rel) resolution used by the report."""

    def test_template_prefers_task_grid(
        self,
        func_df: pl.DataFrame,
        tpl_df: pl.DataFrame,
        tmp_path: Path,
    ) -> None:
        """When a per-task template exists it is selected via ``res``."""
        pipe_ctx = RunContext(sub="01", ses="baseline", output_dir=tmp_path)
        func_q = pipe_ctx.bids(datatype=Datatype.FUNC, entities={"task": "rest"})
        tpl = Path("fake_workdir/template.nii.gz")
        rms = Path("fake_workdir/rel.rms")

        def _side_effect(*_args: object, **kwargs: object) -> Path:
            return rms if kwargs.get("suffix") == "motion" else tpl

        with patch("rbc.bids.query.find_file", side_effect=_side_effect) as mock_find:
            template, rms_rel = _resolve_report_inputs(
                pipe_ctx, func_q, func_df, tpl_df, "rest"
            )
        assert template == tpl
        assert rms_rel == rms
        entities = mock_find.call_args_list[0].kwargs.get("entities") or {}
        assert entities.get("res") == "rest"

    def test_template_falls_back_to_plain_t1w(
        self,
        func_df: pl.DataFrame,
        tpl_df: pl.DataFrame,
        tmp_path: Path,
    ) -> None:
        """When no per-task template matches, the plain T1w is used."""
        pipe_ctx = RunContext(sub="01", ses="baseline", output_dir=tmp_path)
        func_q = pipe_ctx.bids(datatype=Datatype.FUNC, entities={"task": "rest"})

        def _side_effect(*_args: object, **kwargs: object) -> Path | None:
            merged = {**kwargs, **(kwargs.get("entities") or {})}  # type: ignore[dict-item]
            if isinstance(merged.get("res"), str):
                return None
            if kwargs.get("suffix") == "motion":
                return Path("fake_workdir/rel.rms")
            return Path("fake_workdir/template.nii.gz")

        with patch("rbc.bids.query.find_file", side_effect=_side_effect):
            template, rms = _resolve_report_inputs(
                pipe_ctx, func_q, func_df, tpl_df, "rest"
            )
        assert template == Path("fake_workdir/template.nii.gz")
        assert rms == Path("fake_workdir/rel.rms")

    @staticmethod
    def _tpl_table(*res_labels: str | None) -> pl.DataFrame:
        """Longitudinal T1w rows, one per ``res`` label (None = plain T1w)."""
        paths = [
            "sub-01/ses-longitudinal/anat/sub-01_ses-longitudinal"
            + (f"_res-{res}" if res else "")
            + "_T1w.nii.gz"
            for res in res_labels
        ]
        n = len(res_labels)
        return pl.DataFrame(
            {
                "datatype": ["anat"] * n,
                "suffix": ["T1w"] * n,
                "ext": [".nii.gz"] * n,
                "sub": ["01"] * n,
                "ses": ["longitudinal"] * n,
                "res": list(res_labels),
                "root": ["/data"] * n,
                "path": paths,
            }
        )

    def _rms_table(self) -> pl.DataFrame:
        """A single native relative-RMS motion trace for task-rest."""
        return pl.DataFrame(
            {
                "datatype": ["func"],
                "suffix": ["motion"],
                "ext": [".rms"],
                "sub": ["01"],
                "ses": ["baseline"],
                "task": ["rest"],
                "desc": ["relsDisplacement"],
                "root": ["/data"],
                "path": ["sub-01/ses-baseline/func/rel.rms"],
            }
        )

    def test_fallback_ignores_other_task_grids(self, tmp_path: Path) -> None:
        """Without a grid for this task, the plain T1w wins over other grids."""
        pipe_ctx = RunContext(sub="01", ses="baseline", output_dir=tmp_path)
        func_q = pipe_ctx.bids(datatype=Datatype.FUNC, entities={"task": "rest"})
        tpl_df = self._tpl_table(None, "nback", "faces")

        template, _ = _resolve_report_inputs(
            pipe_ctx, func_q, self._rms_table(), tpl_df, "rest"
        )
        assert template.name == "sub-01_ses-longitudinal_T1w.nii.gz"

    def test_task_grid_selected_among_several(self, tmp_path: Path) -> None:
        """The matching per-task grid is chosen over the plain T1w."""
        pipe_ctx = RunContext(sub="01", ses="baseline", output_dir=tmp_path)
        func_q = pipe_ctx.bids(datatype=Datatype.FUNC, entities={"task": "rest"})
        tpl_df = self._tpl_table(None, "rest", "nback")

        template, _ = _resolve_report_inputs(
            pipe_ctx, func_q, self._rms_table(), tpl_df, "rest"
        )
        assert template.name == "sub-01_ses-longitudinal_res-rest_T1w.nii.gz"

    def test_ambiguous_task_grid_raises(self, tmp_path: Path) -> None:
        """Two grids for the same task are an error, not a silent fallback."""
        pipe_ctx = RunContext(sub="01", ses="baseline", output_dir=tmp_path)
        func_q = pipe_ctx.bids(datatype=Datatype.FUNC, entities={"task": "rest"})
        tpl_df = self._tpl_table(None, "rest", "rest")

        with pytest.raises(ValueError, match="Expected 0 or 1 match"):
            _resolve_report_inputs(pipe_ctx, func_q, self._rms_table(), tpl_df, "rest")


class TestGenerateSubjectReport:
    """Tests for per-subject report assembly and BIDS save."""

    def test_saved_under_ses_longitudinal(
        self,
        tmp_path: Path,
    ) -> None:
        """The report is saved under sub-XX/ses-longitudinal/func."""
        section = _report_section()
        src = tmp_path / "quality_report.html"
        src.write_text("<html></html>", encoding="utf-8")
        expected = (
            tmp_path
            / "sub-01"
            / "ses-longitudinal"
            / "func"
            / "sub-01_ses-longitudinal_space-longitudinal_QC.html"
        )
        with (
            patch(
                "rbc.orchestration.longitudinal.qc.generate_qc_report",
                return_value=src,
            ) as mock_gen,
            patch("rbc.bids.builder.shutil.copy2"),
        ):
            saved = generate_subject_report("01", tmp_path, sections=[section])

        # suffix=QC, extension=.html, no desc, under the longitudinal session.
        assert saved == expected
        assert saved.name == "sub-01_ses-longitudinal_space-longitudinal_QC.html"
        gen_kwargs = mock_gen.call_args.kwargs
        assert gen_kwargs["sub"] == "01"
        assert gen_kwargs["sessions"] == [section]

    def test_empty_sections_raises(self, tmp_path: Path) -> None:
        """A subject with no QC runs cannot produce a report."""
        with pytest.raises(ValueError, match="No QC sections"):
            generate_subject_report("01", tmp_path, sections=[])


# ---------------------------------------------------------------------------
# Per-subject report built from on-disk QC results
# ---------------------------------------------------------------------------

_SHAPE = (8, 8, 8)


def _write_mask(path: Path) -> Path:
    """Write a small cubic binary mask to *path*."""
    data = np.zeros(_SHAPE, dtype=np.float32)
    data[2:6, 2:6, 2:6] = 1
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.Nifti1Image(data, np.eye(4)).to_filename(str(path))
    return path


def _make_long_dataset(
    root: Path,
    sessions: tuple[str, ...] = ("test", "retest"),
    *,
    task: str = "rest",
    missing_rms: tuple[str, ...] = (),
) -> None:
    """Lay out the minimal on-disk inputs longitudinal QC and its report need.

    Per session: a native BOLD, native relative-RMS trace, and
    longitudinal-space anat and BOLD masks. Per subject: the longitudinal
    template plus its per-task grid.
    """
    tpl_ctx = RunContext(sub="01", ses="longitudinal", output_dir=root)
    tpl_q = tpl_ctx.bids(datatype=Datatype.ANAT)
    _write_mask(tpl_q.path(suffix="T1w"))
    _write_mask(tpl_q.path(suffix="T1w", res=task))
    for ses in sessions:
        ctx = RunContext(sub="01", ses=ses, output_dir=root)
        func_q = ctx.bids(datatype=Datatype.FUNC, entities={"task": task})
        _write_mask(func_q.path(suffix="bold"))
        _write_mask(
            func_q.derive(space="longitudinal").path(suffix="mask", desc="brain")
        )
        anat_long_q = ctx.bids(datatype=Datatype.ANAT).derive(space="longitudinal")
        _write_mask(anat_long_q.path(suffix="mask", desc="T1w"))
        if ses not in missing_rms:
            rms = func_q.path(
                suffix="motion", desc="relsDisplacement", extension=".rms"
            )
            np.savetxt(rms, np.linspace(0.0, 0.2, 9))
    tpl_ctx.ensure_dataset_description()


def _export_qc(root: Path, ses: str, *, dice: float, task: str = "rest") -> None:
    """Export a QC TSV for one session as a previous QC call would have."""
    ctx = RunContext(sub="01", ses=ses, output_dir=root)
    func_long = ctx.bids(datatype=Datatype.FUNC, entities={"task": task}).derive(
        space="longitudinal"
    )
    qc_file = write_longitudinal_qc_tsv(
        root.parent / f"qc_{ses}.tsv",
        sub="01",
        ses=ses,
        task=task,
        run=0,
        dice=dice,
        jaccard=0.5,
        coverage=0.5,
        cross_corr=0.5,
        passed=False,
    )
    export_longitudinal_qc(
        func_long,
        LongitudinalQCOutputs(
            dice=dice,
            jaccard=0.5,
            coverage=0.5,
            cross_corr=0.5,
            passed=False,
            qc_file=qc_file,
        ),
    )


def _report_path(root: Path) -> Path:
    return (
        root
        / "sub-01"
        / "ses-longitudinal"
        / "func"
        / "sub-01_ses-longitudinal_space-longitudinal_QC.html"
    )


class TestCollectReportSections:
    """Report sections are rebuilt from the exported QC results on disk."""

    def test_all_sessions_on_disk_are_collected(self, tmp_path: Path) -> None:
        """Every session's QC TSV becomes a section, with metrics from disk."""
        root = tmp_path / "deriv"
        _make_long_dataset(root)
        _export_qc(root, "test", dice=0.95)
        _export_qc(root, "retest", dice=0.4)

        sections = collect_report_sections("01", load_table(root), root)

        assert [(s.ses, s.task, s.run) for s in sections] == [
            ("retest", "rest", None),
            ("test", "rest", None),
        ]
        assert sections[0].metrics.dice == pytest.approx(0.4)
        assert not sections[0].passed
        assert (
            sections[0].template.name == "sub-01_ses-longitudinal_res-rest_T1w.nii.gz"
        )
        assert sections[0].rms_rel.suffix == ".rms"

    def test_missing_input_skips_only_that_section(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A run with a missing motion trace is left out with a warning."""
        root = tmp_path / "deriv"
        _make_long_dataset(root, missing_rms=("retest",))
        _export_qc(root, "test", dice=0.95)
        _export_qc(root, "retest", dice=0.95)

        with caplog.at_level(logging.WARNING):
            sections = collect_report_sections("01", load_table(root), root)

        assert [s.ses for s in sections] == ["test"]
        assert any(
            "ses-retest" in rec.getMessage() and rec.levelno == logging.WARNING
            for rec in caplog.records
        )


class TestWriteSubjectReports:
    """Best-effort per-subject report writing."""

    def test_one_failing_subject_does_not_block_others(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A rendering error is logged with a traceback; others still save."""
        saved = tmp_path / "sub-02.html"

        def _generate(sub: str, *_args: object, **_kwargs: object) -> Path:
            if sub == "01":
                raise RuntimeError("boom")
            return saved

        with (
            caplog.at_level(logging.WARNING),
            patch("rbc.orchestration.longitudinal.qc.load_table"),
            patch(
                "rbc.orchestration.longitudinal.qc.collect_report_sections",
                return_value=[_report_section()],
            ),
            patch(
                "rbc.orchestration.longitudinal.qc.generate_subject_report",
                side_effect=_generate,
            ),
        ):
            result = write_subject_reports(["01", "02"], [tmp_path], tmp_path)

        assert result == [saved]
        failures = [r for r in caplog.records if "sub-01" in r.getMessage()]
        assert failures
        assert failures[0].levelno == logging.WARNING
        assert failures[0].exc_info is not None

    def test_no_sections_skips_report(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A subject without reportable QC results is skipped, not raised."""
        with (
            caplog.at_level(logging.WARNING),
            patch("rbc.orchestration.longitudinal.qc.load_table"),
            patch(
                "rbc.orchestration.longitudinal.qc.collect_report_sections",
                return_value=[],
            ),
            patch(
                "rbc.orchestration.longitudinal.qc.generate_subject_report"
            ) as mock_gen,
        ):
            assert write_subject_reports(["01"], [tmp_path], tmp_path) == []
        mock_gen.assert_not_called()
        assert any("sub-01" in msg for msg in caplog.messages)

    def test_no_subjects_skips_indexing(self, tmp_path: Path) -> None:
        """Nothing was QC'd, so nothing is indexed or written."""
        with patch("rbc.orchestration.longitudinal.qc.load_table") as mock_load:
            assert write_subject_reports([], [tmp_path], tmp_path) == []
        mock_load.assert_not_called()


class TestLongitudinalQcRunReport:
    """End-to-end ``qc.run`` on a tiny synthetic derivatives dataset."""

    def test_filtered_rerun_keeps_other_sessions(self, tmp_path: Path) -> None:
        """A --session-label rerun still reports (and fails on) other sessions."""
        from rbc.orchestration.longitudinal.qc import run

        root = tmp_path / "deriv"
        _make_long_dataset(root)
        # ses-retest was QC'd earlier and failed; only ses-test is rerun now.
        _export_qc(root, "retest", dice=0.4)

        with patch("rbc.orchestration.longitudinal.qc.init_runner"):
            run([root], root, filters=Filters(session_label=["test"]))

        html = _report_path(root).read_text(encoding="utf-8")
        assert "ses-retest" in html
        assert "ses-test" in html
        assert "QC FAILED" in html

    def test_missing_report_input_still_writes_report(self, tmp_path: Path) -> None:
        """A session with a missing motion trace drops out of the report only."""
        from rbc.orchestration.longitudinal.qc import run

        root = tmp_path / "deriv"
        _make_long_dataset(root, missing_rms=("retest",))

        with patch("rbc.orchestration.longitudinal.qc.init_runner"):
            run([root], root, filters=Filters())

        html = _report_path(root).read_text(encoding="utf-8")
        assert "ses-test" in html
        assert "ses-retest" not in html
        assert "QC PASSED" in html

"""Unit tests for QC orchestration -- logging behaviour."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

if TYPE_CHECKING:
    from collections.abc import Generator

import polars as pl
import pytest

from rbc.core.qc.xcp import XCPQCMetrics
from rbc.orchestration import Filters
from rbc.workflows.qc import QCOutputs


def _mock_qc_outputs(
    *, regressor: str = "36-parameter", passed: bool = True
) -> QCOutputs:
    return QCOutputs(
        metrics={regressor: Mock(spec=XCPQCMetrics)},
        qc_file={regressor: Path("fake_workdir") / "qc.tsv"},
        passed=passed,
    )


@pytest.fixture
def sample_dataframe() -> pl.DataFrame:
    """Single MNI-space preprocessed BOLD run for QC tests."""
    return pl.DataFrame(
        {
            "datatype": ["func"],
            "suffix": ["bold"],
            "desc": ["preproc"],
            "space": ["MNI152NLin6Asym"],
            "sub": ["01"],
            "ses": ["baseline"],
            "task": ["rest"],
            "run": [None],
            "acq": [None],
            "dir": [None],
            "echo": [None],
            "part": [None],
            "rec": [None],
            "ext": [".nii.gz"],
            "root": ["/data"],
            "path": [
                "sub-01/ses-baseline/func/"
                "sub-01_ses-baseline_task-rest_space-MNI_bold.nii.gz"
            ],
        }
    )


@contextmanager
def _patch_qc_run(
    df: pl.DataFrame,
    *,
    qc_passed: bool = True,
) -> Generator[tuple[Mock, Mock], None, None]:
    """Patch external calls made by orchestration.qc.run().

    Yields:
        Tuple of the ``generate_qc_report`` and ``RunContext`` mocks.
    """
    with (
        patch("rbc.orchestration.qc.init_runner"),
        patch(
            "rbc.orchestration.qc.load_table",
            side_effect=[df, *([df] * 100)],
        ),
        patch(
            "rbc.bids.query.find_file",
            return_value=Path("fake_workdir/file.nii.gz"),
        ),
        patch(
            "rbc.orchestration.qc.single_session_qc",
            return_value=_mock_qc_outputs(passed=qc_passed),
        ),
        patch("rbc.orchestration.qc.RunContext") as mock_ctx_cls,
        patch(
            "rbc.orchestration.qc.generate_qc_report",
            return_value=Path("fake_workdir/quality_report.html"),
        ) as mock_report,
    ):
        mock_ctx_cls.return_value = Mock(sub="01", ses="baseline")
        yield mock_report, mock_ctx_cls


class TestQCLogging:
    """Tests for QC PASSED/FAILED logging in orchestration.qc.run()."""

    def test_passed_status_logged(
        self,
        sample_dataframe: pl.DataFrame,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """PASSED is logged when QC outputs indicate the run passed."""
        from rbc.orchestration.qc import run

        with (
            caplog.at_level(logging.INFO),
            _patch_qc_run(sample_dataframe, qc_passed=True),
        ):
            run(
                output_dir=tmp_path,
                filters=Filters(
                    participant_label=["01"],
                    session_label=["baseline"],
                    task="rest",
                ),
                regressors=["36-parameter"],
                start_tr=2,
            )
            assert any("PASSED" in msg for msg in caplog.messages)

    def test_failed_status_logged(
        self,
        sample_dataframe: pl.DataFrame,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """FAILED is logged when QC outputs indicate the run failed."""
        from rbc.orchestration.qc import run

        with (
            caplog.at_level(logging.INFO),
            _patch_qc_run(sample_dataframe, qc_passed=False),
        ):
            run(
                output_dir=tmp_path,
                filters=Filters(
                    participant_label=["01"],
                    session_label=["baseline"],
                    task="rest",
                ),
                regressors=["36-parameter"],
                start_tr=2,
            )
            assert any("FAILED" in msg for msg in caplog.messages)


class TestQcReportWiring:
    """Tests for HTML report generation in orchestration.qc.run()."""

    def test_report_generated_and_saved_as_bids_html(
        self,
        sample_dataframe: pl.DataFrame,
        tmp_path: Path,
    ) -> None:
        """generate_qc_report runs once and the HTML is saved with suffix QC."""
        from rbc.orchestration.qc import run

        with _patch_qc_run(sample_dataframe) as (mock_report, mock_ctx):
            run(
                output_dir=tmp_path,
                filters=Filters(
                    participant_label=["01"],
                    session_label=["baseline"],
                    task="rest",
                ),
                regressors=["36-parameter"],
                start_tr=2,
            )
            mock_report.assert_called_once()
            func_mni = mock_ctx.return_value.bids.return_value.derive.return_value
            html_saves = [
                call
                for call in func_mni.save.call_args_list
                if call.kwargs.get("suffix") == "QC"
            ]
            assert len(html_saves) == 1
            assert html_saves[0].args[0] == Path("fake_workdir/quality_report.html")
            assert html_saves[0].kwargs["extension"] == ".html"
            assert "desc" not in html_saves[0].kwargs


class TestWriteQcReport:
    """The report is best-effort: failures are logged, not raised."""

    def test_render_failure_is_logged_not_raised(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A rendering error returns None and does not save anything."""
        from rbc.orchestration.qc import write_qc_report

        func_mni = Mock()
        with (
            patch(
                "rbc.orchestration.qc.generate_qc_report",
                side_effect=IndexError("boom"),
            ),
            patch("rbc.orchestration.qc.generate_exec_folder", return_value=tmp_path),
            caplog.at_level(logging.WARNING),
        ):
            result = write_qc_report(
                func_mni,
                _mock_qc_outputs(passed=True),
                sub="01",
                ses="baseline",
                task="rest",
                run=1,
                regressors=["36-parameter"],
                cleaned_bold={"36-parameter": tmp_path / "bold.nii.gz"},
                template_brain_mask=tmp_path / "m.nii.gz",
                bold_mask=tmp_path / "b.nii.gz",
                brain_mask=tmp_path / "a.nii.gz",
                bold_to_anat_matrix=tmp_path / "x.mat",
                motion_params=tmp_path / "m.1D",
                rms_rel=tmp_path / "r.rms",
                mni_brain_mask=tmp_path / "mni.nii.gz",
                func_template=tmp_path / "t.nii.gz",
            )
        assert result is None
        func_mni.save.assert_not_called()
        assert any("QC report failed" in msg for msg in caplog.messages)


_RESOLVED_KEYS = (
    "cleaned_bold",
    "template_brain_mask",
    "bold_mask",
    "brain_mask",
    "bold_to_anat_matrix",
    "motion_params",
    "rms_rel",
)


def _run_vmhc(output_dir: Path) -> None:
    from rbc.orchestration.qc import run

    run(
        output_dir=output_dir,
        filters=Filters(participant_label=["01"], session_label=["baseline"]),
        regressors=["36-parameter"],
        start_tr=2,
        vmhc=True,
    )


def test_vmhc_passed_to_resolve(sample_dataframe: pl.DataFrame, tmp_path: Path) -> None:
    """The vmhc flag reaches input resolution."""
    with (
        _patch_qc_run(sample_dataframe),
        patch(
            "rbc.orchestration.qc.resolve_qc",
            return_value=dict.fromkeys(_RESOLVED_KEYS, Path("fake")),
        ) as resolve,
        patch("rbc.orchestration.qc.export_qc"),
        patch("rbc.orchestration.qc.write_qc_report"),
    ):
        _run_vmhc(tmp_path)

    assert resolve.call_args.kwargs["vmhc"] is True


def test_missing_input_fails_before_any_qc(
    sample_dataframe: pl.DataFrame, tmp_path: Path
) -> None:
    """A later run's missing input raises before QC is computed for any run."""
    two_runs = pl.concat(
        [
            sample_dataframe.with_columns(run=pl.lit(i), path=pl.lit(f"run-{i}"))
            for i in (1, 2)
        ],
        how="vertical_relaxed",
    )
    with (
        _patch_qc_run(two_runs),
        patch("rbc.orchestration.qc.single_session_qc") as mock_qc,
        patch(
            "rbc.orchestration.qc.resolve_qc",
            side_effect=[{}, FileNotFoundError("missing")],
        ),
        pytest.raises(FileNotFoundError),
    ):
        _run_vmhc(tmp_path)

    mock_qc.assert_not_called()

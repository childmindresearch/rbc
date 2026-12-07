"""Unit tests for metrics orchestration -- input resolution and VMHC."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import polars as pl
import pytest

from rbc.orchestration import Filters
from rbc.orchestration.metrics import run

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

_MODULE = "rbc.orchestration.metrics"

_DF = pl.DataFrame(
    {
        "sub": ["01", "02"],
        "ses": ["baseline", "baseline"],
        "datatype": ["func", "func"],
        "suffix": ["bold", "bold"],
        "desc": ["preproc", "preproc"],
        "space": ["MNI152NLin6Asym", "MNI152NLin6Asym"],
        "task": ["rest", "rest"],
    }
)


@pytest.fixture
def mocks() -> Generator[Mock, None, None]:
    """Patch table loading, resolution, the workflow and export."""
    root = Mock()
    root.discover.return_value = [Mock(entities={"task": "rest"})]
    root.resolve.return_value = {}
    with (
        patch(f"{_MODULE}.init_runner"),
        patch(f"{_MODULE}.load_table", return_value=_DF),
        patch(f"{_MODULE}.discover_derivative_runs", root.discover),
        patch(f"{_MODULE}.resolve_metrics", root.resolve),
        patch(f"{_MODULE}.single_session_metrics", root.workflow),
        patch(f"{_MODULE}.export_metrics", root.export),
        patch(f"{_MODULE}.RunContext"),
    ):
        yield root


def _run(output_dir: Path, *, vmhc: bool) -> None:
    run(
        output_dir,
        filters=Filters(participant_label=[], session_label=[], task=None),
        regressors=["36-parameter"],
        atlas_files={},
        fwhm=6.0,
        tr=2.0,
        vmhc=vmhc,
    )


def _inputs(tmp_path: Path, *, vmhc: bool) -> dict[str, Path]:
    keys = ["template_brain_mask", "regressed_bold", "cleaned_bold"]
    if vmhc:
        keys += ["sym_brain_mask", "sym_cleaned_bold"]
    return {key: tmp_path / f"{key}.nii.gz" for key in keys}


@pytest.mark.parametrize("vmhc", [True, False])
def test_symmetric_inputs_reach_workflow(
    mocks: Mock, tmp_path: Path, *, vmhc: bool
) -> None:
    """The workflow gets the symmetric inputs only with vmhc."""
    resolved = _inputs(tmp_path, vmhc=vmhc)
    mocks.resolve.return_value = resolved

    _run(tmp_path, vmhc=vmhc)

    assert mocks.resolve.call_args.kwargs["vmhc"] is vmhc
    kwargs = mocks.workflow.call_args.kwargs
    assert kwargs["vmhc"] is vmhc
    assert kwargs["sym_cleaned_bold"] == resolved.get("sym_cleaned_bold")
    assert kwargs["sym_brain_mask"] == resolved.get("sym_brain_mask")


def test_missing_input_fails_before_processing(mocks: Mock, tmp_path: Path) -> None:
    """Every missing input is reported and nothing is processed."""
    mocks.resolve.side_effect = [
        FileNotFoundError("first"),
        FileNotFoundError("second"),
    ]

    with pytest.raises(FileNotFoundError) as err:
        _run(tmp_path, vmhc=True)

    assert "first" in str(err.value)
    assert "second" in str(err.value)
    mocks.workflow.assert_not_called()
    mocks.export.assert_not_called()

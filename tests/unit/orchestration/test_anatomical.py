"""Unit tests for the anatomical orchestration module."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import Mock, patch

import pytest

from rbc.bids.anatomical import AnatomicalRun
from rbc.context import RunContext
from rbc.orchestration.anatomical import process_session

if TYPE_CHECKING:
    from pathlib import Path


def _process(tmp_path: Path, **kwargs: Any) -> tuple[Mock, Mock]:  # noqa: ANN401
    """Run process_session with all heavy calls patched."""
    pipe_ctx = RunContext(sub="01", ses="baseline", output_dir=tmp_path / "out")
    anat_run = AnatomicalRun(path=tmp_path / "t1w.nii.gz", entities={})
    with (
        patch(
            "rbc.orchestration.anatomical.discover_anatomical",
            return_value=[anat_run],
        ),
        patch("rbc.orchestration.anatomical.log_image_summary"),
        patch("rbc.orchestration.anatomical.single_session_preprocess") as preprocess,
        patch("rbc.orchestration.anatomical.export_anatomical") as export,
    ):
        process_session(Mock(), pipe_ctx, **kwargs)
    return preprocess, export


class TestProcessSessionVmhc:
    """Tests for the vmhc option on process_session."""

    @pytest.mark.parametrize("enabled", [True, False])
    def test_vmhc_forwarded_to_workflow(self, tmp_path: Path, *, enabled: bool) -> None:
        """The vmhc flag reaches single_session_preprocess."""
        preprocess, _ = _process(tmp_path, vmhc=enabled)
        assert preprocess.call_args.kwargs["vmhc"] is enabled

    def test_vmhc_defaults_off(self, tmp_path: Path) -> None:
        """VMHC is disabled when not requested."""
        preprocess, _ = _process(tmp_path)
        assert preprocess.call_args.kwargs["vmhc"] is False

    def test_outputs_exported(self, tmp_path: Path) -> None:
        """Workflow outputs are passed to the exporter."""
        preprocess, export = _process(tmp_path)
        export.assert_called_once()
        assert export.call_args.args[1] is preprocess.return_value

"""Unit tests for the VMHC command construction."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from rbc.core.metrics import vmhc


def test_tcorrelate_options_precede_datasets() -> None:
    """AFNI ignores options placed after the datasets."""
    with patch.object(vmhc.niwrap, "get_global_runner") as get_runner:
        execution = get_runner.return_value.start_execution.return_value
        execution.input_file.side_effect = str

        result = vmhc._tcorrelate(Path("x.nii.gz"), Path("y.nii.gz"))

    cargs = execution.run.call_args.args[0]
    assert cargs == [
        "3dTcorrelate",
        "-pearson",
        "-polort",
        "-1",
        "-prefix",
        "vmhc.nii.gz",
        "x.nii.gz",
        "y.nii.gz",
    ]
    assert result is execution.output_file.return_value

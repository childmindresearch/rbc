"""Unit tests for the QC workflow -- normalization overlap and VMHC."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import nibabel as nib
import numpy as np
import polars as pl
import pytest

from rbc.workflows.qc import _norm_overlap, single_session_qc

if TYPE_CHECKING:
    from pathlib import Path


def _save(path: Path, data: np.ndarray, zoom: float = 1.0) -> Path:
    """Save an array as a NIfTI with isotropic voxels."""
    affine = np.diag([zoom, zoom, zoom, 1.0])
    affine[:3, 3] = (zoom - 1) / 2  # keep grids of different zoom aligned
    nib.nifti1.Nifti1Image(data.astype(np.float32), affine).to_filename(path)
    return path


def _slab(start: int, stop: int, size: int = 8) -> np.ndarray:
    """Cube volume with voxels set between two planes."""
    data = np.zeros((size, size, size))
    data[start:stop] = 1
    return data


@pytest.mark.parametrize(
    ("ref_slab", "dice"), [((0, 4), 1.0), ((2, 6), 0.5)], ids=["same", "partial"]
)
def test_norm_overlap(tmp_path: Path, ref_slab: tuple[int, int], dice: float) -> None:
    """Overlap is computed between the mask and the reference."""
    mask = _save(tmp_path / "mask.nii.gz", _slab(0, 4))
    # Non-binary intensities, as in a skull-stripped template
    ref = _save(tmp_path / "ref.nii.gz", _slab(*ref_slab) * 100)

    assert _norm_overlap(mask, ref).dice == pytest.approx(dice)


def test_norm_overlap_resamples_reference(tmp_path: Path) -> None:
    """A reference on a different grid is resampled to the mask grid."""
    # The same central cube on a 1 mm and a 2 mm grid, clear of the edges
    fine = np.zeros((8, 8, 8))
    fine[2:6, 2:6, 2:6] = 1
    coarse = np.zeros((4, 4, 4))
    coarse[1:3, 1:3, 1:3] = 1
    mask = _save(tmp_path / "mask.nii.gz", fine)
    ref = _save(tmp_path / "ref.nii.gz", coarse, zoom=2.0)

    assert _norm_overlap(mask, ref).dice == pytest.approx(1.0)


@pytest.mark.parametrize("vmhc", [True, False])
def test_sym_qc_file(tmp_path: Path, *, vmhc: bool) -> None:
    """The symmetric TSV is written only with a mask and never gates pass/fail."""
    n_vols = 6
    rng = np.random.default_rng(0)
    bold = _save(tmp_path / "bold.nii.gz", rng.random((8, 8, 8, n_vols)))
    mask = _save(tmp_path / "mask.nii.gz", _slab(0, 4))
    # No overlap with the symmetric reference
    sym_mask = _save(tmp_path / "sym_mask.nii.gz", _slab(4, 8))
    motion = tmp_path / "motion.1D"
    np.savetxt(motion, np.zeros((n_vols, 6)))
    rms = tmp_path / "rel.rms"
    np.savetxt(rms, np.full(n_vols - 1, 0.01))

    with (
        patch("rbc.workflows.qc.generate_exec_folder", return_value=tmp_path),
        patch("rbc.workflows.qc.fsl.flirt", return_value=Mock(out_file=mask)),
        patch("rbc.workflows.qc.SYMMETRIC_TEMPLATES", Mock(brain_2mm=mask)),
    ):
        outputs = single_session_qc(
            template_bold=bold,
            cleaned_bold={"36-parameter": bold},
            motion_params=motion,
            rms_rel=rms,
            bold_mask=mask,
            brain_mask=mask,
            bold_to_anat_matrix=tmp_path / "bold2anat.txt",
            template_brain_mask=mask,
            sub="01",
            ses="",
            task="rest",
            run=1,
            mni_brain_mask_2mm=mask,
            sym_brain_mask=sym_mask if vmhc else None,
        )

    assert outputs.passed
    if not vmhc:
        assert outputs.sym_qc_file is None
        return
    assert outputs.sym_qc_file is not None
    table = pl.read_csv(outputs.sym_qc_file, separator="\t")
    assert table.columns == [
        "sub",
        "ses",
        "task",
        "run",
        "space",
        "normDice",
        "normJaccard",
        "normCrossCorr",
        "normCoverage",
    ]
    assert table["space"][0] == "MNI152NLin6Sym"
    assert table["normDice"][0] == 0

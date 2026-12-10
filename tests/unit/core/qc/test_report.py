"""Unit tests for rbc.core.qc.report."""

from __future__ import annotations

import base64
import re
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pytest

from rbc.core.qc.dvars import DVARSQCMetrics
from rbc.core.qc.motion import MotionQCMetrics
from rbc.core.qc.registration import RegistrationQCMetrics
from rbc.core.qc.report import (
    N_CARPET_VOXELS,
    N_SLICES,
    ORIENTATIONS,
    Overlay,
    ReportSection,
    _build_mosaic,
    _mosaic_slices,
    _warp_mask,
    carpet_matrix,
    figure_to_svg,
    generate_qc_report,
    overlap_overlays,
    render_lightbox,
    render_timeseries,
    resample_to_grid,
    summary_html,
)
from rbc.core.qc.xcp import XCPQCMetrics, generate_xcp_qc

if TYPE_CHECKING:
    from pathlib import Path

_SHAPE3 = (16, 16, 16)
_N_VOLS = 20
_SVG_PREFIX = b"<?xml"


def _write_nifti(
    path: Path,
    data: np.ndarray,
    spacing: float = 2.0,
    affine: np.ndarray | None = None,
) -> Path:
    """Write *data* to *path* as a float32 NIfTI."""
    if affine is None:
        affine = np.diag([spacing, spacing, spacing, 1.0])
    nib.Nifti1Image(data.astype(np.float32), affine).to_filename(str(path))
    return path


def _sphere() -> np.ndarray:
    """Return a spherical mask on the test grid."""
    n = _SHAPE3[0]
    xx, yy, zz = np.mgrid[0:n, 0:n, 0:n]
    d2 = (xx - n / 2) ** 2 + (yy - n / 2) ** 2 + (zz - n / 2) ** 2
    return (d2 < (n / 2) ** 2).astype(np.float32)


@pytest.fixture
def qc_dataset(tmp_path: Path) -> dict[str, Path]:
    """Create the synthetic NIfTI/text inputs consumed by the report."""
    rng = np.random.default_rng(42)
    sphere = _sphere()
    dataset: dict[str, Path] = {
        "brain_mask": _write_nifti(tmp_path / "brain_mask.nii.gz", sphere),
        "bold_mask": _write_nifti(tmp_path / "bold_mask.nii.gz", sphere, spacing=2.5),
        "template_brain_mask": _write_nifti(
            tmp_path / "template_brain_mask.nii.gz", sphere
        ),
        "func_template": _write_nifti(
            tmp_path / "func_template.nii.gz", rng.random(_SHAPE3) * 100
        ),
        "cleaned_36": _write_nifti(
            tmp_path / "cleaned_36.nii.gz", rng.random((*_SHAPE3, _N_VOLS)) * 10
        ),
        "cleaned_acomp": _write_nifti(
            tmp_path / "cleaned_acomp.nii.gz", rng.random((*_SHAPE3, _N_VOLS)) * 10
        ),
    }
    xfm = tmp_path / "xfm.txt"
    np.savetxt(xfm, np.eye(4))
    dataset["xfm"] = xfm
    motion_params = tmp_path / "motion.1D"
    np.savetxt(motion_params, rng.random((_N_VOLS, 6)) * 0.1)
    dataset["motion_params"] = motion_params
    rms_rel = tmp_path / "rel.rms"
    np.savetxt(rms_rel, rng.random(_N_VOLS - 1) * 0.1)
    dataset["rms_rel"] = rms_rel
    return dataset


def _metrics(regressor: str) -> XCPQCMetrics:
    """Build a passing-quality XCP metrics row for *regressor*."""
    return generate_xcp_qc(
        sub="01",
        ses="baseline",
        task="rest",
        run=1,
        desc="RBC",
        regressors=regressor,
        space="MNI152NLin2009CAsym",
        motion=MotionQCMetrics(0.05, 0.03, 0.1, 1),
        dvars_init=DVARSQCMetrics(1.2, 0.2),
        dvars_final=DVARSQCMetrics(1.0, 0.1),
        n_vols_removed=2,
        coreg=RegistrationQCMetrics(0.90, 0.82, 0.88, 0.95),
        norm=RegistrationQCMetrics(0.85, 0.75, 0.85, 0.90),
    )


def _generate(
    qc_dataset: dict[str, Path],
    tmp_path: Path,
    *,
    sub: str = "01",
    passed: bool = True,
    n_sections: int = 2,
    func_template: Path | None = None,
    mni_brain_mask: Path | None = None,
) -> Path:
    """Render a report from the synthetic dataset and return the HTML path."""
    sections = [
        ReportSection(
            regressor="36-parameter",
            metrics=_metrics("36-parameter"),
            passed=passed,
            cleaned_bold=qc_dataset["cleaned_36"],
        )
    ]
    if n_sections == 2:
        sections.append(
            ReportSection(
                regressor="aCompCor",
                metrics=_metrics("aCompCor"),
                passed=not passed,
                cleaned_bold=qc_dataset["cleaned_acomp"],
            )
        )
    out = tmp_path / "out" / "report.html"
    generate_qc_report(
        sub=sub,
        ses="baseline",
        task="rest",
        run=1,
        sections=sections,
        template_brain_mask=qc_dataset["template_brain_mask"],
        bold_mask=qc_dataset["bold_mask"],
        brain_mask=qc_dataset["brain_mask"],
        bold_to_anat_matrix=qc_dataset["xfm"],
        motion_params=qc_dataset["motion_params"],
        rms_rel=qc_dataset["rms_rel"],
        out_path=out,
        mni_brain_mask=mni_brain_mask or qc_dataset["template_brain_mask"],
        func_template=func_template or qc_dataset["func_template"],
    )
    return out


class TestGenerateQcReport:
    """End-to-end rendering of the HTML report on synthetic data."""

    def test_report_written_and_complete(
        self, qc_dataset: dict[str, Path], tmp_path: Path
    ) -> None:
        """HTML exists with all sections, thresholds, and valid SVGs."""
        out = _generate(qc_dataset, tmp_path)
        assert out.exists()
        html = out.read_text(encoding="utf-8")
        for needle in (
            "Summary",
            "Median framewise displacement",
            "Normalization cross-correlation",
            "coregistration",
            "normalization",
            "Motion and signal over time",
            "36-parameter",
            "aCompCor",
            "0.2",
            "0.8",
            "Dice",
            "Jaccard",
            "Cross-correlation",
            "Coverage",
            "Mean DVARS",
            "QC FAILED",
        ):
            assert needle in html, needle
        svgs = re.findall(r"data:image/svg\+xml;base64,([A-Za-z0-9+/=]+)", html)
        # Two registration panels + one timeseries figure (carpets included).
        assert len(svgs) == 3
        assert base64.b64decode(svgs[0])[:5] == _SVG_PREFIX
        assert "http://" not in html
        assert "https://" not in html
        # Only the report file is written to the output directory.
        assert {p.name for p in out.parent.iterdir()} == {"report.html"}

    def test_single_regressor_report(
        self, qc_dataset: dict[str, Path], tmp_path: Path
    ) -> None:
        """A single-regressor report has the same three figures."""
        html = _generate(qc_dataset, tmp_path, n_sections=1).read_text(encoding="utf-8")
        assert len(re.findall(r"data:image/svg\+xml;base64,", html)) == 3
        assert "aCompCor" not in html

    def test_passed_banner(self, qc_dataset: dict[str, Path], tmp_path: Path) -> None:
        """All-pass sections produce the PASSED banner."""
        html = _generate(qc_dataset, tmp_path, passed=True, n_sections=1).read_text(
            encoding="utf-8"
        )
        assert "QC PASSED" in html

    def test_failed_banner(self, qc_dataset: dict[str, Path], tmp_path: Path) -> None:
        """Any failed section produces the FAILED banner."""
        # Two sections with one failing (section 2 is the inverse of section 1).
        html = _generate(qc_dataset, tmp_path, passed=True).read_text(encoding="utf-8")
        assert "QC FAILED" in html

    def test_template_on_other_grid(
        self, qc_dataset: dict[str, Path], tmp_path: Path
    ) -> None:
        """Background and MNI mask on another grid are resampled, not indexed.

        The template-space BOLD mask is 16^3 at 2 mm; the background is 8^3
        at 4 mm and the MNI mask matches the shape but not the voxel size,
        so slice indices taken on one grid would be wrong (or out of range)
        on the others.
        """
        rng = np.random.default_rng(1)
        coarse = _write_nifti(
            tmp_path / "coarse_template.nii.gz", rng.random((8, 8, 8)) * 100, 4.0
        )
        shifted_mask = _write_nifti(
            tmp_path / "shifted_mask.nii.gz", _sphere(), spacing=3.0
        )
        out = _generate(
            qc_dataset,
            tmp_path,
            func_template=coarse,
            mni_brain_mask=shifted_mask,
        )
        assert "Normalization" in out.read_text(encoding="utf-8")

    def test_single_volume_motion_files(
        self, qc_dataset: dict[str, Path], tmp_path: Path
    ) -> None:
        """A one-row motion file (1-D after loadtxt) still renders."""
        np.savetxt(qc_dataset["motion_params"], np.zeros((1, 6)))
        np.savetxt(qc_dataset["rms_rel"], np.zeros(1))
        assert _generate(qc_dataset, tmp_path, n_sections=1).exists()

    def test_labels_are_html_escaped(
        self, qc_dataset: dict[str, Path], tmp_path: Path
    ) -> None:
        """Subject labels cannot inject raw HTML into the report."""
        html = _generate(
            qc_dataset, tmp_path, sub="01<script>alert(1)</script>"
        ).read_text(encoding="utf-8")
        assert "<script>alert(1)</script>" not in html
        assert "&lt;script&gt;" in html


class TestSharedUtilities:
    """Direct checks on the public rendering primitives."""

    def test_figure_to_svg(self) -> None:
        """figure_to_svg returns a decodable base64 SVG data URI."""
        fig = plt.figure()
        fig.add_subplot(1, 1, 1).plot([1, 2], [3, 4])
        uri = figure_to_svg(fig)
        assert uri.startswith("data:image/svg+xml;base64,")
        assert base64.b64decode(uri.split(",", 1)[1])[:5] == _SVG_PREFIX

    def test_summary_shows_each_criterion(self, tmp_path: Path) -> None:
        """Each pass criterion gets its own row with value and result."""
        section = ReportSection(
            regressor="36-parameter",
            metrics=_metrics("36-parameter"),
            passed=False,
            cleaned_bold=tmp_path / "unused.nii.gz",
        )
        html = summary_html([section], median_fd=0.35)
        fd_row = re.search(r"<tr><td>Median framewise.*?</tr>", html)
        cc_row = re.search(r"<tr><td>Normalization cross.*?</tr>", html)
        assert fd_row is not None
        assert cc_row is not None
        assert "0.350 mm" in fd_row.group(0)
        assert 'class="fail"' in fd_row.group(0)
        assert 'class="pass"' in cc_row.group(0)

    def test_render_lightbox_with_overlay(self) -> None:
        """render_lightbox draws a background mosaic plus a mask overlay."""
        fig = plt.figure()
        data = _sphere()
        render_lightbox(
            fig.add_subplot(1, 1, 1),
            data,
            overlays=[Overlay(data, "#ffb74d", outline=0.9, label="mask")],
            title="overlay",
        )
        uri = figure_to_svg(fig)
        assert base64.b64decode(uri.split(",", 1)[1])[:5] == _SVG_PREFIX

    def test_warp_mask_fsl_internal_units(self, tmp_path: Path) -> None:
        """A FSL .mat (internal voxel units) lands the blob in T1w space.

        FSL matrices map in->ref voxels in FSL's spacing-scaled, radiological
        internal coordinates -- they are NOT RAS world affines. This catches
        the regression of treating the .mat as a world-mm matrix, which would
        place the blob at the wrong location (or out of volume).
        """
        bold_affine = np.array(
            [[-2, 0, 0, 40], [0, 2, 0, -40], [0, 0, 2, -40], [0, 0, 0, 1]],
            dtype=float,
        )
        t1w_affine = np.array(
            [[-1, 0, 0, 50], [0, 1, 0, -50], [0, 0, 1, -50], [0, 0, 0, 1]],
            dtype=float,
        )
        mask = np.zeros((16, 16, 16), dtype=np.float32)
        mask[8, 8, 8] = 1.0
        bold_mask = _write_nifti(
            tmp_path / "bold_mask.nii.gz", mask, affine=bold_affine
        )
        brain_mask = _write_nifti(
            tmp_path / "brain_mask.nii.gz", np.zeros((48, 48, 48)), affine=t1w_affine
        )
        # World transform BOLD->T1w is a +10 mm x-shift; the equivalent FSL
        # internal matrix (in->ref, spacing-scaled coordinates) is:
        xfm = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 10], [0, 0, 1, 10], [0, 0, 0, 1]], dtype=float
        )
        xfm_path = tmp_path / "xfm.txt"
        np.savetxt(xfm_path, xfm)

        warped = _warp_mask(bold_mask, brain_mask, xfm_path)
        # Blob world (24, -24, -24) + 10 mm x -> (34, -24, -24) -> index (16, 26, 26).
        assert warped[16, 26, 26] > 0.5
        # Misreading the .mat as a RAS world affine lands at (26, 36, 36).
        assert warped[26, 36, 36] == 0

    def test_mosaic_has_one_row_per_orientation(self) -> None:
        """The mosaic stacks axial, coronal, and sagittal rows of N slices."""
        data = _sphere()
        slices = _mosaic_slices(data, N_SLICES)
        assert {len(v) for v in slices.values()} == {N_SLICES}
        mosaic, centers = _build_mosaic(data, slices)
        assert len(centers) == len(ORIENTATIONS)
        # Display order is top-down; origin="lower" puts axial highest.
        assert centers == sorted(centers, reverse=True)
        assert mosaic.shape[0] > max(centers)

    def test_overlap_overlays_partition_the_union(self) -> None:
        """Moving-only, reference-only, and overlap are disjoint and complete."""
        moving = np.zeros(_SHAPE3)
        moving[2:10] = 1
        reference = np.zeros(_SHAPE3)
        reference[6:14] = 1
        only_mov, only_ref, both = overlap_overlays(
            moving, reference, moving_label="Subject", reference_label="Template"
        )
        assert only_mov.label == "Subject only"
        assert only_ref.label == "Template only"
        assert both.label == "Both"
        total = only_mov.mask + only_ref.mask + both.mask
        np.testing.assert_array_equal(total, np.maximum(moving, reference))
        assert both.mask[6:10].all()
        assert not both.mask[2:6].any()

    def test_resample_to_grid_same_grid_is_noop(self) -> None:
        """An image already on the reference grid is returned unchanged."""
        img = nib.Nifti1Image(_sphere(), np.diag([2.0, 2.0, 2.0, 1.0]))
        assert resample_to_grid(img, img) is img

    def test_resample_to_grid_same_shape_other_affine(self) -> None:
        """Same shape but different voxel size still triggers resampling."""
        ref = nib.Nifti1Image(_sphere(), np.diag([2.0, 2.0, 2.0, 1.0]))
        img = nib.Nifti1Image(_sphere(), np.diag([3.0, 3.0, 3.0, 1.0]))
        out = resample_to_grid(img, ref)
        assert out is not img
        assert out.shape == ref.shape
        np.testing.assert_allclose(out.affine, ref.affine)

    def test_timeseries_rows_share_the_volume_axis(self) -> None:
        """FD, rotations, translations, DVARS, and carpets are aligned rows."""
        n = 10
        params = np.zeros((n, 6))
        params[:, 0] = 0.5
        fd = np.full(n, 0.1)
        fd[4] = 0.5  # one spike above the threshold
        fig = render_timeseries(
            fd=fd,
            motion_params=params,
            dvars_curves={"a": np.full(n, 50.0), "b": np.full(n, 40.0)},
            carpets={"a": np.zeros((5, n)), "b": np.zeros((5, n))},
        )
        fd_ax, rot_ax, _, dvars_ax, *carpet_axes = fig.axes
        assert len(carpet_axes) == 2
        # Rotations are already degrees and are plotted as given.
        roll = rot_ax.get_lines()[0]
        np.testing.assert_allclose(np.asarray(roll.get_ydata(), dtype=float), 0.5)
        # DVARS has its own row, so FD keeps its mm scale.
        assert fd_ax.get_ylim()[1] < 1.0
        assert dvars_ax.get_ylim()[1] > 40.0
        # All rows span the same volumes.
        assert {ax.get_xlim() for ax in fig.axes} == {(-0.5, n - 0.5)}
        # The spike is shaded in every row.
        assert all(len(ax.patches) == 1 for ax in fig.axes)
        plt.close(fig)

    def test_carpet_matrix_is_zscored_sample(self) -> None:
        """carpet_matrix samples in-mask voxels and z-scores each row."""
        rng = np.random.default_rng(0)
        data4d = rng.random((*_SHAPE3, _N_VOLS)).astype(np.float32)
        carpet = carpet_matrix(data4d, _sphere())
        assert carpet.shape == (min(N_CARPET_VOXELS, int(_sphere().sum())), _N_VOLS)
        np.testing.assert_allclose(carpet.mean(axis=1), 0.0, atol=1e-5)

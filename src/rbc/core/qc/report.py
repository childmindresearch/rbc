"""HTML QC report generation.

Renders a self-contained HTML quality-control report from preprocessing
outputs: a pass/fail summary with numeric thresholds, BOLD-to-T1w
coregistration and template-normalization overlays, motion traces
(FD, DVARS, RMS over time), and carpet plots of the cleaned BOLD.

All figures are rendered with the matplotlib Agg backend and
base64-embedded as SVG data URIs, so the result is a single
self-contained HTML document that opens offline from ``file://``.

The rendering helpers (:func:`render_lightbox`,
:func:`render_motion_parameters`, :func:`render_displacement_traces`,
:func:`render_carpet`, :func:`figure_to_svg`, :func:`section_header`,
:func:`metric_rows`) are intentionally public so that future report
types (e.g. longitudinal QC) can reuse the same layout primitives.
"""

from __future__ import annotations

import base64
import html
import io
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import ListedColormap
from nibabel.processing import resample_from_to

from rbc.core.fsl2itk import _fsl_to_ras
from rbc.core.qc.dvars import dvars
from rbc.core.qc.motion import framewise_displacement_jenkinson
from rbc.core.qc.xcp import FD_THRESHOLD_MM, NORM_CROSS_CORR_THRESHOLD
from rbc_resources import REGISTRATION_TEMPLATES

matplotlib.use("Agg", force=False)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from matplotlib.axes import Axes

    from rbc.core.qc.xcp import XCPQCMetrics

    Overlay = tuple[np.ndarray, str, float]

# -- Dark theme --
BG_COLOR = "#1a1a2e"
TEXT_COLOR = "#e0e0e0"
GRID_COLOR = "#444444"
SPINE_COLOR = "#666666"

# -- Panel colors --
BOLD_MASK_COLOR = "#ffb74d"
TEMPLATE_MASK_COLOR = "#4fc3f7"
FD_COLOR = "#ef5350"
DVARS_COLORS = ("#4fc3f7", "#fdd835", "#66bb6a", "#ce93d8", "#ffb74d")

# -- Rendering limits --
N_CARPET_VOXELS = 2000
CARPET_VMAX = 2.0
MOSAIC_WIDTH = 1600
N_SLICES = 7
PANEL_ALPHA = 0.35

SUMMARY_CSS: str = """
:root { color-scheme: dark; }
body { margin: 0 auto; max-width: 1400px; padding: 24px; background: #1a1a2e;
       color: #e0e0e0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
h1 { font-size: 1.5rem; margin: 0 0 8px; }
h2 { border-bottom: 1px solid #4fc3f7; padding-bottom: 4px; font-size: 1.1rem;
     color: #4fc3f7; margin-top: 0; }
.banner { display: inline-block; padding: 6px 14px; border-radius: 6px;
          font-weight: 700; }
.banner.passed { background: #1b3a1b; color: #66bb6a; border: 1px solid #66bb6a; }
.banner.failed { background: #3a1b1b; color: #ef5350; border: 1px solid #ef5350; }
.thresholds { color: #9e9e9e; font-size: 0.9rem; }
.caption { color: #9e9e9e; font-size: 0.9rem; font-weight: 600; margin: 14px 0 6px; }
section { margin-top: 28px; }
table { border-collapse: collapse; width: 100%; }
th, td { padding: 6px 10px; border: 1px solid #444444; text-align: left;
         font-size: 0.9rem; }
thead th { background: #333355; color: #4fc3f7; }
tbody tr { background: #262640; }
figure { margin: 0 0 16px; background: #0d0d1a; border: 1px solid #333333;
         padding: 8px; }
img { max-width: 100%; height: auto; display: block; }
figcaption { color: #9e9e9e; font-size: 0.85rem; margin-top: 6px; }
footer { margin-top: 32px; color: #666666; font-size: 0.8rem; }
"""


@dataclass(frozen=True)
class ReportSection:
    """Input data for one regressor's report section.

    Attributes:
        regressor: Regressor label (e.g. ``"36-parameter"``).
        metrics: XCP-style QC metrics row for this regressor.
        passed: Whether this run passes the RBC QC thresholds.
        cleaned_bold: Path to the post-denoising BOLD in template space.
    """

    regressor: str
    metrics: XCPQCMetrics
    passed: bool
    cleaned_bold: Path


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    """Convert a ``#rrggbb`` string to (r, g, b) floats in [0, 1]."""
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def _robust_vmax(data: np.ndarray) -> float:
    """Return the 98th percentile of non-zero voxels (or 1.0 if empty)."""
    values = data[data > 0]
    return np.percentile(values, 98) if values.size else 1.0


def _axial_slices(data: np.ndarray, n: int) -> list[int]:
    """Return *n* evenly spaced axial slice indices, skipping empty edges."""
    nz = data.shape[2]
    sums = np.sum(np.abs(data), axis=(0, 1))
    nonzero = np.nonzero(sums > 0)[0]
    if not nonzero.size:
        return list(np.linspace(0, nz - 1, n, dtype=int))
    lo, hi = int(nonzero[0]), int(nonzero[-1])
    margin = max(1, int((hi - lo) * 0.05))
    lo = min(lo + margin, hi)
    hi = max(hi - margin, lo)
    return np.linspace(lo, hi, n, dtype=int).tolist()


def _resample_mosaic(mosaic: np.ndarray, target_w: int = MOSAIC_WIDTH) -> np.ndarray:
    """Resample a mosaic to a fixed pixel width, preserving aspect ratio."""
    h, w = mosaic.shape
    target_h = max(1, int(target_w * h / w))
    row_idx = np.clip((np.arange(target_h) * h / target_h).astype(int), 0, h - 1)
    col_idx = np.clip((np.arange(target_w) * w / target_w).astype(int), 0, w - 1)
    return mosaic[np.ix_(row_idx, col_idx)]


def _build_mosaic(
    data: np.ndarray,
    n: int,
    slices: Sequence[int] | None = None,
) -> np.ndarray:
    """Build an axial-slice mosaic resampled to standard dimensions."""
    if slices is None:
        slices = _axial_slices(data, n)
    panels = [data[:, :, z].T for z in slices]
    return _resample_mosaic(np.concatenate(panels, axis=1))


def resample_to_grid(
    img: nib.Nifti1Image, ref: nib.Nifti1Image, *, order: int = 0
) -> nib.Nifti1Image:
    """Return *img* on *ref*'s voxel grid, resampling only when needed.

    :func:`render_lightbox` draws overlays with the background's slice
    indices, so every overlay must share the background's grid. Images
    with the same shape but a different affine (voxel size or origin)
    are resampled too, otherwise they would be drawn misaligned.

    Args:
        img: Image to bring onto the reference grid.
        ref: Image defining the target grid.
        order: Spline interpolation order (0 for masks, 1 for intensities).

    Returns:
        *img* unchanged if it already shares *ref*'s grid, else a resampled copy.
    """
    if img.shape[:3] == ref.shape[:3] and np.allclose(img.affine, ref.affine):
        return img
    return resample_from_to(img, (ref.shape[:3], ref.affine), order=order)


def _mask_contour(binary: np.ndarray) -> np.ndarray:
    """Return a 1-px edge mask from a 2-D binary array via gradients."""
    dx = np.diff(binary, axis=1, prepend=0)
    dy = np.diff(binary, axis=0, prepend=0)
    return (np.abs(dx) + np.abs(dy) > 0).astype(np.float32)


def _warp_mask(mask_path: Path, reference_path: Path, xfm_path: Path) -> np.ndarray:
    """Warp a mask into a reference image's space with a FSL affine matrix.

    Args:
        mask_path: Source mask NIfTI (native-space BOLD brain mask).
        reference_path: NIfTI defining the target grid (T1w brain mask).
        xfm_path: 4x4 FSL matrix (FLIRT/BBR ``.mat``) mapping the source
            image to the reference in FSL's internal (spacing-scaled,
            radiological) voxel coordinates -- not a RAS world affine.

    Returns:
        The warped mask data resampled onto the reference grid, matching
        what FSL itself produces with ``flirt -applyxfm -inmat``.
    """
    mask_img = nib.nifti1.load(mask_path)
    ref_img = nib.nifti1.load(reference_path)
    xfm = np.loadtxt(xfm_path)
    # Recover the RAS world transform from the FSL matrix with the same
    # fsl2ras sandwich used for the ANTs conversion; it yields the
    # reference->source map, so invert for source->reference.
    source_to_ref = np.linalg.inv(_fsl_to_ras(xfm, ref_img, mask_img))
    warped = nib.Nifti1Image(mask_img.get_fdata(), source_to_ref @ mask_img.affine)
    warped = resample_from_to(warped, ref_img, order=0)
    return warped.get_fdata()


def _style_axes(ax: Axes) -> None:
    """Apply the shared dark theme to a line-plot axis."""
    ax.tick_params(colors=TEXT_COLOR, labelsize=7)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color(SPINE_COLOR)
    ax.grid(visible=True, alpha=0.2, color=GRID_COLOR)


def _id_label(label: str) -> str:
    """Return an HTML-id-safe rendering of a regressor label."""
    return "".join(ch if ch.isalnum() else "-" for ch in label)


def _legend(ax: Axes, *extra_axes: Axes) -> None:
    """Draw one shared dark-theme legend on *ax* for it and any twin axes."""
    handles, labels = ax.get_legend_handles_labels()
    for other in extra_axes:
        more_handles, more_labels = other.get_legend_handles_labels()
        handles += more_handles
        labels += more_labels
    ax.legend(
        handles,
        labels,
        fontsize=7,
        loc="upper right",
        facecolor="#333333",
        edgecolor=SPINE_COLOR,
        labelcolor=TEXT_COLOR,
    )


def figure_to_svg(fig: plt.Figure) -> str:
    """Render a matplotlib figure to a base64 SVG data URI.

    Args:
        fig: Figure to render (closed after rendering).

    Returns:
        A ``data:image/svg+xml;base64,...`` URI suitable for inline HTML.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", facecolor=fig.get_facecolor())
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def section_header(title: str) -> str:
    """Return an HTML ``<h2>`` section header with an escaped title.

    Args:
        title: Section title text.

    Returns:
        A complete HTML heading element.
    """
    return f"<h2>{html.escape(title)}</h2>"


def metric_rows(metrics: XCPQCMetrics) -> list[str]:
    """Return the formatted run-level summary-table cells.

    Run-level metrics are identical across regressors, so they are shown
    once; per-regressor cells (final mean DVARS) are rendered separately.

    Args:
        metrics: XCP-style QC metrics row.

    Returns:
        Cell values in column order: mean FD (mm), censored volumes,
        then coregistration Dice, Jaccard, cross-correlation, and
        coverage, then the same four for normalization.
    """
    return [
        f"{metrics.meanFD:.4f}",
        str(metrics.nVolCensored),
        f"{metrics.coregDice:.3f}",
        f"{metrics.coregJaccard:.3f}",
        f"{metrics.coregCrossCorr:.3f}",
        f"{metrics.coregCoverage:.3f}",
        f"{metrics.normDice:.3f}",
        f"{metrics.normJaccard:.3f}",
        f"{metrics.normCrossCorr:.3f}",
        f"{metrics.normCoverage:.3f}",
    ]


def render_lightbox(
    ax: Axes,
    data3d: np.ndarray,
    *,
    overlays: Sequence[Overlay] = (),
    title: str = "",
) -> None:
    """Draw a mosaic of axial slices with optional flat mask overlays.

    Args:
        ax: Matplotlib axes to render into.
        data3d: 3-D background volume array.
        overlays: Tuples of ``(mask_data, hex_color, outline_alpha)``;
            the mask is drawn as a flat translucent overlay and, when
            *outline_alpha* is greater than zero, its edges are stroked
            at that opacity.
        title: Panel title text.
    """
    slices = _axial_slices(data3d, N_SLICES)
    bg_mosaic = _build_mosaic(data3d, N_SLICES, slices=slices)
    vmax = max(_robust_vmax(data3d), 1e-8)

    ax.imshow(
        bg_mosaic,
        cmap="gray",
        vmin=0,
        vmax=vmax,
        origin="lower",
        aspect="equal",
        interpolation="bilinear",
    )

    for mask_data, hex_color, outline in overlays:
        mask_mosaic = _build_mosaic(mask_data, N_SLICES, slices=slices)
        binary = (mask_mosaic > 0.5).astype(np.float32)
        r, g, b = _hex_to_rgb(hex_color)
        cmap_solid = ListedColormap([(0, 0, 0, 0), (r, g, b, PANEL_ALPHA)])
        ax.imshow(
            binary,
            cmap=cmap_solid,
            vmin=0,
            vmax=1,
            origin="lower",
            aspect="equal",
            interpolation="nearest",
        )
        if outline > 0:
            edge = _mask_contour(binary)
            cmap_edge = ListedColormap([(0, 0, 0, 0), (r, g, b, outline)])
            ax.imshow(
                edge,
                cmap=cmap_edge,
                vmin=0,
                vmax=1,
                origin="lower",
                aspect="equal",
                interpolation="nearest",
            )

    ax.set_facecolor("black")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10, color=TEXT_COLOR, fontweight="bold", pad=4)


def render_motion_parameters(ax: Axes, motion_params: np.ndarray) -> None:
    """Plot the six MCFLIRT motion-parameter traces (vs. first volume).

    Args:
        ax: Matplotlib axes to render into.
        motion_params: ``(T, 6)`` array with columns
            ``[roll, pitch, yaw, dS, dL, dP]`` (degrees, mm), as written
            by :func:`rbc.core.functional.motion` (already in degrees).
    """
    motion_params = np.atleast_2d(np.asarray(motion_params, dtype=np.float64))
    for i, label in enumerate(("roll", "pitch", "yaw")):
        ax.plot(motion_params[:, i], label=label, linewidth=0.8)
    for i, label in enumerate(("dS", "dL", "dP"), start=3):
        ax.plot(motion_params[:, i], label=label, linewidth=0.8)

    ax.set_xlabel("Volume", fontsize=8)
    ax.set_ylabel("Rotation (deg) / translation (mm)", fontsize=8)
    ax.set_title("Motion parameters", fontsize=10, fontweight="bold")
    _style_axes(ax)
    _legend(ax)


def render_displacement_traces(
    ax: Axes,
    *,
    fd: np.ndarray,
    rms: np.ndarray,
    dvars_curves: Mapping[str, np.ndarray] | None = None,
) -> None:
    """Plot framewise displacement, relative RMS, and DVARS over time.

    FD and RMS (mm) share the left axis with the FD threshold; DVARS is in
    BOLD intensity units, so it gets its own right-hand axis rather than
    flattening the motion traces.

    Args:
        ax: Matplotlib axes to render into.
        fd: Framewise displacement per volume (length T).
        rms: MCFLIRT relative RMS per frame pair (length T-1).
        dvars_curves: Optional mapping of regressor label to per-volume
            DVARS (length T); one color-coded curve per entry.
    """
    fd = np.asarray(fd, dtype=np.float64).ravel()
    rms = np.asarray(rms, dtype=np.float64).ravel()

    ax.plot(np.arange(len(fd)), fd, color=FD_COLOR, linewidth=0.8, label="FD (mm)")
    ax.plot(
        np.arange(1, len(fd)),
        rms,
        color="#9e9e9e",
        linewidth=0.8,
        label="Rel. RMS (mm)",
    )
    ax.axhline(FD_THRESHOLD_MM, color=TEXT_COLOR, ls="--", alpha=0.5)
    ax.set_xlabel("Volume", fontsize=8)
    ax.set_ylabel("Displacement (mm)", fontsize=8)
    ax.set_title(
        f"FD / RMS / DVARS (threshold: {FD_THRESHOLD_MM} mm)",
        fontsize=10,
        fontweight="bold",
    )
    _style_axes(ax)

    if dvars_curves:
        ax_dvars = ax.twinx()
        for i, (label, curve) in enumerate(dvars_curves.items()):
            color = DVARS_COLORS[i % len(DVARS_COLORS)]
            ax_dvars.plot(
                np.arange(len(curve)),
                curve,
                color=color,
                linewidth=0.8,
                label=f"DVARS: {label}",
            )
        ax_dvars.set_ylabel("DVARS (a.u.)", fontsize=8)
        _style_axes(ax_dvars)
        ax_dvars.grid(visible=False)  # the left axis already draws the grid
        _legend(ax, ax_dvars)
    else:
        _legend(ax)


def render_carpet(fig: plt.Figure, data4d: np.ndarray, mask3d: np.ndarray) -> None:
    """Plot a carpet of sampled in-mask BOLD timeseries.

    Draws a seeded random sample of in-mask voxels, ordered by tSNR,
    z-scored per voxel and displayed grayscale with a +/-2 range.

    Args:
        fig: Matplotlib figure to render into.
        data4d: 4-D array ``(X, Y, Z, T)``.
        mask3d: 3-D boolean-compatible brain mask.
    """
    t = data4d.shape[-1]
    voxel_idx = np.flatnonzero(mask3d.reshape(-1))
    n = min(N_CARPET_VOXELS, voxel_idx.size)
    rng = np.random.default_rng(42)
    ts = data4d.reshape(-1, t)[rng.permutation(voxel_idx)[:n]]

    # Order rows by tSNR (high-SNR on top) for a banded, structured look.
    tsnr = ts.mean(axis=1) / (ts.std(axis=1) + 1e-6)
    ts = ts[np.argsort(tsnr)[::-1]]

    carpet = ts - ts.mean(axis=1, keepdims=True)
    carpet = carpet / (carpet.std(axis=1, keepdims=True) + 1e-6)

    ax_carpet = fig.add_subplot(1, 1, 1)
    ax_carpet.imshow(
        carpet,
        aspect="auto",
        cmap="gray",
        interpolation="nearest",
        vmin=-CARPET_VMAX,
        vmax=CARPET_VMAX,
    )
    ax_carpet.set_yticks([])
    ax_carpet.set_xticks(np.arange(0, t, max(1, t // 10)))
    ax_carpet.set_xlabel("Volume", fontsize=8)
    _style_axes(ax_carpet)


def generate_qc_report(
    *,
    sub: str,
    ses: str,
    task: str,
    run: int,
    sections: Sequence[ReportSection],
    template_brain_mask: Path,
    bold_mask: Path,
    brain_mask: Path,
    bold_to_anat_matrix: Path,
    motion_params: Path,
    rms_rel: Path,
    out_path: Path,
    mni_brain_mask: Path | None = None,
    func_template: Path | None = None,
) -> Path:
    """Render a self-contained HTML QC report for one functional run.

    Args:
        sub: Subject label (without ``sub-``).
        ses: Session label (empty string for single-session data).
        task: Task label.
        run: Run number.
        sections: One section per regressor, in display order.
        template_brain_mask: Brain mask warped to template space. Its grid
            (the template-space BOLD grid) is the reference for the
            normalization panel, DVARS, and carpet plots.
        bold_mask: Native-space BOLD brain mask.
        brain_mask: Anatomical (T1w-space) brain mask.
        bold_to_anat_matrix: 4x4 BOLD-to-T1w affine matrix file.
        motion_params: Six-column MCFLIRT motion ``.1D`` file.
        rms_rel: MCFLIRT relative RMS ``.rms`` file.
        out_path: Destination HTML file (parent dirs created if needed).
        mni_brain_mask: MNI standard brain mask for the normalization
            panel (default: :data:`REGISTRATION_TEMPLATES.brain_mask_2mm`).
        func_template: Standard-space template brain used as the
            normalization panel background (default:
            :data:`REGISTRATION_TEMPLATES.brain_2mm`), resampled onto the
            *template_brain_mask* grid if needed.

    Returns:
        The report path (same as *out_path*).
    """
    esc = html.escape
    if mni_brain_mask is None:
        mni_brain_mask = REGISTRATION_TEMPLATES.brain_mask_2mm
    if func_template is None:
        func_template = REGISTRATION_TEMPLATES.brain_2mm

    # -- Shared display arrays --
    rms = np.loadtxt(rms_rel, ndmin=1)
    fd = framewise_displacement_jenkinson(rms)
    mparams = np.loadtxt(motion_params, ndmin=2)

    # The template-space BOLD mask defines the grid of the cleaned BOLD, so
    # it is the reference: the background and MNI mask are brought onto it.
    tmpl_mask_img = nib.nifti1.load(template_brain_mask)
    tmpl_mask_data = tmpl_mask_img.get_fdata().astype(int)
    tmpl_bg = resample_to_grid(
        nib.nifti1.load(func_template), tmpl_mask_img, order=1
    ).get_fdata()
    mni_mask_data = resample_to_grid(
        nib.nifti1.load(mni_brain_mask), tmpl_mask_img
    ).get_fdata()

    # -- Subject/session identifier --
    subject = f"sub-{esc(sub)}"
    if ses:
        subject += f"_ses-{esc(ses)}"
    if task:
        subject += f"_task-{esc(task)}"
    if run:
        subject += f"_run-{run}"

    overall_passed = all(section.passed for section in sections)
    banner_class = "passed" if overall_passed else "failed"
    banner_text = "QC PASSED" if overall_passed else "QC FAILED"
    criteria = (
        f"median FD &le; {FD_THRESHOLD_MM} mm AND "
        f"normCrossCorr &ge; {NORM_CROSS_CORR_THRESHOLD}"
    )

    parts: list[str] = [
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        f"<title>{subject} QC report</title>",
        f"<style>{SUMMARY_CSS}</style>",
        "</head>",
        "<body>",
        "<header>",
        f"<h1>{subject}</h1>",
        f'<div class="banner {banner_class}">{banner_text}</div>',
        f'<p class="thresholds">Pass criteria: {criteria}</p>',
        "</header>",
        '<section id="summary">',
        section_header("QC Summary"),
        '<p class="caption">Run-level</p>',
        "<table>",
        "<thead>",
        '<tr><th colspan="2">Motion</th>'
        '<th colspan="4">Coregistration</th>'
        '<th colspan="4">Normalization</th></tr>',
        "<tr><th>Mean FD (mm)</th><th>Vols censored</th>"
        "<th>Dice</th><th>Jaccard</th><th>Cross Corr</th><th>Coverage</th>"
        "<th>Dice</th><th>Jaccard</th><th>Cross Corr</th><th>Coverage</th></tr>",
        "</thead>",
        "<tbody>",
    ]
    run_cells = "".join(f"<td>{esc(v)}</td>" for v in metric_rows(sections[0].metrics))
    parts += [
        f"<tr>{run_cells}</tr>",
        "</tbody>",
        "</table>",
        '<p class="caption">Per regressor</p>',
        "<table>",
        "<thead>",
        "<tr><th>Regressor</th><th>Final mean DVARS</th></tr>",
        "</thead>",
        "<tbody>",
    ]
    for section in sections:
        final_dvars = f"{section.metrics.meanDVFinal:.4f}"
        parts.append(
            f"<tr><td>{esc(section.regressor)}</td><td>{final_dvars}</td></tr>"
        )
    parts += ["</tbody>", "</table>", "</section>"]

    # -- Coregistration: BOLD mask warped into T1w space --
    warped_bold_mask = _warp_mask(bold_mask, brain_mask, bold_to_anat_matrix)
    brain_mask_data = nib.nifti1.load(brain_mask).get_fdata().astype(int)
    fig = plt.figure(figsize=(14, 5))
    fig.set_facecolor(BG_COLOR)
    render_lightbox(
        fig.add_subplot(1, 1, 1),
        brain_mask_data,
        overlays=[(warped_bold_mask, BOLD_MASK_COLOR, 0.9)],
        title="BOLD brain mask (warped to T1w) on anatomical brain mask",
    )
    coreg_svg = figure_to_svg(fig)
    parts += [
        '<section id="coreg">',
        section_header("Coregistration: BOLD to T1w"),
        "<figure>",
        f'<img alt="Coregistration overlay" src="{coreg_svg}">',
        "<figcaption>BOLD brain mask warped into T1w space (orange) "
        "on the anatomical brain mask.</figcaption>",
        "</figure>",
        "</section>",
    ]

    # -- Normalization: subject brain mask warped into template space --
    fig = plt.figure(figsize=(14, 5))
    fig.set_facecolor(BG_COLOR)
    render_lightbox(
        fig.add_subplot(1, 1, 1),
        tmpl_bg,
        overlays=[
            (tmpl_mask_data, TEMPLATE_MASK_COLOR, 0.5),
            (mni_mask_data, BOLD_MASK_COLOR, 0.9),
        ],
        title="Subject brain mask in template space",
    )
    norm_svg = figure_to_svg(fig)
    parts += [
        '<section id="norm">',
        section_header("Normalization: template registration"),
        "<figure>",
        f'<img alt="Normalization overlay" src="{norm_svg}">',
        "<figcaption>Subject brain mask warped to template space (blue) and "
        "the template brain mask (orange) on the template brain.</figcaption>",
        "</figure>",
        "</section>",
    ]

    # -- Per-regressor products: one 4-D read for DVARS and the carpet --
    dvars_curves: dict[str, np.ndarray] = {}
    carpets: list[tuple[ReportSection, str]] = []
    for section in sections:
        data = nib.nifti1.load(section.cleaned_bold).get_fdata()
        dvars_curves[section.regressor] = dvars(data, tmpl_mask_data)
        fig_carpet = plt.figure(figsize=(14, 7))
        fig_carpet.set_facecolor(BG_COLOR)
        render_carpet(fig_carpet, data, tmpl_mask_data)
        carpets.append((section, figure_to_svg(fig_carpet)))
        del data

    # -- Motion: 6-parameter traces + FD / RMS / DVARS --
    fig = plt.figure(figsize=(14, 7))
    fig.set_facecolor(BG_COLOR)
    render_motion_parameters(fig.add_subplot(1, 2, 1), mparams)
    render_displacement_traces(
        fig.add_subplot(1, 2, 2), fd=fd, rms=rms, dvars_curves=dvars_curves
    )
    motion_svg = figure_to_svg(fig)
    parts += [
        '<section id="motion">',
        section_header("Motion traces"),
        "<figure>",
        f'<img alt="Motion traces" src="{motion_svg}">',
        "<figcaption>Motion parameters versus first volume, and framewise "
        "displacement, relative RMS, and per-regressor DVARS over time.</figcaption>",
        "</figure>",
        "</section>",
    ]

    # -- One carpet section per regressor --
    for section, carpet_svg in carpets:
        label = section.regressor
        parts += [
            f'<section id="reg-{_id_label(label)}">',
            section_header(f"reg-{label} — cleaned BOLD"),
            "<figure>",
            f'<img alt="{esc(label)} carpet plot" src="{carpet_svg}">',
            f"<figcaption>Carpet plot of the cleaned BOLD for {esc(label)}: "
            "a seeded sample of in-mask voxels (2,000) ordered by tSNR, "
            "z-scored (&plusmn;2).</figcaption>",
            "</figure>",
            "</section>",
        ]

    parts += [
        "<footer>",
        f"<p>Generated by RBC. "
        f"Regressor(s): {esc(', '.join(s.regressor for s in sections))}.</p>",
        "</footer>",
        "</body>",
        "</html>",
    ]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path

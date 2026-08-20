"""HTML QC report generation.

Renders a self-contained HTML quality-control report from preprocessing
outputs, in three parts: a pass/fail summary (the two RBC criteria plus
the supporting metrics), registration overlap figures (BOLD to T1w and
T1w to template, in axial, coronal, and sagittal slices), and one
time-aligned figure of motion, DVARS, and carpet plots.

All figures are rendered with the matplotlib Agg backend and
base64-embedded as SVG data URIs, so the result is a single
self-contained HTML document that opens offline from ``file://``.

The rendering helpers (:func:`render_lightbox`, :func:`overlap_overlays`,
:func:`render_timeseries`, :func:`carpet_matrix`, :func:`figure_to_svg`,
:func:`section_header`, :func:`resample_to_grid`, :func:`style_axes`,
:func:`style_legend`) are intentionally public: the longitudinal QC
report (``rbc.core.longitudinal.report``) reuses them.
"""

from __future__ import annotations

import base64
import html
import io
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import matplotlib
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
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
MOTION_COLORS = ("#4fc3f7", "#ffb74d", "#ce93d8")

# -- Overlap panels (Okabe-Ito, color-vision-deficiency safe) --
MOVING_ONLY_COLOR = "#e69f00"  # orange: only in the registered (moving) mask
REFERENCE_ONLY_COLOR = "#56b4e9"  # sky blue: only in the reference mask
OVERLAP_COLOR = "#009e73"  # bluish green: in both masks
# Disagreement is what a reviewer looks for, so it is drawn more strongly
# than the (usually much larger) agreeing region.
MISMATCH_ALPHA = 0.9
OVERLAP_ALPHA = 0.4
FD_SPIKE_COLOR = "#ef5350"
PLOT_BG_COLOR = "#0d0d1a"

# -- Rendering limits --
N_CARPET_VOXELS = 2000
CARPET_VMAX = 2.0
MOSAIC_WIDTH = 1600
N_SLICES = 12  # per orientation
PANEL_ALPHA = 0.35
LIGHTBOX_HEIGHT_IN = 5.5  # figure height for a three-orientation lightbox
STRIP_HEIGHT_IN = 1.1  # one line-plot row of the timeseries figure
CARPET_HEIGHT_IN = 2.0  # one carpet row of the timeseries figure
ROW_GAP_PX = 6  # blank pixels between orientation rows

# Display rows, top to bottom, and the array axis each one slices along
# (RAS+ voxel order: 0 = x/sagittal, 1 = y/coronal, 2 = z/axial).
ORIENTATIONS: tuple[tuple[str, int], ...] = (
    ("Axial", 2),
    ("Coronal", 1),
    ("Sagittal", 0),
)

SUMMARY_CSS: str = """
:root { color-scheme: dark; }
body { margin: 0 auto; max-width: 1400px; padding: 24px; background: #1a1a2e;
       color: #e0e0e0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
       line-height: 1.4; }
h1 { font-size: 1.4rem; margin: 0 0 10px; font-weight: 600; }
h2 { border-bottom: 1px solid #4fc3f7; padding-bottom: 4px; font-size: 1.1rem;
     color: #4fc3f7; margin: 0 0 12px; }
h3 { font-size: 0.95rem; margin: 18px 0 6px; color: #e0e0e0; }
.banner { display: inline-block; padding: 6px 14px; border-radius: 6px;
          font-weight: 700; }
.banner.passed { background: #1b3a1b; color: #66bb6a; border: 1px solid #66bb6a; }
.banner.failed { background: #3a1b1b; color: #ef5350; border: 1px solid #ef5350; }
.pass { color: #66bb6a; font-weight: 600; }
.fail { color: #ef5350; font-weight: 600; }
.muted { color: #9e9e9e; font-size: 0.85rem; }
section { margin-top: 32px; }
.cards { display: grid; gap: 16px; margin-top: 16px;
         grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); }
.cards h3 { margin-top: 0; }
table { border-collapse: collapse; width: 100%; }
table.criteria { max-width: 720px; }
th, td { padding: 5px 10px; border-bottom: 1px solid #333355; text-align: left;
         font-size: 0.9rem; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
thead th { color: #9e9e9e; font-weight: 600; }
figure { margin: 0 0 8px; }
img { width: 100%; height: auto; display: block; }
figcaption { color: #9e9e9e; font-size: 0.85rem; margin-top: 4px; }
footer { margin-top: 32px; color: #666666; font-size: 0.8rem; }
"""


class Overlay(NamedTuple):
    """One mask drawn over a :func:`render_lightbox` background.

    Attributes:
        mask: 3-D mask on the background's grid (values > 0.5 are inside).
        color: Fill color as ``#rrggbb``.
        outline: Edge opacity; ``0`` draws no edge.
        label: Legend entry; overlays without a label are left out of it.
        alpha: Fill opacity.
    """

    mask: np.ndarray
    color: str
    outline: float = 0.0
    label: str = ""
    alpha: float = PANEL_ALPHA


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


def _slice_indices(data: np.ndarray, n: int, axis: int) -> list[int]:
    """Return *n* evenly spaced slice indices along *axis*, skipping empty edges."""
    size = data.shape[axis]
    other_axes = tuple(i for i in range(3) if i != axis)
    sums = np.sum(np.abs(data), axis=other_axes)
    nonzero = np.nonzero(sums > 0)[0]
    if not nonzero.size:
        return np.linspace(0, size - 1, n, dtype=int).tolist()
    lo, hi = int(nonzero[0]), int(nonzero[-1])
    margin = max(1, int((hi - lo) * 0.1))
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


def _slice_2d(data: np.ndarray, axis: int, index: int) -> np.ndarray:
    """Return one slice oriented for ``imshow(origin="lower")``.

    Rows run inferior to superior (posterior to anterior for axial), so
    the head is upright in every orientation.
    """
    return np.take(data, index, axis=axis).T


def _mosaic_slices(data: np.ndarray, n: int) -> dict[int, list[int]]:
    """Return slice indices per slicing axis for a background volume."""
    return {axis: _slice_indices(data, n, axis) for _, axis in ORIENTATIONS}


def _build_mosaic(
    data: np.ndarray,
    slices: Mapping[int, Sequence[int]],
) -> tuple[np.ndarray, list[float]]:
    """Build a three-orientation mosaic, one row of slices per orientation.

    Each row is resampled to :data:`MOSAIC_WIDTH` so rows line up, then
    rows are stacked with a small gap, axial on top.

    Args:
        data: 3-D volume.
        slices: Slice indices per slicing axis (from :func:`_mosaic_slices`).

    Returns:
        The mosaic (for ``origin="lower"``) and the vertical center of
        each row in :data:`ORIENTATIONS` order, for row labels.
    """
    rows = [
        _resample_mosaic(
            np.concatenate([_slice_2d(data, axis, i) for i in slices[axis]], axis=1)
        )
        for _, axis in ORIENTATIONS
    ]
    gap = np.zeros((ROW_GAP_PX, MOSAIC_WIDTH), dtype=rows[0].dtype)
    # origin="lower" draws the first array row at the bottom, so stack the
    # display order bottom-up.
    stacked: list[np.ndarray] = []
    centers: list[float] = []
    offset = 0
    for row in reversed(rows):
        if stacked:
            stacked.append(gap)
            offset += ROW_GAP_PX
        centers.append(offset + row.shape[0] / 2)
        stacked.append(row)
        offset += row.shape[0]
    return np.concatenate(stacked, axis=0), centers[::-1]


def overlap_overlays(
    moving: np.ndarray,
    reference: np.ndarray,
    *,
    moving_label: str,
    reference_label: str,
) -> list[Overlay]:
    """Split two masks into "moving only", "reference only", and "overlap".

    Drawing the three disjoint regions in distinct colors shows agreement
    and disagreement directly, instead of blending two translucent fills.

    Args:
        moving: Registered mask (e.g. the subject mask in template space).
        reference: Mask it was registered to (e.g. the template mask).
        moving_label: Legend name for *moving*.
        reference_label: Legend name for *reference*.

    Returns:
        Three overlays for :func:`render_lightbox`.
    """
    mov = np.asarray(moving) > 0.5
    ref = np.asarray(reference) > 0.5
    return [
        Overlay(
            (mov & ~ref).astype(np.float32),
            MOVING_ONLY_COLOR,
            label=f"{moving_label} only",
            alpha=MISMATCH_ALPHA,
        ),
        Overlay(
            (ref & ~mov).astype(np.float32),
            REFERENCE_ONLY_COLOR,
            label=f"{reference_label} only",
            alpha=MISMATCH_ALPHA,
        ),
        Overlay(
            (mov & ref).astype(np.float32),
            OVERLAP_COLOR,
            label="Both",
            alpha=OVERLAP_ALPHA,
        ),
    ]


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


def style_axes(ax: Axes) -> None:
    """Apply the shared dark theme to a line-plot axis."""
    ax.set_facecolor(PLOT_BG_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=7)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color(SPINE_COLOR)
    ax.grid(visible=True, alpha=0.2, color=GRID_COLOR)


def style_legend(ax: Axes) -> None:
    """Apply the shared dark-theme legend to an axis."""
    ax.legend(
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
    fig.savefig(
        buf,
        format="svg",
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
        pad_inches=0.1,
    )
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


def render_lightbox(
    ax: Axes,
    data3d: np.ndarray,
    *,
    overlays: Sequence[Overlay] = (),
    title: str = "",
    underlay_vmax: float | None = None,
) -> None:
    """Draw axial, coronal, and sagittal slice rows with mask overlays.

    Args:
        ax: Matplotlib axes to render into.
        data3d: 3-D background (underlay) volume; it also picks the slices.
        overlays: Masks drawn as flat translucent fills over the
            background, in order; see :class:`Overlay`. Labelled overlays
            get a legend entry below the mosaic.
        title: Panel title text.
        underlay_vmax: Gray-scale ceiling for the underlay (default: its
            98th percentile). A value above the data range dims it, e.g. to
            keep a binary mask underlay from washing out the overlays.
    """
    slices = _mosaic_slices(data3d, N_SLICES)
    bg_mosaic, row_centers = _build_mosaic(data3d, slices)
    vmax = underlay_vmax if underlay_vmax is not None else _robust_vmax(data3d)

    ax.imshow(
        bg_mosaic,
        cmap="gray",
        vmin=0,
        vmax=max(vmax, 1e-8),
        origin="lower",
        aspect="equal",
        interpolation="bilinear",
    )

    for overlay in overlays:
        mask_mosaic, _ = _build_mosaic(overlay.mask, slices)
        binary = (mask_mosaic > 0.5).astype(np.float32)
        r, g, b = _hex_to_rgb(overlay.color)
        cmap_solid = ListedColormap([(0, 0, 0, 0), (r, g, b, overlay.alpha)])
        ax.imshow(
            binary,
            cmap=cmap_solid,
            vmin=0,
            vmax=1,
            origin="lower",
            aspect="equal",
            interpolation="nearest",
        )
        if overlay.outline > 0:
            edge = _mask_contour(binary)
            cmap_edge = ListedColormap([(0, 0, 0, 0), (r, g, b, overlay.outline)])
            ax.imshow(
                edge,
                cmap=cmap_edge,
                vmin=0,
                vmax=1,
                origin="lower",
                aspect="equal",
                interpolation="nearest",
            )

    for (name, _), y in zip(ORIENTATIONS, row_centers, strict=True):
        ax.text(
            -8,
            y,
            name,
            color=TEXT_COLOR,
            fontsize=8,
            rotation=90,
            ha="right",
            va="center",
        )

    legend_entries = [o for o in overlays if o.label]
    if legend_entries:
        ax.legend(
            handles=[
                Patch(facecolor=o.color, alpha=max(o.alpha, 0.8), label=o.label)
                for o in legend_entries
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=len(legend_entries),
            fontsize=8,
            frameon=False,
            labelcolor=TEXT_COLOR,
        )

    ax.set_facecolor("black")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10, color=TEXT_COLOR, fontweight="bold", pad=4)


def carpet_matrix(data4d: np.ndarray, mask3d: np.ndarray) -> np.ndarray:
    """Sample in-mask voxel timeseries for a carpet plot.

    Takes a seeded random sample of in-mask voxels, orders them by tSNR
    (highest on top), and z-scores each row.

    Args:
        data4d: 4-D array ``(X, Y, Z, T)``.
        mask3d: 3-D boolean-compatible brain mask.

    Returns:
        ``(N, T)`` array with ``N <= N_CARPET_VOXELS``.
    """
    t = data4d.shape[-1]
    voxel_idx = np.flatnonzero(np.asarray(mask3d).reshape(-1) > 0)
    n = min(N_CARPET_VOXELS, voxel_idx.size)
    rng = np.random.default_rng(42)
    ts = data4d.reshape(-1, t)[rng.permutation(voxel_idx)[:n]]
    tsnr = ts.mean(axis=1) / (ts.std(axis=1) + 1e-6)
    ts = ts[np.argsort(tsnr)[::-1]]
    carpet = ts - ts.mean(axis=1, keepdims=True)
    return carpet / (carpet.std(axis=1, keepdims=True) + 1e-6)


def _mark_spikes(ax: Axes, spikes: np.ndarray) -> None:
    """Shade the volumes whose FD exceeds the threshold."""
    for v in spikes:
        ax.axvspan(v - 0.5, v + 0.5, color=FD_SPIKE_COLOR, alpha=0.25, lw=0)


def _strip(ax: Axes, ylabel: str, spikes: np.ndarray) -> None:
    """Style one row of the timeseries figure."""
    style_axes(ax)
    ax.set_ylabel(ylabel, fontsize=8, rotation=0, ha="right", va="center")
    _mark_spikes(ax, spikes)
    ax.tick_params(labelbottom=False)


def _strip_legend(ax: Axes) -> None:
    """Small legend outside the plot area, so it never hides data."""
    ax.legend(
        fontsize=7,
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        frameon=False,
        labelcolor=TEXT_COLOR,
    )


def render_timeseries(
    *,
    fd: np.ndarray,
    motion_params: np.ndarray,
    dvars_curves: Mapping[str, np.ndarray],
    carpets: Mapping[str, np.ndarray],
) -> plt.Figure:
    """Draw motion, DVARS, and carpets as rows sharing one volume axis.

    Rows (top to bottom): framewise displacement with the pass threshold,
    rotations, translations, DVARS per regressor, then one carpet per
    regressor. Volumes with FD above the threshold are shaded in every
    row, so a motion spike can be followed down to its effect on the
    signal.

    Args:
        fd: Framewise displacement per volume (length T).
        motion_params: ``(T, 6)`` array ``[roll, pitch, yaw, dS, dL, dP]``
            in degrees and mm, as written by
            :func:`rbc.core.functional.motion` (already in degrees).
        dvars_curves: Per-regressor DVARS (length T each).
        carpets: Per-regressor carpet matrices from :func:`carpet_matrix`.

    Returns:
        The figure (render it with :func:`figure_to_svg`).
    """
    fd = np.asarray(fd, dtype=np.float64).ravel()
    mparams = np.atleast_2d(np.asarray(motion_params, dtype=np.float64))
    n_vols = len(fd)
    spikes = np.flatnonzero(fd > FD_THRESHOLD_MM)
    x = np.arange(n_vols)

    heights = [1.0, 1.0, 1.0, 1.0] + [CARPET_HEIGHT_IN / STRIP_HEIGHT_IN] * len(carpets)
    fig = plt.figure(figsize=(14, STRIP_HEIGHT_IN * sum(heights)))
    fig.set_facecolor(BG_COLOR)
    grid = fig.add_gridspec(len(heights), 1, height_ratios=heights, hspace=0.12)
    axes = [fig.add_subplot(grid[0])]
    axes += [fig.add_subplot(grid[i], sharex=axes[0]) for i in range(1, len(heights))]

    ax = axes[0]
    ax.plot(x, fd, color=FD_COLOR, linewidth=0.9, label="FD")
    ax.axhline(
        FD_THRESHOLD_MM,
        color=TEXT_COLOR,
        ls="--",
        lw=0.8,
        alpha=0.6,
        label=f"{FD_THRESHOLD_MM} mm",
    )
    _strip(ax, "FD (mm)", spikes)
    _strip_legend(ax)

    for ax, cols, names, ylabel in (
        (axes[1], range(3), ("roll", "pitch", "yaw"), "Rotation (deg)"),
        (axes[2], range(3, 6), ("dS", "dL", "dP"), "Translation (mm)"),
    ):
        for col, name, color in zip(cols, names, MOTION_COLORS, strict=True):
            ax.plot(
                np.arange(len(mparams)),
                mparams[:, col],
                color=color,
                linewidth=0.8,
                label=name,
            )
        _strip(ax, ylabel, spikes)
        _strip_legend(ax)

    ax = axes[3]
    for i, (label, curve) in enumerate(dvars_curves.items()):
        # DVARS is a backward difference: volume 0 is a 0.0 placeholder.
        ax.plot(
            np.arange(1, len(curve)),
            curve[1:],
            color=DVARS_COLORS[i % len(DVARS_COLORS)],
            linewidth=0.8,
            label=label,
        )
    _strip(ax, "DVARS", spikes)
    if dvars_curves:
        _strip_legend(ax)

    for ax, (label, carpet) in zip(axes[4:], carpets.items(), strict=True):
        ax.imshow(
            carpet,
            aspect="auto",
            cmap="gray",
            interpolation="nearest",
            vmin=-CARPET_VMAX,
            vmax=CARPET_VMAX,
            extent=(-0.5, n_vols - 0.5, carpet.shape[0], 0),
        )
        _strip(ax, f"Carpet\n{label}", spikes)
        ax.set_yticks([])
        ax.grid(visible=False)

    axes[-1].tick_params(labelbottom=True)
    axes[-1].set_xlabel("Volume", fontsize=8)
    axes[0].set_xlim(-0.5, n_vols - 0.5)
    return fig


def _fmt(value: float, digits: int = 3) -> str:
    """Format a metric for a table cell."""
    return f"{value:.{digits}f}"


def _status_cell(passed: bool) -> str:  # noqa: FBT001
    """Return a colored pass/fail table cell."""
    return '<td class="pass">pass</td>' if passed else '<td class="fail">fail</td>'


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Build a small HTML table; numeric-looking cells are right-aligned.

    Cells are inserted as-is: callers escape any free text.
    """

    def cell(tag: str, value: str, i: int) -> str:
        cls = ' class="num"' if i > 0 else ""
        return f"<{tag}{cls}>{value}</{tag}>"

    header = "".join(cell("th", h, i) for i, h in enumerate(head))
    body = "".join(
        "<tr>" + "".join(cell("td", v, i) for i, v in enumerate(row)) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"


def summary_html(
    sections: Sequence[ReportSection],
    *,
    median_fd: float,
) -> str:
    """Return the summary: the pass/fail criteria, then supporting metrics.

    Args:
        sections: One section per regressor (run-level metrics are taken
            from the first; they are identical across regressors).
        median_fd: Median framewise displacement of the run (mm).

    Returns:
        HTML for the summary section body.
    """
    m = sections[0].metrics
    fd_ok = median_fd <= FD_THRESHOLD_MM
    cc_ok = m.normCrossCorr >= NORM_CROSS_CORR_THRESHOLD
    criteria = (
        '<table class="criteria"><thead><tr><th>Criterion</th>'
        '<th class="num">Value</th>'
        '<th class="num">Required</th><th>Result</th></tr></thead><tbody>'
        f'<tr><td>Median framewise displacement</td><td class="num">'
        f"{_fmt(median_fd)} mm</td>"
        f'<td class="num">&le; {FD_THRESHOLD_MM} mm</td>{_status_cell(fd_ok)}</tr>'
        f'<tr><td>Normalization cross-correlation</td><td class="num">'
        f"{_fmt(m.normCrossCorr)}</td>"
        f'<td class="num">&ge; {NORM_CROSS_CORR_THRESHOLD}</td>'
        f"{_status_cell(cc_ok)}</tr>"
        "</tbody></table>"
    )
    registration = _table(
        ["", "BOLD to T1w", "T1w to template"],
        [
            ["Dice", _fmt(m.coregDice), _fmt(m.normDice)],
            ["Jaccard", _fmt(m.coregJaccard), _fmt(m.normJaccard)],
            ["Cross-correlation", _fmt(m.coregCrossCorr), _fmt(m.normCrossCorr)],
            ["Coverage", _fmt(m.coregCoverage), _fmt(m.normCoverage)],
        ],
    )
    motion = _table(
        ["", "Value"],
        [
            ["Mean FD (mm)", _fmt(m.meanFD)],
            ["Median FD (mm)", _fmt(median_fd)],
            ["Max relative RMS (mm)", _fmt(m.relMaxRMSMotion)],
            ["Volumes censored", str(m.nVolCensored)],
        ],
    )
    dvars_table = _table(
        ["", "Mean DVARS"],
        [
            ["Before denoising", _fmt(m.meanDVInit)],
            *[
                [html.escape(s.regressor), _fmt(s.metrics.meanDVFinal)]
                for s in sections
            ],
        ],
    )
    return (
        criteria
        + '<div class="cards">'
        + f"<div><h3>Registration overlap</h3>{registration}</div>"
        + f"<div><h3>Motion</h3>{motion}</div>"
        + f"<div><h3>Denoising</h3>{dvars_table}</div>"
        + "</div>"
    )


def _figure_html(svg: str, alt: str, caption: str) -> str:
    """Return a ``<figure>`` with an embedded SVG and a caption."""
    return (
        f'<figure><img alt="{html.escape(alt)}" src="{svg}">'
        f"<figcaption>{caption}</figcaption></figure>"
    )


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
        template_brain_mask: The subject's T1w brain mask warped to template
            space (exported as ``desc-bold_mask``). It is the moving mask of
            the normalization panel, and its grid (the template-space BOLD
            grid) is the reference grid for that panel, DVARS, and carpets.
        bold_mask: Native-space BOLD brain mask.
        brain_mask: Anatomical (T1w-space) brain mask.
        bold_to_anat_matrix: 4x4 BOLD-to-T1w affine matrix file.
        motion_params: Six-column MCFLIRT motion ``.1D`` file.
        rms_rel: MCFLIRT relative RMS ``.rms`` file.
        out_path: Destination HTML file (parent dirs created if needed).
        mni_brain_mask: Template brain mask, the reference mask of the
            normalization panel (default:
            :data:`REGISTRATION_TEMPLATES.brain_mask_2mm`).
        func_template: Template brain, the underlay of the normalization
            panel (default: :data:`REGISTRATION_TEMPLATES.brain_2mm`),
            resampled onto the *template_brain_mask* grid if needed.

    Returns:
        The report path (same as *out_path*).
    """
    esc = html.escape
    if mni_brain_mask is None:
        mni_brain_mask = REGISTRATION_TEMPLATES.brain_mask_2mm
    if func_template is None:
        func_template = REGISTRATION_TEMPLATES.brain_2mm

    rms = np.loadtxt(rms_rel, ndmin=1)
    fd = framewise_displacement_jenkinson(rms)
    mparams = np.loadtxt(motion_params, ndmin=2)

    # The subject mask in template space shares the cleaned BOLD's grid, so it
    # is the reference grid: the template underlay and mask are brought onto it.
    subject_mask_img = nib.nifti1.load(template_brain_mask)
    subject_mask_data = subject_mask_img.get_fdata().astype(int)
    tmpl_bg = resample_to_grid(
        nib.nifti1.load(func_template), subject_mask_img, order=1
    ).get_fdata()
    mni_mask_data = resample_to_grid(
        nib.nifti1.load(mni_brain_mask), subject_mask_img
    ).get_fdata()

    title = f"sub-{esc(sub)}"
    if ses:
        title += f"_ses-{esc(ses)}"
    if task:
        title += f"_task-{esc(task)}"
    if run:
        title += f"_run-{run}"

    overall_passed = all(section.passed for section in sections)
    banner_class = "passed" if overall_passed else "failed"
    banner_text = "QC PASSED" if overall_passed else "QC FAILED"

    # -- Registration: BOLD to T1w, then T1w to template --
    warped_bold_mask = _warp_mask(bold_mask, brain_mask, bold_to_anat_matrix)
    brain_mask_data = nib.nifti1.load(brain_mask).get_fdata().astype(int)
    fig = plt.figure(figsize=(14, LIGHTBOX_HEIGHT_IN))
    fig.set_facecolor(BG_COLOR)
    render_lightbox(
        fig.add_subplot(1, 1, 1),
        brain_mask_data,
        overlays=overlap_overlays(
            warped_bold_mask,
            brain_mask_data,
            moving_label="BOLD mask",
            reference_label="T1w mask",
        ),
        underlay_vmax=3.0,  # dim the binary mask underlay
    )
    coreg_svg = figure_to_svg(fig)

    fig = plt.figure(figsize=(14, LIGHTBOX_HEIGHT_IN))
    fig.set_facecolor(BG_COLOR)
    render_lightbox(
        fig.add_subplot(1, 1, 1),
        tmpl_bg,
        overlays=overlap_overlays(
            subject_mask_data,
            mni_mask_data,
            moving_label="Subject mask",
            reference_label="Template mask",
        ),
    )
    norm_svg = figure_to_svg(fig)

    # -- Over time: one 4-D read per regressor for DVARS and the carpet --
    dvars_curves: dict[str, np.ndarray] = {}
    carpets: dict[str, np.ndarray] = {}
    for section in sections:
        data = nib.nifti1.load(section.cleaned_bold).get_fdata()
        dvars_curves[section.regressor] = dvars(data, subject_mask_data)
        carpets[section.regressor] = carpet_matrix(data, subject_mask_data)
        del data
    timeseries_svg = figure_to_svg(
        render_timeseries(
            fd=fd, motion_params=mparams, dvars_curves=dvars_curves, carpets=carpets
        )
    )

    parts = [
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        f"<title>{title} QC report</title>",
        f"<style>{SUMMARY_CSS}</style>",
        "</head>",
        "<body>",
        "<header>",
        f"<h1>{title}</h1>",
        f'<div class="banner {banner_class}">{banner_text}</div>',
        "</header>",
        '<section id="summary">',
        section_header("Summary"),
        summary_html(sections, median_fd=float(np.median(fd))),
        "</section>",
        '<section id="registration">',
        section_header("Registration"),
        '<p class="muted">Each panel compares a registered (moving) brain '
        "mask with its reference: orange is in the moving mask only, blue in "
        "the reference only, green in both. Good registration is mostly green "
        "with thin orange and blue edges.</p>",
        "<h3>BOLD to T1w (coregistration)</h3>",
        _figure_html(
            coreg_svg,
            "BOLD to T1w mask overlap",
            "Moving: BOLD brain mask warped to T1w space. Reference: T1w brain mask.",
        ),
        "<h3>T1w to template (normalization)</h3>",
        _figure_html(
            norm_svg,
            "T1w to template mask overlap",
            "Underlay: template brain. Moving: subject T1w brain mask warped "
            "to template space. Reference: template brain mask.",
        ),
        "</section>",
        '<section id="timeseries">',
        section_header("Motion and signal over time"),
        _figure_html(
            timeseries_svg,
            "Motion, DVARS, and carpet plots",
            f"All rows share the volume axis. Red bands mark volumes with "
            f"FD above {FD_THRESHOLD_MM} mm. Carpets: a seeded sample of up to "
            f"{N_CARPET_VOXELS:,} in-mask voxels of the cleaned BOLD, ordered "
            "by tSNR and z-scored (&plusmn;2).",
        ),
        "</section>",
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

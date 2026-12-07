"""Voxel-Mirrored Homotopic Connectivity (VMHC).

Voxelwise Pearson correlation between a BOLD timeseries and its left-right
mirror, following C-PAC (``CPAC/vmhc/vmhc.py``). The input must be on a
left-right symmetric grid, otherwise the voxel flip is not an anatomical
mirror.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from niwrap import afni, fsl

from rbc.core.nifti import Volume
from rbc.core.niwrap import generate_exec_folder

if TYPE_CHECKING:
    from pathlib import Path


def compute_vmhc(bold: Path, mask: Path) -> Path:
    """Compute the VMHC map of a BOLD timeseries in symmetric template space.

    Mirrors the BOLD with FSL ``fslswapdim`` and correlates it with the
    original using AFNI ``3dTcorrelate``. The output is a raw Pearson r map
    (no Fisher z-transform).

    Deviation from C-PAC: voxels outside ``mask`` are set to zero. C-PAC
    does not mask the VMHC map.

    Args:
        bold: 4D BOLD in symmetric template space.
        mask: 3D binary brain mask on the same grid.

    Returns:
        Path to the masked VMHC map.
    """
    mirrored = fsl.fslswapdim(
        input_file=bold,
        axis_a="-x",
        axis_b="y",
        axis_c="z",
        output_file="mirrored.nii.gz",
    )
    assert mirrored.output_image is not None  # noqa: S101

    correlation = afni.v_3d_tcorrelate(
        xset=bold,
        yset=mirrored.output_image,
        pearson=True,
        polort=-1,
        prefix="vmhc.nii.gz",
    )
    assert correlation.out_file is not None  # noqa: S101

    vmhc = Volume.load(correlation.out_file, dtype=np.float32, expected_ndim=3)
    brain = Volume.load(mask, expected_ndim=3)
    # AFNI and ANTs outputs can disagree on header codes for the same grid.
    vmhc.check_compatible(brain, check_sform=False, check_units=False)

    out_file = generate_exec_folder("vmhc") / "vmhc_masked.nii.gz"
    return vmhc.derive(np.where(brain.data > 0, vmhc.data, 0)).save(out_file)

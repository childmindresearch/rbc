"""Voxel-Mirrored Homotopic Connectivity (VMHC).

Voxelwise Pearson correlation between a BOLD timeseries and its left-right
mirror, following C-PAC (``CPAC/vmhc/vmhc.py``). The input must be on a
left-right symmetric grid, otherwise the voxel flip is not an anatomical
mirror.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import niwrap
import numpy as np
from niwrap import fsl

from rbc.core.nifti import Volume
from rbc.core.niwrap import generate_exec_folder

if TYPE_CHECKING:
    from pathlib import Path

_TCORRELATE_METADATA = niwrap.Metadata(
    id="rbc.3dTcorrelate",
    name="3dTcorrelate",
    package="afni",
    container_image_tag="afni/afni_make_build:AFNI_24.2.06",
)


def _tcorrelate(xset: Path, yset: Path) -> Path:
    """Voxelwise Pearson correlation of two 4D images with ``3dTcorrelate``.

    The command is built here because NiWrap's ``v_3d_tcorrelate`` puts the
    options after the datasets, where AFNI ignores them: it then detrends
    (``-polort 1``) and writes to its default prefix.

    Args:
        xset: First 4D image. The output takes its grid.
        yset: Second 4D image.

    Returns:
        Path to the 3D correlation map.
    """
    options = ["-pearson", "-polort", "-1", "-prefix", "vmhc.nii.gz"]
    execution = niwrap.get_global_runner().start_execution(_TCORRELATE_METADATA)
    execution.params({"options": options})  # part of the cache key
    cargs = [
        "3dTcorrelate",
        *options,
        execution.input_file(xset),
        execution.input_file(yset),
    ]
    out_file = execution.output_file("vmhc.nii.gz")
    execution.run(cargs)
    return out_file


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

    correlation = _tcorrelate(bold, mirrored.output_image)

    vmhc = Volume.load(correlation, dtype=np.float32, expected_ndim=3)
    brain = Volume.load(mask, expected_ndim=3)
    # AFNI and ANTs outputs can disagree on header codes for the same grid.
    vmhc.check_compatible(brain, check_sform=False, check_units=False)

    out_file = generate_exec_folder("vmhc") / "vmhc_masked.nii.gz"
    return vmhc.derive(np.where(brain.data > 0, vmhc.data, 0)).save(out_file)

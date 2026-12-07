"""Unit tests for the functional workflow's VMHC option."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple
from unittest.mock import Mock, patch

from rbc.workflows.functional import single_session_preprocess
from rbc_resources import REGISTRATION_TEMPLATES, SYMMETRIC_TEMPLATES

if TYPE_CHECKING:
    from collections.abc import Generator

    from rbc.workflows.functional import FunctionalOutputs

_MODULE = "rbc.workflows.functional"
_ANAT_XFM = Path("anat2tpl.h5")
_SYM_XFM = Path("anat2sym.h5")
_REGRESSORS: tuple[Literal["36-parameter", "aCompCor"], ...] = (
    "36-parameter",
    "aCompCor",
)


class _Mocks(NamedTuple):
    resample: Mock
    warp_mask: Mock
    regression: Mock
    bandpass: Mock


@contextmanager
def _patch_core() -> Generator[_Mocks, None, None]:
    """Patch every core call made by the functional workflow."""
    unused = (
        "deoblique_and_reorient",
        "truncate_trs",
        "despike_bold",
        "extract_motion_reference",
        "fsl_motion_correction",
        "slice_timing_correction",
        "apply_motion_transforms",
        "bold_masking",
        "coregister_bold_to_t1w",
        "generate_exec_folder",
        "mat_to_itk",
        "_warp_mask_to_bold_space",
        "compute_regressors",
        "bandpass_regressor_file",
    )
    patches = [patch(f"{_MODULE}.{name}") for name in unused]
    for p in patches:
        p.start()
    try:
        with (
            patch(f"{_MODULE}.resample_bold_to_template") as resample,
            patch(f"{_MODULE}._warp_mask_to_template") as warp_mask,
            patch(f"{_MODULE}.apply_regression") as regression,
            patch(f"{_MODULE}.apply_regression_bandpass") as bandpass,
        ):
            yield _Mocks(resample, warp_mask, regression, bandpass)
    finally:
        for p in patches:
            p.stop()


def _run(anat_to_symtemplate: Path | None = None) -> FunctionalOutputs:
    path = Path("in.nii.gz")
    return single_session_preprocess(
        in_bold=path,
        t1w_brain=path,
        wm_bbr_mask=path,
        brain_mask=path,
        csf_mask=path,
        wm_mask=path,
        anat_to_template=_ANAT_XFM,
        metadata=Mock(tr=2.0, slice_timing=None),
        regressor_set=_REGRESSORS,
        anat_to_symtemplate=anat_to_symtemplate,
    )


class TestSingleSessionPreprocessVmhc:
    """Behaviour with and without ``anat_to_symtemplate``."""

    def test_default_has_no_symmetric_processing(self) -> None:
        """Without the symmetric warp, nothing extra runs."""
        with _patch_core() as mocks:
            outputs = _run()
        assert mocks.resample.call_count == 1
        assert mocks.warp_mask.call_count == 1
        assert mocks.bandpass.call_count == len(_REGRESSORS)
        assert outputs.sym_cleaned_bold is None
        assert outputs.sym_brain_mask is None

    def test_symmetric_warp_adds_resample_mask_and_bandpass(self) -> None:
        """With the symmetric warp, BOLD and mask also go to symmetric space."""
        with _patch_core() as mocks:
            outputs = _run(_SYM_XFM)
        standard, symmetric = (c.kwargs for c in mocks.resample.call_args_list)
        assert standard["anat_to_template"] == _ANAT_XFM
        assert standard["template"] == REGISTRATION_TEMPLATES.brain_2mm
        assert symmetric["anat_to_template"] == _SYM_XFM
        assert symmetric["template"] == SYMMETRIC_TEMPLATES.brain_2mm
        assert mocks.warp_mask.call_args.args[1:] == (
            SYMMETRIC_TEMPLATES.brain_2mm,
            _SYM_XFM,
        )
        assert mocks.bandpass.call_count == 2 * len(_REGRESSORS)
        assert mocks.regression.call_count == len(_REGRESSORS)
        assert outputs.sym_cleaned_bold is not None
        assert set(outputs.sym_cleaned_bold) == set(_REGRESSORS)
        assert outputs.sym_brain_mask is not None

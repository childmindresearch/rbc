"""Unit tests for the anatomical workflow's VMHC option."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

from rbc.workflows.anatomical import single_session_preprocess
from rbc_resources import REGISTRATION_TEMPLATES, SYMMETRIC_TEMPLATES

if TYPE_CHECKING:
    from collections.abc import Generator

_MODULE = "rbc.workflows.anatomical"
_T1W = Path("t1w.nii.gz")


@contextmanager
def _patch_core() -> Generator[tuple[Mock, list[Mock]], None, None]:
    """Patch core calls; yield the ants_registration mock and its two results."""
    results = [
        Mock(anat_to_template=Mock(spec=Path), template_to_anat=Mock(spec=Path))
        for _ in range(2)
    ]
    with (
        patch(f"{_MODULE}.deoblique_and_reorient"),
        patch(f"{_MODULE}.ants_brain_extraction"),
        patch(f"{_MODULE}.fsl_segmentation"),
        patch(f"{_MODULE}.fsl_tissue_masks"),
        patch(f"{_MODULE}.fsl_wm_bbr_mask"),
        patch(f"{_MODULE}.ants_registration", side_effect=results) as registration,
    ):
        yield registration, results


def _templates(registration: Mock) -> list[Path]:
    return [c.kwargs["registration_template"] for c in registration.call_args_list]


class TestSingleSessionPreprocessVmhc:
    """Registration behaviour with and without ``vmhc``."""

    def test_default_registers_once_to_standard_template(self) -> None:
        """Without vmhc, only the standard registration runs; no sym outputs."""
        with _patch_core() as (registration, (standard, _)):
            outputs = single_session_preprocess(_T1W)
        assert _templates(registration) == [REGISTRATION_TEMPLATES.brain_1mm]
        assert outputs.anat_to_template_xfm is standard.anat_to_template
        assert outputs.anat_to_symtemplate_xfm is None
        assert outputs.symtemplate_to_anat_xfm is None

    def test_vmhc_adds_symmetric_registration(self) -> None:
        """With vmhc, a second registration feeds only the symmetric outputs."""
        with _patch_core() as (registration, (standard, symmetric)):
            outputs = single_session_preprocess(_T1W, vmhc=True)
        assert _templates(registration) == [
            REGISTRATION_TEMPLATES.brain_1mm,
            SYMMETRIC_TEMPLATES.brain_1mm,
        ]
        assert outputs.anat_to_template_xfm is standard.anat_to_template
        assert outputs.template_to_anat_xfm is standard.template_to_anat
        assert outputs.anat_to_symtemplate_xfm is symmetric.anat_to_template
        assert outputs.symtemplate_to_anat_xfm is symmetric.template_to_anat

"""Unit tests for BIDS export/resolve functions.

Tests use real Bids instances (not mocks) so that BIDS entity validation
actually runs. This catches bugs like unsanitized atlas or regressor names.
"""

from __future__ import annotations

from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from rbc.bids.anatomical import export_anatomical
from rbc.bids.functional import export_functional, resolve_functional
from rbc.bids.metrics import export_metrics, resolve_metrics
from rbc.bids.qc import export_qc, resolve_qc
from rbc.context import RunContext
from rbc.workflows.anatomical import AnatomicalOutputs
from rbc.workflows.functional import FunctionalOutputs
from rbc.workflows.metrics import MetricsOutputs

if TYPE_CHECKING:
    from rbc.bids import Bids


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dummy(workdir: Path, name: str) -> Path:
    """Create a dummy file and return its path."""
    p = workdir / name
    p.write_bytes(b"\x00")
    return p


def _make_anat_outputs(w: Path, *, vmhc: bool = False) -> AnatomicalOutputs:
    return AnatomicalOutputs(
        brain=_dummy(w, "brain.nii.gz"),
        brain_mask=_dummy(w, "brain_mask.nii.gz"),
        brain_tpl=_dummy(w, "brain_tpl.nii.gz"),
        csf_mask=_dummy(w, "csf_mask.nii.gz"),
        gm_mask=_dummy(w, "gm_mask.nii.gz"),
        wm_mask=_dummy(w, "wm_mask.nii.gz"),
        wm_bbr_mask=_dummy(w, "wm_bbr_mask.nii.gz"),
        anat_to_template_xfm=_dummy(w, "anat_to_template_xfm.nii.gz"),
        template_to_anat_xfm=_dummy(w, "template_to_anat_xfm.nii.gz"),
        anat_to_symtemplate_xfm=_dummy(w, "anat_to_sym_xfm.nii.gz") if vmhc else None,
        symtemplate_to_anat_xfm=_dummy(w, "sym_to_anat_xfm.nii.gz") if vmhc else None,
    )


def _make_func_outputs(w: Path, regressors: list[str]) -> FunctionalOutputs:
    return FunctionalOutputs(
        reoriented_bold=_dummy(w, "reoriented.nii.gz"),
        truncated_bold=_dummy(w, "truncated.nii.gz"),
        despiked_bold=_dummy(w, "despiked.nii.gz"),
        sbref=_dummy(w, "sbref.nii.gz"),
        distortion_corrected_ref=None,
        distortion_warp=None,
        stc_bold=_dummy(w, "stc.nii.gz"),
        preproc_bold=_dummy(w, "preproc.nii.gz"),
        motion_params=_dummy(w, "motion.1D"),
        rms_rel=_dummy(w, "rms_rel.rms"),
        rms_abs=_dummy(w, "rms_abs.rms"),
        mat_dir=w / "mat",
        bold_mask=_dummy(w, "mask.nii.gz"),
        skull_stripped_bold=_dummy(w, "skull_stripped.nii.gz"),
        bold_to_anat_matrix=_dummy(w, "bold2anat.txt"),
        bold_to_anat_itk=_dummy(w, "bold2anat_itk.txt"),
        template_bold=_dummy(w, "template_bold.nii.gz"),
        regressed_bold={r: _dummy(w, f"regressed_{r}.nii.gz") for r in regressors},
        cleaned_bold={r: _dummy(w, f"cleaned_{r}.nii.gz") for r in regressors},
        regressor_file={r: _dummy(w, f"regressors_{r}.1D") for r in regressors},
        bpf_regressor_file={r: _dummy(w, f"regressors_bpf_{r}.1D") for r in regressors},
        template_brain_mask=_dummy(w, "template_mask.nii.gz"),
    )


def _make_metrics_outputs(w: Path, atlases: list[str]) -> MetricsOutputs:
    return MetricsOutputs(
        alff=_dummy(w, "alff.nii.gz"),
        falff=_dummy(w, "falff.nii.gz"),
        alff_smooth=_dummy(w, "alff_smooth.nii.gz"),
        falff_smooth=_dummy(w, "falff_smooth.nii.gz"),
        alff_zscored=_dummy(w, "alff_z.nii.gz"),
        falff_zscored=_dummy(w, "falff_z.nii.gz"),
        reho=_dummy(w, "reho.nii.gz"),
        reho_smooth=_dummy(w, "reho_smooth.nii.gz"),
        reho_zscored=_dummy(w, "reho_z.nii.gz"),
        timeseries={a: _dummy(w, f"ts_{a}.tsv") for a in atlases},
        correlation_matrix={a: _dummy(w, f"corr_{a}.tsv") for a in atlases},
    )


@pytest.fixture
def pipe_ctx(tmp_path: Path) -> RunContext:
    """RunContext with a temp output directory."""
    return RunContext(sub="01", ses="baseline", output_dir=tmp_path / "output")


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    """Working directory for dummy source files."""
    w = tmp_path / "work"
    w.mkdir()
    return w


@pytest.fixture
def anat_bids(pipe_ctx: RunContext) -> Bids:
    """Bids builder for anat datatype."""
    return pipe_ctx.bids(datatype="anat")


@pytest.fixture
def func_bids(pipe_ctx: RunContext) -> Bids:
    """Bids builder for func datatype."""
    return pipe_ctx.bids(datatype="func", entities={"task": "rest", "run": 1})


# ---------------------------------------------------------------------------
# Anatomical exports
# ---------------------------------------------------------------------------


class TestExportAnatomical:
    """Tests for export_anatomical."""

    def test_creates_9_files(
        self, anat_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """All 9 anatomical outputs are saved."""
        outputs = _make_anat_outputs(workdir)
        export_anatomical(anat_bids, outputs)
        saved = list(pipe_ctx.output_dir.rglob("*.*"))
        assert len(saved) == 9

    def test_filenames_contain_expected_entities(
        self, anat_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """Output filenames contain sub and ses entities."""
        outputs = _make_anat_outputs(workdir)
        export_anatomical(anat_bids, outputs)
        for p in pipe_ctx.output_dir.rglob("*.*"):
            assert "sub-01" in p.name
            assert "ses-baseline" in p.name

    def test_template_space_t1w_has_space_entity(
        self, anat_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """Template-space T1w is saved with the MNI space entity."""
        outputs = _make_anat_outputs(workdir)
        export_anatomical(anat_bids, outputs)
        mni_files = [
            p.name
            for p in pipe_ctx.output_dir.rglob("*.*")
            if "space-MNI152NLin6Asym" in p.name
        ]
        assert len(mni_files) == 1
        assert "T1w" in mni_files[0]
        assert "desc-brain" in mni_files[0]

    def test_vmhc_exports_symmetric_transforms(
        self, anat_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """Symmetric transforms are exported only when present."""
        export_anatomical(anat_bids, _make_anat_outputs(workdir, vmhc=True))
        names = [p.name for p in pipe_ctx.output_dir.rglob("*.*")]
        sym = [n for n in names if "MNI152NLin6Sym" in n]
        assert len(sym) == 2
        assert any("from-T1w_to-MNI152NLin6Sym" in n for n in sym)
        assert any("from-MNI152NLin6Sym_to-T1w" in n for n in sym)

    def test_no_vmhc_exports_no_symmetric_transforms(
        self, anat_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """Default outputs contain no symmetric-space files."""
        export_anatomical(anat_bids, _make_anat_outputs(workdir))
        assert not [p for p in pipe_ctx.output_dir.rglob("*.*") if "NLin6Sym" in p.name]


# ---------------------------------------------------------------------------
# Functional exports
# ---------------------------------------------------------------------------


class TestExportFunctional:
    """Tests for export_functional."""

    def test_returns_mni_builder(self, func_bids: Bids, workdir: Path) -> None:
        """export_functional returns a Bids builder with MNI space."""
        outputs = _make_func_outputs(workdir, ["36-parameter"])
        mni = export_functional(func_bids, outputs, regressors=["36-parameter"])
        path = mni.path(suffix="bold")
        assert "space-MNI152NLin6Asym" in path.name

    def test_sanitizes_regressor_labels(
        self, func_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """Regressor names with hyphens are sanitized in filenames."""
        outputs = _make_func_outputs(workdir, ["36-parameter"])
        export_functional(func_bids, outputs, regressors=["36-parameter"])
        all_names = [p.name for p in pipe_ctx.output_dir.rglob("*.*")]
        reg_files = [n for n in all_names if "reg-" in n]
        for name in reg_files:
            assert "36parameter" in name
            assert "36-parameter" not in name

    def test_file_count_single_regressor(
        self, func_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """Correct file count with one regressor.

        8 native-space fixed + 2 regressor files (raw + filtered)
        + 2 per-regressor MNI + 2 fixed MNI = 14.
        """
        outputs = _make_func_outputs(workdir, ["36-parameter"])
        export_functional(func_bids, outputs, regressors=["36-parameter"])
        saved = list(pipe_ctx.output_dir.rglob("*.*"))
        assert len(saved) == 14

    def test_file_count_two_regressors(
        self, func_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """Correct file count with two regressors.

        8 fixed + 4 regressor files (2x raw + 2x filtered)
        + 4 per-regressor MNI + 2 fixed MNI = 18.
        """
        regs = ["36-parameter", "aCompCor"]
        outputs = _make_func_outputs(workdir, regs)
        export_functional(func_bids, outputs, regressors=regs)
        saved = list(pipe_ctx.output_dir.rglob("*.*"))
        assert len(saved) == 18

    def test_symmetric_outputs_exported(
        self, func_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """Symmetric BOLD and mask are written under the symmetric space."""
        regs = ["36-parameter"]
        outputs = _make_func_outputs(workdir, regs)._replace(
            sym_cleaned_bold={"36-parameter": _dummy(workdir, "sym_bold.nii.gz")},
            sym_brain_mask=_dummy(workdir, "sym_mask.nii.gz"),
        )
        mni = export_functional(func_bids, outputs, regressors=regs)
        names = sorted(
            p.name
            for p in pipe_ctx.output_dir.rglob("*.*")
            if "space-MNI152NLin6Sym" in p.name
        )
        assert len(names) == 2
        assert names[0].endswith("desc-bold_mask.nii.gz")
        assert "reg-36parameter" in names[1]
        assert "desc-preproc" in names[1]
        assert names[1].endswith("_bold.nii.gz")
        assert "space-MNI152NLin6Asym" in mni.path(suffix="bold").name


class TestResolveFunctionalVmhc:
    """Tests for the vmhc option on resolve_functional."""

    def test_default_skips_symmetric_xfm(self) -> None:
        """Without vmhc, the symmetric warp is not queried."""
        anat_q = Mock()
        inputs = resolve_functional(anat_q, Mock())
        assert "anat_to_symtemplate" not in inputs

    def test_vmhc_resolves_symmetric_xfm(self) -> None:
        """With vmhc, the T1w-to-symmetric warp is queried."""
        anat_q = Mock()
        inputs = resolve_functional(anat_q, Mock(), vmhc=True)
        assert "anat_to_symtemplate" in inputs
        assert anat_q.expect.call_args.kwargs["extra"]["to"] == "MNI152NLin6Sym"

    def test_missing_symmetric_xfm_hints_at_anatomical(self) -> None:
        """A missing symmetric warp says how to produce it."""

        def expect(*_: object, **kwargs: dict[str, str]) -> Path:
            if kwargs.get("extra", {}).get("to") == "MNI152NLin6Sym":
                raise FileNotFoundError("missing")
            return Path("found")

        anat_q = Mock(expect=Mock(side_effect=expect))
        with pytest.raises(FileNotFoundError, match="rbc anatomical --vmhc"):
            resolve_functional(anat_q, Mock(), vmhc=True)


# ---------------------------------------------------------------------------
# Metrics exports
# ---------------------------------------------------------------------------


class TestExportMetrics:
    """Tests for export_metrics."""

    def test_sanitizes_atlas_labels(
        self, func_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """Atlas names with underscores are sanitized in filenames."""
        mni = func_bids.derive(space="MNI152NLin6Asym")
        outputs = _make_metrics_outputs(workdir, ["schaefer_200"])
        export_metrics(mni, outputs, regressor="36-parameter", atlases=["schaefer_200"])
        atlas_files = [
            p.name for p in pipe_ctx.output_dir.rglob("*.*") if "atlas-" in p.name
        ]
        assert len(atlas_files) > 0
        for name in atlas_files:
            assert "atlas-schaefer200" in name
            assert "schaefer_200" not in name

    def test_sanitizes_regressor_labels(
        self, func_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """Regressor names with hyphens are sanitized in filenames."""
        mni = func_bids.derive(space="MNI152NLin6Asym")
        outputs = _make_metrics_outputs(workdir, ["aal"])
        export_metrics(mni, outputs, regressor="36-parameter", atlases=["aal"])
        all_names = [p.name for p in pipe_ctx.output_dir.rglob("*.*")]
        reg_files = [n for n in all_names if "reg-" in n]
        assert len(reg_files) > 0
        for name in reg_files:
            assert "reg-36parameter" in name

    def test_file_count_single_atlas(
        self, func_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """9 scalar maps + 2 atlas files = 11."""
        mni = func_bids.derive(space="MNI152NLin6Asym")
        outputs = _make_metrics_outputs(workdir, ["schaefer_200"])
        export_metrics(mni, outputs, regressor="aCompCor", atlases=["schaefer_200"])
        saved = list(pipe_ctx.output_dir.rglob("*.*"))
        assert len(saved) == 11

    def test_file_count_multiple_atlases(
        self, func_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """9 scalar maps + 2 * 2 atlas files = 13."""
        atlases = ["schaefer_200", "aal"]
        mni = func_bids.derive(space="MNI152NLin6Asym")
        outputs = _make_metrics_outputs(workdir, atlases)
        export_metrics(mni, outputs, regressor="aCompCor", atlases=atlases)
        saved = list(pipe_ctx.output_dir.rglob("*.*"))
        assert len(saved) == 13

    def test_vmhc_exported_in_symmetric_space(
        self, func_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """The VMHC map is written under the symmetric space."""
        mni = func_bids.derive(space="MNI152NLin6Asym")
        outputs = _make_metrics_outputs(workdir, ["aal"])._replace(
            vmhc=_dummy(workdir, "vmhc.nii.gz")
        )
        export_metrics(mni, outputs, regressor="36-parameter", atlases=["aal"])
        names = [
            p.name
            for p in pipe_ctx.output_dir.rglob("*.*")
            if "space-MNI152NLin6Sym" in p.name
        ]
        assert len(names) == 1
        assert names[0].endswith("reg-36parameter_desc-smooth_vmhc.nii.gz")


class TestResolveMetricsVmhc:
    """Tests for the vmhc option on resolve_metrics."""

    def test_default_skips_symmetric_inputs(self) -> None:
        """Without vmhc, no symmetric derivative is queried."""
        mni_q = Mock()
        inputs = resolve_metrics(mni_q, Mock(), regressor="36-parameter")
        assert "sym_cleaned_bold" not in inputs
        assert "sym_brain_mask" not in inputs
        mni_q.derive.assert_not_called()

    def test_vmhc_resolves_symmetric_inputs(self) -> None:
        """With vmhc, the symmetric BOLD and mask are queried."""
        mni_q = Mock()
        inputs = resolve_metrics(mni_q, Mock(), regressor="36-parameter", vmhc=True)
        mni_q.derive.assert_called_once_with(space="MNI152NLin6Sym")
        sym_q = mni_q.derive.return_value
        assert inputs["sym_brain_mask"] is sym_q.expect.return_value
        assert inputs["sym_cleaned_bold"] is sym_q.expect.return_value

    def test_missing_symmetric_input_hints_at_functional(self) -> None:
        """A missing symmetric derivative says how to produce it."""
        mni_q = Mock()
        mni_q.derive.return_value.expect.side_effect = FileNotFoundError("missing")
        with pytest.raises(FileNotFoundError, match="rbc functional --vmhc"):
            resolve_metrics(mni_q, Mock(), regressor="36-parameter", vmhc=True)


# ---------------------------------------------------------------------------
# QC exports
# ---------------------------------------------------------------------------


class TestExportQC:
    """Tests for export_qc."""

    def test_sanitizes_regressor_labels(
        self, func_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """Regressor names with hyphens are sanitized in QC filenames."""
        from dataclasses import dataclass

        @dataclass
        class _FakeQC:
            qc_file: dict[str, Path] = field(default_factory=dict)
            sym_qc_file: Path | None = None

        mni = func_bids.derive(space="MNI152NLin6Asym")
        qc = _FakeQC(qc_file={"36-parameter": _dummy(workdir, "qc.tsv")})
        export_qc(mni, qc, regressors=["36-parameter"])  # type: ignore[arg-type]
        saved = list(pipe_ctx.output_dir.rglob("*.tsv"))
        assert len(saved) == 1
        assert "reg-36parameter" in saved[0].name

    def test_file_count_two_regressors(
        self, func_bids: Bids, workdir: Path, pipe_ctx: RunContext
    ) -> None:
        """One QC file per regressor."""
        from dataclasses import dataclass

        @dataclass
        class _FakeQC:
            qc_file: dict[str, Path] = field(default_factory=dict)
            sym_qc_file: Path | None = None

        regs = ["36-parameter", "aCompCor"]
        mni = func_bids.derive(space="MNI152NLin6Asym")
        qc = _FakeQC(qc_file={r: _dummy(workdir, f"qc_{r}.tsv") for r in regs})
        export_qc(mni, qc, regressors=regs)  # type: ignore[arg-type]
        saved = list(pipe_ctx.output_dir.rglob("*.tsv"))
        assert len(saved) == 2

    @pytest.mark.parametrize("vmhc", [True, False])
    def test_sym_qc_file(
        self, func_bids: Bids, workdir: Path, pipe_ctx: RunContext, *, vmhc: bool
    ) -> None:
        """The symmetric TSV is saved in its own space only when present."""
        from rbc.workflows.qc import QCOutputs

        qc = QCOutputs(
            qc_file={"36-parameter": _dummy(workdir, "qc.tsv")},
            sym_qc_file=_dummy(workdir, "sym.tsv") if vmhc else None,
        )
        mni = func_bids.derive(space="MNI152NLin6Asym")
        export_qc(mni, qc, regressors=["36-parameter"])
        saved = [p.name for p in pipe_ctx.output_dir.rglob("*MNI152NLin6Sym*")]
        if not vmhc:
            assert saved == []
            return
        assert len(saved) == 1
        assert saved[0].endswith("_space-MNI152NLin6Sym_desc-norm_quality.tsv")


def test_resolve_qc_missing_sym_mask() -> None:
    """A missing symmetric mask points to `rbc functional --vmhc`."""
    func_mni = Mock()
    func_mni.derive.return_value.expect.side_effect = FileNotFoundError("no mask")
    with pytest.raises(FileNotFoundError, match="rbc functional --vmhc"):
        resolve_qc(
            Mock(), func_mni, Mock(), Mock(), regressors=["36-parameter"], vmhc=True
        )

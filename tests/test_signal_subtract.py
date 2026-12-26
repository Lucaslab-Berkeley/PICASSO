"""Tests for subtracting fitted particles from micrographs."""

import json
from typing import ClassVar

import mrcfile
import numpy as np
import pandas as pd
import pytest
import torch
from leopard_em.pydantic_models.config import PreprocessingFilters
from leopard_em.utils.image_processing import volume_to_rfft_fourier_slice

from picasso.config import SignalSubtractConfig
from picasso.core.core_signal_subtract import (
    core_subtract_particles,
    ctf_kwargs_from_results,
    deduplicate_particles,
    fit_amplitudes,
    parse_mag_matrix,
    parse_zernikes,
    particle_absolute_defocus,
    particle_euler_angles,
    place_models,
    render_particle_models,
    soft_disc,
    whitening_filter,
)

BOX = 32


def _template(box: int = BOX) -> torch.Tensor:
    """Asymmetric template: three compact Gaussian blobs near the centre."""
    z, y, x = torch.meshgrid(
        *(torch.arange(box, dtype=torch.float32) - box // 2,) * 3, indexing="ij"
    )
    vol = torch.zeros(box, box, box)
    for (cz, cy, cx), amp in (((0, 0, 0), 1.0), ((2, 4, -1), 0.7), ((-3, -2, 4), 0.5)):
        vol += amp * torch.exp(
            -((z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2) / (2 * 2.0**2)
        )
    return vol


def _table(
    centres: np.ndarray, angles: np.ndarray, micrograph: str = "mic.mrc"
) -> pd.DataFrame:
    n = len(centres)
    return pd.DataFrame(
        {
            "refined_pos_y_img": centres[:, 0],
            "refined_pos_x_img": centres[:, 1],
            "refined_phi": angles[:, 0],
            "refined_theta": angles[:, 1],
            "refined_psi": angles[:, 2],
            "refined_relative_defocus": np.zeros(n),
            "defocus_u": np.full(n, 8000.0),
            "defocus_v": np.full(n, 7600.0),
            "astigmatism_angle": np.full(n, 30.0),
            "pixel_size": np.full(n, 1.0),
            "refined_pixel_size": np.full(n, 1.0),
            "voltage": np.full(n, 300.0),
            "spherical_aberration": np.full(n, 2.7),
            "amplitude_contrast_ratio": np.full(n, 0.07),
            "phase_shift": np.zeros(n),
            "ctf_B_factor": np.zeros(n),
            "refined_scaled_mip": np.linspace(10, 9, n),
            "micrograph_path": [micrograph] * n,
        }
    )


def _render(table: pd.DataFrame, template: torch.Tensor) -> torch.Tensor:
    u, v = particle_absolute_defocus(table)
    return render_particle_models(
        volume_to_rfft_fourier_slice(template),
        particle_euler_angles(table),
        u,
        v,
        torch.tensor(table["astigmatism_angle"].to_numpy(), dtype=torch.float32),
        ctf_kwargs_from_results(table, (BOX, BOX)),
    )


def _synthetic(amplitudes, centres, angles, shape=(256, 256), noise=3.0, seed=0):
    """Particles in noise; noise is relative to the particle image's sd, so the
    particles carry a small share of the power, as in a micrograph."""
    template = _template()
    table = _table(np.asarray(centres), np.asarray(angles, dtype=float))
    disc = soft_disc((BOX, BOX), 12.0, 15.0, torch.device("cpu"))
    models = _render(table, template) * disc
    image = place_models(models, np.asarray(centres), np.asarray(amplitudes), shape)
    scale = float(image.std())
    gen = torch.Generator().manual_seed(seed)
    image = image + noise * scale * torch.randn(shape, generator=gen)
    return image, template, table


class TestParsing:
    """Results-table columns written by CTF refinement."""

    def test_mag_matrix_string_and_list(self):
        expected = torch.tensor([[1.0, 0.1], [0.2, 0.9]])
        assert torch.allclose(parse_mag_matrix("[1.0,0.1,0.2,0.9]"), expected)
        assert torch.allclose(parse_mag_matrix([[1.0, 0.1], [0.2, 0.9]]), expected)
        assert parse_mag_matrix(float("nan")) is None
        with pytest.raises(ValueError):
            parse_mag_matrix("[1, 2, 3]")

    def test_zernikes(self):
        z = parse_zernikes(json.dumps({"Z31c": -1.0, "Z31s": 3.5}))
        assert set(z) == {"Z31c", "Z31s"}
        assert float(z["Z31s"]) == pytest.approx(3.5)
        assert parse_zernikes(float("nan")) is None

    def test_ctf_kwargs_b_factor_override(self):
        table = _table(np.array([[50, 50]]), np.zeros((1, 3)))
        table["ctf_B_factor"] = 60.0
        assert ctf_kwargs_from_results(table, (BOX, BOX))["ctf_B_factor"] == 60.0
        assert ctf_kwargs_from_results(table, (BOX, BOX), 0.0)["ctf_B_factor"] == 0.0


class TestDeduplicate:
    """Non-maximum suppression of duplicate picks."""

    def test_keeps_best_within_radius(self):
        centres = np.array([[0, 0], [3, 4], [30, 0]])
        keep = deduplicate_particles(centres, np.array([1.0, 2.0, 0.5]), 10.0)
        assert keep.tolist() == [False, True, True]

    def test_none_keeps_all(self):
        centres = np.array([[0, 0], [0, 0]])
        assert deduplicate_particles(centres, np.array([1.0, 2.0]), None).all()


class TestSoftDisc:
    """Footprint mask."""

    def test_values(self):
        disc = soft_disc((BOX, BOX), 8.0, 12.0, torch.device("cpu"))
        assert disc[BOX // 2, BOX // 2] == 1.0
        assert disc[BOX // 2, BOX // 2 + 13] == 0.0
        assert 0.0 < disc[BOX // 2, BOX // 2 + 10] < 1.0


class TestFit:
    """Joint whitened least squares."""

    def test_recovers_overlapping_amplitudes(self):
        gen = torch.Generator().manual_seed(1)
        models = torch.randn(3, 16, 16, generator=gen)
        centres = np.array([[20, 20], [26, 24], [40, 40]])  # first two overlap
        truth = np.array([1.0, 2.0, 0.5])
        image = place_models(models, centres, truth, (64, 64))
        fit = fit_amplitudes(image, models, centres, "joint")
        assert np.allclose(fit.amplitudes, truth, atol=1e-6)
        assert fit.gram[0, 1] != 0.0 and fit.gram[0, 2] == 0.0

    def test_global_mode_is_one_value(self):
        gen = torch.Generator().manual_seed(2)
        models = torch.randn(2, 16, 16, generator=gen)
        centres = np.array([[20, 20], [44, 44]])
        image = place_models(models, centres, np.array([1.5, 1.5]), (64, 64))
        fit = fit_amplitudes(image, models, centres, "global")
        assert np.allclose(fit.amplitudes, 1.5, atol=1e-6)


class TestRender:
    """Forward model."""

    def test_shape_and_identity_magnification(self):
        table = _table(
            np.array([[50, 50], [70, 60]]), np.array([[10, 40, 70], [200, 120, 15]])
        )
        plain = _render(table, _template())
        assert plain.shape == (2, BOX, BOX)
        assert torch.isfinite(plain).all()
        assert not torch.allclose(
            plain[0], plain[1], atol=1e-3 * float(plain.abs().max())
        )
        table["mag_matrix"] = "[1.0,0.0,0.0,1.0]"
        identity = _render(table, _template())
        assert torch.allclose(plain, identity, atol=1e-4 * float(plain.abs().max()))


class TestWhiteningFilter:
    """The whitening filter of a micrograph's rfft."""

    def test_accepts_non_contiguous_rfft(self):
        # A GPU rfftn returns its result in column order; imitate that on the CPU.
        image = torch.randn(64, 64, generator=torch.Generator().manual_seed(0))
        rfft = torch.fft.rfftn(image, dim=(-2, -1))
        column_order = rfft.mT.contiguous().mT
        assert not column_order.is_contiguous()
        filters = PreprocessingFilters()
        expected = whitening_filter(filters, rfft, rfft.shape[-2:])
        result = whitening_filter(filters, column_order, rfft.shape[-2:])
        assert torch.equal(result, expected)


class TestCoreSubtract:
    """One micrograph end to end."""

    centres: ClassVar = [[40, 40], [52, 60], [90, 88]]
    angles: ClassVar = [[10, 40, 70], [200, 120, 15], [90, 60, 300]]

    def _run(self, image, template, table, **kwargs):
        return core_subtract_particles(
            image=image,
            template=template,
            particles=table,
            preprocessing_filters=PreprocessingFilters(),
            footprint_radii=(12.0, 15.0),
            **kwargs,
        )

    def test_recovers_amplitudes_and_removes_signal(self):
        truth = np.array([1.0, 1.5, 0.8])
        image, template, table = _synthetic(truth, self.centres, self.angles)
        result = self._run(image, template, table)
        assert result.keep.all()
        assert np.all(np.abs(result.amplitudes - truth) < 4 * result.standard_errors)
        assert np.all(result.signal_before > 10)
        # each particle's own signal is gone to the noise level (re-whitened image)
        assert np.all(np.abs(result.signal_after) < 4)
        assert result.summary["n_negative_amplitudes"] == 0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_gpu_matches_cpu(self):
        truth = np.array([1.0, 1.5, 0.8])
        image, template, table = _synthetic(truth, self.centres, self.angles)
        cpu = self._run(image, template, table)
        gpu = self._run(image.cuda(), template.cuda(), table)
        np.testing.assert_allclose(gpu.amplitudes, cpu.amplitudes, rtol=1e-3)
        difference = (gpu.subtracted.cpu() - cpu.subtracted.cpu()).abs().max()
        assert float(difference) < 1e-3 * float(image.std())

    def test_duplicate_row_is_dropped(self):
        truth = np.array([1.0, 1.5, 0.8])
        image, template, table = _synthetic(truth, self.centres, self.angles)
        duplicate = table.iloc[[0]].copy()
        duplicate["refined_pos_x_img"] += 1
        duplicate["refined_scaled_mip"] = 5.0
        table = pd.concat([table, duplicate], ignore_index=True)
        result = self._run(image, template, table)
        assert result.keep.tolist() == [True, True, True, False]
        assert np.isnan(result.amplitudes[3])
        assert np.all(
            np.abs(result.amplitudes[:3] - truth) < 4 * result.standard_errors[:3]
        )


class TestConfig:
    """SignalSubtractConfig validation."""

    def test_rejects_unknown_mode(self):
        with pytest.raises(ValueError):
            SignalSubtractConfig(amplitude_mode="ridge")

    def test_rejects_inverted_radii(self):
        with pytest.raises(ValueError):
            SignalSubtractConfig(footprint_inner_radius=20, footprint_outer_radius=10)

    def test_default_radii_scale_with_box(self):
        assert SignalSubtractConfig().footprint_radii((512, 512)) == pytest.approx(
            (192.0, 235.52)
        )


class TestManager:
    """SignalSubtractManager writes its outputs."""

    def test_subtract_all(self, tmp_path):
        from picasso.managers import SignalSubtractManager

        truth = np.array([1.0, 1.5, 0.8])
        centres, angles = TestCoreSubtract.centres, TestCoreSubtract.angles
        image, template, table = _synthetic(truth, centres, angles)
        mic = tmp_path / "mic.mrc"
        with mrcfile.new(mic) as m:
            m.set_data(image.numpy().astype(np.float32))
            m.voxel_size = 1.0
        tpl = tmp_path / "template.mrc"
        with mrcfile.new(tpl) as m:
            m.set_data(template.numpy().astype(np.float32))
        results = tmp_path / "results"
        results.mkdir()
        table["micrograph_path"] = str(mic)
        table.to_csv(results / "mic_results.csv", index=False)

        manager = SignalSubtractManager(
            input_config={
                "template_path": str(tpl),
                "template_box_size": [BOX, BOX],
                "results_directory": str(results),
            },
            output_config={"output_directory": str(tmp_path / "out")},
            computational_config={"gpu_ids": "cpu"},
            signal_subtract_config={
                "footprint_inner_radius": 12,
                "footprint_outer_radius": 15,
            },
        )
        summary = manager.subtract_all()["mic_results.csv"]
        assert summary["n_fitted"] == 3
        out = tmp_path / "out"
        assert (out / "mic_subtracted.mrc").exists()
        assert (out / "mic_subtracted_model.mrc").exists()
        assert (out / "signal_subtract_summary.json").exists()
        written = pd.read_csv(out / "mic_results_subtracted.csv")
        dev = (written["subtract_amplitude"] - truth) / written["subtract_amplitude_se"]
        assert np.all(np.abs(dev) < 4)
        with mrcfile.open(out / "mic_subtracted.mrc") as m:
            assert m.data.shape == image.shape

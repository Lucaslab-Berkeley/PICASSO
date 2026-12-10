"""Astigmatism start, tilt geometry and 1D-spatial search window in the CTF estimate.

The astigmatism search itself lives in torch-ctf-estimation
(``search_astigmatism_2d``) and is tested there.
"""

from __future__ import annotations

import pytest
import torch
from torch_ctf import calculate_ctf_2d
from torch_ctf_estimation.models import CTFFittingParams, OpticalParams

import picasso.core.core_ctf_estimate as core_module
from picasso.config import CtfEstimateFittingConfig
from picasso.core.core_ctf_estimate import core_estimate_ctf

PIXEL_A = 1.4
DEFOCUS_UM = 1.2
# torch-ctf astigmatism (half of defocus_u - defocus_v): u - v = 300 A.
ASTIG_UM = 0.015


def _astigmatic_image(size: int, angle_deg: float, seed: int) -> torch.Tensor:
    """White noise filtered by an astigmatic CTF, plus a white noise floor."""
    gen = torch.Generator().manual_seed(seed)
    ctf = calculate_ctf_2d(
        defocus=DEFOCUS_UM,
        astigmatism=ASTIG_UM,
        astigmatism_angle=angle_deg,
        voltage=300.0,
        spherical_aberration=2.7,
        amplitude_contrast=0.07,
        phase_shift=0.0,
        pixel_size=PIXEL_A,
        image_shape=(size, size),
        rfft=True,
        fftshift=False,
    )
    noise = torch.randn(size, size, generator=gen)
    signal = torch.fft.irfft2(torch.fft.rfft2(noise) * ctf, s=(size, size))
    return signal + 0.3 * torch.randn(size, size, generator=gen)


def _optical_params() -> OpticalParams:
    return OpticalParams(
        pixel_spacing_angstroms=PIXEL_A,
        voltage_kev=300.0,
        spherical_aberration_mm=2.7,
        amplitude_contrast_fraction=0.07,
        target_pixel_spacing_angstroms=PIXEL_A,
    )


def _fitting_params(**kwargs) -> CTFFittingParams:
    return CTFFittingParams(
        defocus_grid_resolution=(1, 1, 1),
        frequency_fit_range_angstroms=(30.0, 5.0),
        defocus_range_microns=(0.3, 3.0),
        patch_sidelength=256,
        optimize_envelope_1d=False,
        n_iterations_2d=100,
        **kwargs,
    )


@pytest.mark.parametrize(("angle_deg", "seed"), [(30.0, 0), (120.0, 1)])
def test_estimate_recovers_astigmatism(angle_deg: float, seed: int):
    """300 A astigmatism used to collapse to the 0.01 A floor of the 2D fit."""
    image = _astigmatic_image(768, angle_deg, seed)
    result = core_estimate_ctf(
        image=image,
        optical_params=_optical_params(),
        fitting_params=_fitting_params(),
        device=torch.device("cpu"),
    )
    r2d = result.result2d
    u_minus_v_a = (r2d.defocus_u - r2d.defocus_v) * 1.0e4
    expected_angle = angle_deg if angle_deg <= 90.0 else angle_deg - 180.0
    assert u_minus_v_a == pytest.approx(2 * ASTIG_UM * 1.0e4, abs=30.0)
    assert r2d.astigmatism_angle == pytest.approx(expected_angle, abs=3.0)
    assert (r2d.defocus_u - r2d.defocus_v) / 2 == pytest.approx(r2d.astigmatism)
    assert (r2d.defocus_u + r2d.defocus_v) / 2 == pytest.approx(DEFOCUS_UM, abs=0.005)
    assert result.stage_defocus_A["astig_2d_A"] == pytest.approx(u_minus_v_a)
    assert result.stage_defocus_A["astig_search_A"] == pytest.approx(
        2 * ASTIG_UM * 1.0e4, abs=60.0
    )


@pytest.mark.parametrize(
    "routing",
    [
        {"use_1d_defocus_for_spatial": True},
        {"defocus_model": "linear", "linear_fix_defocus_0_from_1x1": True},
    ],
)
def test_estimate_recovers_astigmatism_via_1x1_fit(routing: dict):
    """The routes that take the astigmatism from a 1x1 (patch-mean) fit."""
    image = _astigmatic_image(768, 30.0, 0)
    fitting = _fitting_params(**routing).model_copy(
        update={"defocus_grid_resolution": (1, 2, 2)}
    )
    r2d = core_estimate_ctf(
        image=image,
        optical_params=_optical_params(),
        fitting_params=fitting,
        device=torch.device("cpu"),
    ).result2d
    u_minus_v_a = (r2d.defocus_u - r2d.defocus_v) * 1.0e4
    assert u_minus_v_a == pytest.approx(2 * ASTIG_UM * 1.0e4, abs=30.0)
    assert r2d.astigmatism_angle == pytest.approx(30.0, abs=3.0)


def test_fitting_config_defaults_and_yaml_fields():
    """The YAML fields are torch-ctf-estimation's CTFFittingParams fields."""
    base = _fitting_params().model_dump()
    cfg = CtfEstimateFittingConfig(**base)
    assert isinstance(cfg, CTFFittingParams)
    assert cfg.astigmatism_search is True
    assert cfg.astigmatism_search_max_angstroms == 5000.0
    cfg = CtfEstimateFittingConfig(
        **{**base, "astigmatism_search": False, "astigmatism_lr_angstroms": 40.0}
    )
    assert cfg.astigmatism_search is False
    assert cfg.astigmatism_lr_angstroms == 40.0
    with pytest.raises(ValueError):
        CtfEstimateFittingConfig(**{**base, "astigmatism_lr_angstroms": 0.0})


def test_linear_tilt_uses_both_image_lengths(monkeypatch):
    """The tilt axis and magnitude use (h, w), not min(h, w), on non-square images."""
    seen: list[object] = []
    real = core_module.linear_tilt_axis_and_magnitude_deg

    def spy(result2d, pixel_spacing, image_size):
        seen.append(image_size)
        return real(result2d, pixel_spacing, image_size)

    monkeypatch.setattr(core_module, "linear_tilt_axis_and_magnitude_deg", spy)
    gen = torch.Generator().manual_seed(0)
    image = torch.randn(384, 640, generator=gen)
    fitting = _fitting_params(defocus_model="linear").model_copy(
        update={"defocus_grid_resolution": (1, 2, 2), "n_iterations_2d": 3}
    )
    core_estimate_ctf(
        image=image,
        optical_params=_optical_params(),
        fitting_params=fitting,
        device=torch.device("cpu"),
    )
    assert seen == [(384, 640)]


def test_1d_spatial_passes_the_search_window(monkeypatch):
    """spatial_1d_defocus_window_microns reaches the per-patch 1D fits."""
    seen: dict[str, float] = {}

    def stub(**kwargs):
        seen["window"] = kwargs["defocus_search_window_microns"]
        raise RuntimeError("stop")

    monkeypatch.setattr(core_module, "defocus_field_from_1d_fits", stub)
    fitting = _fitting_params(
        use_1d_defocus_for_spatial=True,
        spatial_1d_defocus_window_microns=0.4,
    ).model_copy(update={"defocus_grid_resolution": (1, 2, 2), "n_iterations_2d": 3})
    with pytest.raises(RuntimeError, match="stop"):
        core_estimate_ctf(
            image=_astigmatic_image(512, 30.0, 0),
            optical_params=_optical_params(),
            fitting_params=fitting,
            device=torch.device("cpu"),
        )
    assert seen["window"] == 0.4

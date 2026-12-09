"""Astigmatism search, start values and defocus_u/v units in the CTF estimate."""

from __future__ import annotations

import pytest
import torch
from torch_ctf import calculate_ctf_2d
from torch_ctf_estimation.models import (
    CTFFittingParams,
    Defocus2DResults,
    LinearDefocusModel,
    OpticalParams,
)

from picasso.config import CtfEstimateFittingConfig
from picasso.core.core_ctf_estimate import core_estimate_ctf
from picasso.core.core_ctf_estimate_astigmatism import (
    defocus_uv_from_astigmatism,
    search_astigmatism_2d,
    start_astigmatism_um,
)

PIXEL_A = 1.4
DEFOCUS_UM = 1.2
# torch-ctf astigmatism (half of defocus_u - defocus_v): u - v = 300 A.
ASTIG_UM = 0.015


def _ctf2(shape: tuple[int, int], astig_um: float, angle_deg: float) -> torch.Tensor:
    ctf = calculate_ctf_2d(
        defocus=DEFOCUS_UM,
        astigmatism=astig_um,
        astigmatism_angle=angle_deg,
        voltage=300.0,
        spherical_aberration=2.7,
        amplitude_contrast=0.07,
        phase_shift=0.0,
        pixel_size=PIXEL_A,
        image_shape=shape,
        rfft=True,
        fftshift=False,
    )
    return ctf**2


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


def test_defocus_uv_is_mean_plus_minus_torch_ctf_astigmatism():
    """torch-ctf's astigmatism is half of u - v (Leopard-EM reads it back so)."""
    result = Defocus2DResults(
        defocus_model=LinearDefocusModel(
            defocus_0=1.2, defocus_gradient_magnitude=0.0, defocus_gradient_angle=0.0
        ),
        defocus_model_type="linear",
        # torch-ctf-estimation's mean +- A / 2
        defocus_u=1.2 + 0.0075,
        defocus_v=1.2 - 0.0075,
        astigmatism=0.015,
        astigmatism_angle=30.0,
    )
    fixed = defocus_uv_from_astigmatism(result)
    assert fixed.defocus_u == pytest.approx(1.215)
    assert fixed.defocus_v == pytest.approx(1.185)
    assert abs(fixed.defocus_u - fixed.defocus_v) / 2 == pytest.approx(0.015)
    assert fixed.astigmatism_angle == 30.0


def test_start_astigmatism_never_zero():
    """torch-ctf-estimation replaces a start of 0 with 0.05 um (500 A)."""
    assert start_astigmatism_um(0.0) > 0.0
    assert start_astigmatism_um(0.0) < 0.001
    assert start_astigmatism_um(0.02) == 0.02


@pytest.mark.parametrize("angle_deg", [20.0, 110.0])
def test_search_recovers_model_spectrum(angle_deg: float):
    shape = (256, 256)
    gen = torch.Generator().manual_seed(1)
    spectrum = _ctf2(shape, ASTIG_UM, angle_deg)
    spectrum = spectrum + 0.2 * torch.rand(spectrum.shape, generator=gen)
    astig_um, found_angle, cc = search_astigmatism_2d(
        patch_power_spectra=spectrum[None, None, None],
        defocus_um=DEFOCUS_UM,
        phase_shift_deg=0.0,
        frequency_fit_range_angstroms=(30.0, 5.0),
        pixel_spacing_angstroms=PIXEL_A,
        voltage_kev=300.0,
        spherical_aberration_mm=2.7,
        amplitude_contrast_fraction=0.07,
        max_astigmatism_um=0.25,
        astigmatism_step_um=0.0025,
    )
    assert astig_um == pytest.approx(ASTIG_UM, abs=0.0006)
    assert found_angle == pytest.approx(angle_deg, abs=1.5)
    assert cc > 0.5


def test_search_rejects_bad_steps():
    with pytest.raises(ValueError):
        search_astigmatism_2d(
            patch_power_spectra=torch.ones(1, 1, 1, 64, 33),
            defocus_um=DEFOCUS_UM,
            phase_shift_deg=0.0,
            frequency_fit_range_angstroms=(30.0, 5.0),
            pixel_spacing_angstroms=PIXEL_A,
            voltage_kev=300.0,
            spherical_aberration_mm=2.7,
            amplitude_contrast_fraction=0.07,
            max_astigmatism_um=0.25,
            astigmatism_step_um=0.0,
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
    base = _fitting_params()
    cfg = CtfEstimateFittingConfig(**base.model_dump())
    assert cfg.astigmatism_search is True
    assert cfg.astigmatism_search_max_angstroms == 5000.0
    cfg = CtfEstimateFittingConfig(
        **base.model_dump(),
        astigmatism_search=False,
        astigmatism_lr_angstroms=40.0,
    )
    assert cfg.astigmatism_search is False
    assert cfg.astigmatism_lr_angstroms == 40.0
    with pytest.raises(ValueError):
        CtfEstimateFittingConfig(**base.model_dump(), astigmatism_lr_angstroms=0.0)

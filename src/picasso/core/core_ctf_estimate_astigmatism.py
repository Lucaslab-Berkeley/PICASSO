"""Astigmatism start values and units for the 2D CTF estimate.

torch-ctf-estimation's 2D fit refines torch-ctf's astigmatism ``A`` (half of
``defocus_u - defocus_v``) and its angle with Adam. Its defaults start ``A`` at
0.05 um with a 0.05 um step. Adam's first step is always +-lr, so whenever the
loss prefers less than 0.05 um the first step lands on the 1e-6 um floor. From
there the fit does not recover: the angle has almost no gradient at ``A ~ 0``
and the misaligned angle pushes ``A`` down. Every micrograph then reports
0.01 A of astigmatism.

PICASSO therefore searches a grid over (``A``, angle) on the patch-mean
spectrum, CTFFIND-style, and starts the 2D fit there with steps small enough
to stay near that start.

torch-ctf builds the defocus map as ``defocus + A cos(2 (theta - angle))``, so
``defocus_u = mean + A`` and ``defocus_v = mean - A``; Leopard-EM reads them
back with ``A = |defocus_u - defocus_v| / 2``. torch-ctf-estimation reports
``mean +- A / 2``; :func:`defocus_uv_from_astigmatism` corrects that.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch_ctf_estimation.estimate_ctf_2d.ctf_loss_2d import compute_ctf2_t
from torch_grid_utils import fftfreq_grid

if TYPE_CHECKING:
    from torch_ctf_estimation.models import Defocus2DResults, LaserParams

# Fine pass around the coarse optimum: astigmatism step as a fraction of the
# coarse step, and the angle half-width and step in degrees.
_FINE_ASTIG_FRACTION = 0.2
_FINE_ANGLE_HALF_WIDTH_DEG = 6.0
_FINE_ANGLE_STEP_DEG = 1.0
# torch-ctf-estimation clamps the astigmatism at 1e-6 um and replaces a start
# of 0 with 0.05 um, so never start below this.
_MIN_START_ASTIGMATISM_UM = 5.0e-4


def _masked_zncc(models: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
    """Zero-normalised cross-correlation of each model row with ``data``."""
    models = models - models.mean(dim=-1, keepdim=True)
    models = models / (models.norm(dim=-1, keepdim=True) + 1e-12)
    data = data - data.mean()
    data = data / (data.norm() + 1e-12)
    return models @ data


def search_astigmatism_2d(
    *,
    patch_power_spectra: torch.Tensor,
    defocus_um: float,
    phase_shift_deg: float,
    frequency_fit_range_angstroms: tuple[float, float],
    pixel_spacing_angstroms: float,
    voltage_kev: float,
    spherical_aberration_mm: float,
    amplitude_contrast_fraction: float,
    max_astigmatism_um: float,
    astigmatism_step_um: float,
    angle_step_deg: float = 5.0,
    envelope_B: float = 0.0,
    laser_params: LaserParams | None = None,
    axis_mask: torch.Tensor | None = None,
    use_amplitude: bool = False,
) -> tuple[float, float, float]:
    """Grid-search torch-ctf astigmatism and angle on the patch-mean spectrum.

    Parameters
    ----------
    patch_power_spectra : torch.Tensor
        Background-subtracted patch spectra, ``(..., ph, pw)`` rfft, not
        fftshifted (the 2D fit's input). All leading dimensions are averaged.
    defocus_um : float
        Mean defocus held fixed during the search (the 1D estimate).
    phase_shift_deg : float
        Phase shift held fixed during the search.
    frequency_fit_range_angstroms : tuple[float, float]
        (low, high) resolution band in Angstroms.
    pixel_spacing_angstroms : float
        Pixel spacing of the spectra.
    voltage_kev, spherical_aberration_mm, amplitude_contrast_fraction : float
        Optics for the CTF model.
    max_astigmatism_um : float
        Largest torch-ctf astigmatism (half of ``defocus_u - defocus_v``)
        searched.
    astigmatism_step_um : float
        Coarse astigmatism step; the fine pass uses a fifth of it.
    angle_step_deg : float
        Coarse angle step in degrees over [0, 180).
    envelope_B : float
        B-factor of the model envelope (as in the 2D fit).
    laser_params, axis_mask, use_amplitude
        As for the 2D fit.

    Returns
    -------
    tuple[float, float, float]
        ``(astigmatism_um, angle_deg, zncc)``: the best torch-ctf astigmatism,
        its angle in [0, 180) and the correlation there.
    """
    if max_astigmatism_um <= 0.0 or astigmatism_step_um <= 0.0:
        raise ValueError("max_astigmatism_um and astigmatism_step_um must be > 0")
    device = patch_power_spectra.device
    dtype = patch_power_spectra.dtype
    ph, pw = patch_power_spectra.shape[-2:]
    image_shape = (int(ph), int((pw - 1) * 2))
    mean_ps = patch_power_spectra.reshape(-1, ph, pw).mean(dim=0)

    low_ang, high_ang = frequency_fit_range_angstroms
    radius = fftfreq_grid(
        image_shape=image_shape,
        rfft=True,
        fftshift=False,
        norm=True,
        device=device,
    )
    mask = (radius >= pixel_spacing_angstroms / low_ang) & (
        radius <= pixel_spacing_angstroms / high_ang
    )
    if axis_mask is not None:
        mask = mask & (axis_mask.to(device) > 0.5)
    data = mean_ps[mask]

    # Same B envelope as the 2D fit (torch-fourier-filter's b_envelope).
    env_2d = torch.exp(-envelope_B * (radius / pixel_spacing_angstroms) ** 2 / 4.0)
    env_2d = env_2d.to(dtype)
    ones = torch.ones_like(env_2d)

    def score(astig_um: torch.Tensor, angle_deg: torch.Tensor) -> torch.Tensor:
        n = astig_um.numel()
        model = compute_ctf2_t(
            defocus_t=torch.full((n,), defocus_um, device=device, dtype=dtype),
            phase_shift_t=torch.full((n,), phase_shift_deg, device=device, dtype=dtype),
            astig_clamped=astig_um.clamp(min=1.0e-6),
            astig_angle_clamped=angle_deg,
            image_shape=image_shape,
            pixel_spacing_angstroms=pixel_spacing_angstroms,
            voltage_kev=voltage_kev,
            spherical_aberration_mm=spherical_aberration_mm,
            amplitude_contrast_fraction=amplitude_contrast_fraction,
            env_2d=env_2d,
            bp_filter=ones,
            laser_params=laser_params,
            use_amplitude=use_amplitude,
        )
        return _masked_zncc(model[:, mask], data)

    def grid_best(
        astigs: torch.Tensor, angles: torch.Tensor
    ) -> tuple[float, float, float]:
        best = (-float("inf"), 0.0, 0.0)
        with torch.no_grad():
            for angle in angles.tolist():
                cc = score(astigs, torch.full_like(astigs, angle))
                i = int(torch.argmax(cc))
                if float(cc[i]) > best[0]:
                    best = (float(cc[i]), float(astigs[i]), angle)
        return best

    astigs = torch.arange(
        0.0,
        max_astigmatism_um + 0.5 * astigmatism_step_um,
        astigmatism_step_um,
        device=device,
        dtype=dtype,
    )
    angles = torch.arange(0.0, 180.0, angle_step_deg, device=device, dtype=dtype)
    _cc, a0, phi0 = grid_best(astigs, angles)

    fine_step = astigmatism_step_um * _FINE_ASTIG_FRACTION
    fine_astigs = torch.arange(
        max(a0 - astigmatism_step_um, 0.0),
        a0 + astigmatism_step_um + 0.5 * fine_step,
        fine_step,
        device=device,
        dtype=dtype,
    )
    half_width = max(_FINE_ANGLE_HALF_WIDTH_DEG, angle_step_deg)
    fine_angles = torch.arange(
        phi0 - half_width,
        phi0 + half_width + 0.5 * _FINE_ANGLE_STEP_DEG,
        _FINE_ANGLE_STEP_DEG,
        device=device,
        dtype=dtype,
    )
    cc, a1, phi1 = grid_best(fine_astigs, fine_angles)
    return a1, phi1 % 180.0, cc


def start_astigmatism_um(astigmatism_um: float) -> float:
    """Start value for torch-ctf-estimation (it replaces 0 with 0.05 um)."""
    return max(float(astigmatism_um), _MIN_START_ASTIGMATISM_UM)


def defocus_uv_from_astigmatism(result2d: Defocus2DResults) -> Defocus2DResults:
    """Set ``defocus_u/v`` to ``mean +- A`` from torch-ctf's astigmatism ``A``.

    torch-ctf-estimation reports ``mean +- A / 2``, half the fitted
    difference. The mean is kept.
    """
    if result2d.defocus_u is None or result2d.defocus_v is None:
        return result2d
    mean = (float(result2d.defocus_u) + float(result2d.defocus_v)) / 2.0
    astig = abs(float(result2d.astigmatism or 0.0))
    return result2d.model_copy(
        update={"defocus_u": mean + astig, "defocus_v": mean - astig}
    )

"""Tests for the template envelope fit (a smooth radial correction to the template)."""

from typing import Any

import numpy as np
import pytest
import torch
from leopard_em.analysis.analytic_null import (
    RadialBins,
    TemplateMoments,
    null_moments,
    random_slice_rings,
)

from picasso.core.core_ctf_refine_loss import compute_particle_z_scores
from picasso.core.template_envelope import (
    EnvelopeObjective,
    EnvelopePieces,
    EnvelopeSpline,
    PoseNeighbourhood,
    fit_envelope,
    held_out_check,
    micrograph_pieces,
    search_template_moments,
    write_envelope_csv,
)

# --------------------------------------------------------------------------- #
# The spline
# --------------------------------------------------------------------------- #


def test_spline_is_linear_flat_outside_and_monotone_when_asked():
    spline = EnvelopeSpline.uniform(7, (100.0, 2.0))
    assert spline.knot_frequency[0] == pytest.approx(0.01)
    assert spline.knot_frequency[-1] == pytest.approx(0.5)
    k = np.linspace(0.0, 0.7, 50)
    lv = np.array([0.0, 0.1, -0.2, 0.3, 0.0, 0.1, -0.1])
    np.testing.assert_allclose(spline.basis(k) @ lv, spline.log_h(lv, k), atol=1e-12)
    outside = spline.log_h(lv, np.array([0.0, 0.005, 0.6, 0.9]))
    np.testing.assert_allclose(outside, [0.0, 0.0, -0.1, -0.1], atol=1e-12)
    np.testing.assert_allclose(spline.log_h(lv, spline.knot_frequency), lv, atol=1e-12)
    damped = spline.log_values(np.array([0.3, -2.0, 1.0, 0.0, 0.5, -1.0]), True)
    assert damped[0] == 0.0 and np.all(np.diff(damped) <= 0)
    assert np.allclose(spline.log_values(spline.initial_params(False)), 0.0)
    k_curve, h_curve = spline.correction_curve(lv)
    assert k_curve[0] == 0 and k_curve[-1] == pytest.approx(1.0)
    np.testing.assert_allclose(np.log(h_curve), spline.log_h(lv, k_curve), atol=1e-12)
    assert h_curve[0] == pytest.approx(1.0)  # the first knot is held at 0


def test_correction_csv(tmp_path):
    spline = EnvelopeSpline.uniform(5, (50.0, 3.0))
    lv = np.array([0.0, 0.2, -0.1, 0.3, -0.4])
    k, h = spline.correction_curve(lv, max_frequency=0.5, n_samples=51)
    path = tmp_path / "correction.csv"
    write_envelope_csv(path, k, h, comments={"log_values": lv.tolist()})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("# log_values: [0.0, 0.2")
    assert lines[1] == "frequency,envelope"
    data = np.array([[float(v) for v in row.split(",")] for row in lines[2:]])
    np.testing.assert_allclose(data[:, 0], k, atol=1e-9)
    np.testing.assert_allclose(data[:, 1], h, rtol=1e-8)
    with pytest.raises(ValueError):
        write_envelope_csv(path, k[1:], h[1:])  # does not start at 0
    with pytest.raises(ValueError):
        write_envelope_csv(path, k, -h)


def test_neighbourhood_grid():
    centred = PoseNeighbourhood(random_offset=False)
    rotvec, defocus, shifts = centred.sample(np.random.default_rng(0))
    assert rotvec.shape == (27, 3) and defocus.shape == (3,) and shifts.shape == (9, 2)
    assert np.any(np.all(rotvec == 0, axis=1)) and 0.0 in defocus
    np.testing.assert_allclose(defocus, [-200.0, 0.0, 200.0])
    _, defocus, shifts = PoseNeighbourhood().sample(np.random.default_rng(1))
    assert np.all(np.abs(defocus) <= 300.0) and np.all(np.abs(shifts) <= 1.5)


# --------------------------------------------------------------------------- #
# Scoring and fitting on synthetic pieces
# --------------------------------------------------------------------------- #

GRID = (64, 64)


def _flat_moments(bins: RadialBins) -> TemplateMoments:
    return TemplateMoments(
        bins=bins,
        box_shape=GRID,
        power=torch.ones(1, bins.n_bins, dtype=torch.float64),
        mean_power=torch.zeros(1, bins.n_bins, dtype=torch.float64),
        mean_projection=torch.zeros(1, *GRID),
        energy=torch.full(GRID, 1.0 / (GRID[0] * GRID[1])),
        counts=bins.counts(GRID),
        n_orientations=2,
    )


def _pieces(signal: np.ndarray, n: int = 400, groups: int = 4, seed: int = 0):
    """Particles whose best h is proportional to ``signal`` (flat noise per bin)."""
    bins = RadialBins.uniform_sqrt(24)
    moments = _flat_moments(bins)
    counts = moments.counts
    gen = torch.Generator().manual_seed(seed)
    noise = 0.05 * torch.randn(n, 1, bins.n_bins, 1, generator=gen)
    s = torch.as_tensor(signal, dtype=torch.float32) * (counts > 0)
    correlation = s[None, None, :, None] * (1.0 + noise) * 0.02 + 0.002 * noise
    return EnvelopePieces(
        bins=bins,
        pixel_size=1.0,
        correlation=correlation.float(),
        power=counts[None, None, :].expand(n, 1, -1).clone(),
        local_power=torch.ones(n, bins.n_bins, dtype=torch.float64),
        mean_bins=torch.zeros(n, 1, bins.n_bins, dtype=torch.float64),
        group=np.arange(n) % groups,
        moments=[moments] * groups,
        micrographs=[f"m{g}" for g in range(groups)],
    )


def test_z_without_a_filter_is_the_direct_z():
    bins = RadialBins.uniform_sqrt(24)
    pieces = _pieces(np.ones(bins.n_bins))
    null = null_moments(pieces.moments[0], pieces.local_power, pieces.mean_bins)
    direct = (pieces.correlation.double().sum(2) - null.mean[:, None, None]) / (
        null.std[:, None, None]
    )
    np.testing.assert_allclose(
        pieces.z().numpy(), direct.flatten(1).amax(1).numpy(), rtol=1e-10
    )
    # an overall factor changes nothing
    np.testing.assert_allclose(
        pieces.z(3.0 * np.ones(bins.n_bins)).numpy(), pieces.z().numpy(), rtol=1e-10
    )


def test_fit_recovers_the_matched_filter():
    """With flat noise, z is largest for h proportional to the signal per bin."""
    bins = RadialBins.uniform_sqrt(24)
    k = bins.centres  # pixel size 1: cycles / px = 1/A
    signal = np.exp(-((np.sqrt(k) - 0.45) ** 2) / 0.03)
    pieces = _pieces(signal)
    spline = EnvelopeSpline.uniform(7, (50.0, 2.5))
    fit = fit_envelope(pieces, spline, max_evaluations=3000)
    inside = (k > 1 / 50) & (k < 1 / 2.5) & (pieces.moments[0].counts.numpy() > 0)
    r = np.corrcoef(np.log(fit.filter[inside]), np.log(signal[inside]))[0, 1]
    assert r > 0.95, r
    assert fit.z_change > 0.01
    # a threshold that rises with sharpness pulls the fit towards blur
    high = k > 0.15

    def threshold(h):
        if h is None:
            return 5.0
        return 5.0 * float(np.exp(0.2 * np.mean(np.log(h[high]))))

    damped = fit_envelope(pieces, spline, threshold, max_evaluations=3000)
    assert damped.threshold_change < fit.threshold_change + 1e-12
    assert np.mean(np.log(damped.filter[high])) < np.mean(np.log(fit.filter[high]))
    held = held_out_check(pieces, spline, None, max_evaluations=1000)
    assert len(held["halves"]) == 2
    for half in held["halves"]:
        assert half["held_out"] > 0.0


# --------------------------------------------------------------------------- #
# Pieces of real projections, against the CTF refinement loss
# --------------------------------------------------------------------------- #

SIZE = 32


def _band_limited_volume(size: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    volume = torch.randn(size, size, size, generator=gen)
    freq = torch.fft.fftfreq(size)
    radius = torch.sqrt(
        freq[:, None, None] ** 2
        + freq[None, :, None] ** 2
        + torch.fft.rfftfreq(size)[None, None, :] ** 2
    )
    spectrum = torch.fft.rfftn(volume) * (radius < 0.4)
    return torch.fft.irfftn(spectrum, s=volume.shape)


def _backend_kwargs(n: int) -> dict[str, Any]:
    try:
        from leopard_em.utils.fourier_slice import volume_to_rfft_fourier_slice
    except ImportError:  # Leopard-EM before utils.fourier_slice
        from leopard_em.utils.image_processing import volume_to_rfft_fourier_slice

    gen = torch.Generator().manual_seed(3)
    images = torch.randn(n, SIZE, SIZE, generator=gen)
    particle_dft = torch.fft.rfftn(images, dim=(-2, -1))
    particle_dft[..., 0, 0] = 0
    radius = torch.sqrt(
        torch.fft.fftfreq(SIZE)[:, None] ** 2 + torch.fft.rfftfreq(SIZE)[None, :] ** 2
    )
    return {
        "particle_stack_dft": particle_dft,
        "template_dft": volume_to_rfft_fourier_slice(_band_limited_volume(SIZE)),
        "euler_angles": torch.rand(n, 3, generator=gen)
        * torch.tensor([360.0, 180.0, 360.0]),
        "euler_angle_offsets": torch.zeros(1, 3),
        "defocus_offsets": torch.zeros(1),
        "pixel_size_offsets": torch.zeros(1),
        "defocus_u": 12000 + 50 * torch.randn(n, generator=gen),
        "defocus_v": 11600 + 50 * torch.randn(n, generator=gen),
        "defocus_angle": torch.full((n,), 30.0),
        "corr_mean": torch.zeros(n, 1, 1),
        "corr_std": torch.ones(n, 1, 1),
        "ctf_kwargs": {
            "voltage": 300.0,
            "spherical_aberration": 2.7,
            "amplitude_contrast_ratio": 0.07,
            "ctf_B_factor": 0.0,
            "phase_shift": 0.0,
            "pixel_size": 1.055,
            "template_shape": (SIZE, SIZE),
            "even_zernikes": None,
            "odd_zernikes": None,
            "mag_matrix": None,
        },
        "projective_filters": (1.0 + 0.5 * torch.cos(radius * 25.0))[None],
        "device": [torch.device("cpu")],
        "mag_matrix": None,
    }


def test_centre_pose_pieces_reproduce_the_refinement_correlation():
    """Summed over bins, the exact pose's pieces are the CTF refinement's cc."""
    kwargs = _backend_kwargs(4)
    device = torch.device("cpu")
    bins = RadialBins.uniform_sqrt(16)
    # the DFT is zero-padded (Leopard-EM's template_pad_factor), the template is SIZE
    rings = random_slice_rings(
        kwargs["template_dft"], 64, projection_shape=(SIZE, SIZE)
    )
    moments = search_template_moments(kwargs, rings, bins, np.zeros(3), device)
    exact = PoseNeighbourhood(
        angle_points=1, defocus_points=1, shift_points=1, random_offset=False
    )
    pieces = micrograph_pieces(
        dict(kwargs),
        kwargs["template_dft"],
        moments,
        exact,
        np.random.default_rng(0),
        device,
        "synthetic",
    )
    cc = compute_particle_z_scores(dict(kwargs), batch_size=4)  # mean 0, std 1
    # the refinement normalises projections to unit variance over the box:
    # norm SIZE, against unit energy here
    np.testing.assert_allclose(
        pieces.correlation[:, 0, :, 0].double().sum(-1).numpy(),
        (cc / SIZE).double().numpy(),
        rtol=2e-3,
        atol=1e-5,
    )
    assert pieces.z().shape == (4,)
    wide = micrograph_pieces(
        dict(kwargs),
        kwargs["template_dft"],
        moments,
        PoseNeighbourhood(random_offset=False),
        np.random.default_rng(0),
        device,
        "synthetic",
    )
    assert wide.correlation.shape == (4, 81, bins.n_bins, 9)
    # the neighbourhood holds the exact pose, so its best z is at least as high
    assert torch.all(wide.z() >= pieces.z() - 1e-6)


def test_knots_past_the_signal_are_tied():
    """Beyond a band-pass the boxes have no power; knots there follow the last one."""
    bins = RadialBins.uniform_sqrt(24)
    pieces = _pieces(np.ones(bins.n_bins))
    band = torch.as_tensor(bins.centres < 0.3)
    pieces.local_power = pieces.local_power * band
    assert pieces.support_frequency() < 0.3
    spline = EnvelopeSpline.uniform(7, (100.0, 2.0))  # knots up to 0.5 / A
    objective = EnvelopeObjective(pieces, spline)
    inside = int((spline.knot_frequency[1:] <= pieces.support_frequency()).sum())
    assert objective.n_free == inside < spline.n_knots - 1
    values = objective.log_values(np.linspace(0.1, 0.3, objective.n_free))
    assert len(values) == spline.n_knots
    np.testing.assert_allclose(values[inside + 1 :], values[inside])

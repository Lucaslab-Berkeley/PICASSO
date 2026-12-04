"""A smooth radial correction to the template, fitted as a search would score it.

A template's radial amplitude can be off: a missing solvent term, the wrong
sharpness, an approximate dose filter. A smooth correction h(k) on top of the
template, a natural cubic spline of log h in sqrt(|k|) through a few knots and flat
outside them, is a property of the projection, like the magnification or the beam
tilt, so it is refined here on known particles, after the optics.

What decides detection is each particle's z as a search finds it, against the
search's threshold. Three things change with h and are all taken into account:

* **The null.** A search normalises each pixel by the mean and standard deviation of
  the correlation over its hypotheses. Both change with h. They are analytic, from
  per-bin pieces at each particle (Leopard-EM's ``analytic_null.moments``).
* **The best nearby pose.** A search reports the best of the grid points near a
  particle, not its exact pose. Sharper templates gain more from that maximum and
  lose more between grid points, so each particle is scored on a neighbourhood of
  poses (orientation, defocus and position steps like the search's, at a random
  offset) and the best one is kept. Scoring only at the exact pose favours blurred
  templates.
* **The threshold.** The 1-false-positive threshold rises as the template sharpens.
  It comes from Leopard-EM's analytic null, re-evaluated for h
  (``analytic_null.filtered``).

The objective is mean_i log z_i(h) - log t(h), the relative change of the particles'
z over the threshold. Every term is a sum over radial bins, so the pieces are
computed once and each evaluation of h is a few tensor sums.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import roma
import torch
from leopard_em.analysis.analytic_null import (
    RadialBins,
    SliceRings,
    TemplateMoments,
    bin_correlations,
    local_bin_power,
    mean_pieces,
    null_moments,
    place_centred,
)
from leopard_em.backend.utils import EULER_ANGLE_FMT
from leopard_em.utils.ctf_utils import (
    calculate_ctf_filter_stack_full_args,
    move_ctf_kwargs_tensors_to_device,
)
from scipy.interpolate import CubicSpline  # type: ignore[import-untyped]
from scipy.optimize import minimize  # type: ignore[import-untyped]
from torch_fourier_slice import extract_central_slices_rfft_3d, transform_slice_2d

from picasso.core.core_ctf_refine_loss import _make_rfft_hermitian

# The correction file: a radial curve, the format ttsim3d applies (and RIPPLE writes
# for its template envelopes), from 0 to 1 / A (the Nyquist frequency of a 0.5 A
# template) every 0.001 / A. The correction is flat past its last knot, so holding the
# last value beyond 1 / A is exact.
ENVELOPE_MAX_FREQUENCY = 1.0
ENVELOPE_N_SAMPLES = 1001
ENVELOPE_CSV_HEADER = "frequency,envelope"

# pylint: disable=not-callable


@dataclass(frozen=True)
class EnvelopeSpline:
    """The correction's shape: log h is a natural cubic spline in sqrt(|k|).

    Knots in 1/A; flat outside them. :meth:`correction_curve` samples h for a
    radial envelope file (:func:`write_envelope_csv`) that ttsim3d applies.

    Attributes
    ----------
    knot_frequency : np.ndarray
        Knot frequencies, 1/A, increasing.
    """

    knot_frequency: np.ndarray

    @classmethod
    def uniform(
        cls, n_knots: int = 7, resolution_range: tuple[float, float] = (100.0, 2.0)
    ) -> EnvelopeSpline:
        """Knots uniform in sqrt(|k|) between two resolutions (A)."""
        low, high = resolution_range
        s = np.linspace(math.sqrt(1.0 / low), math.sqrt(1.0 / high), n_knots)
        return cls(np.asarray(s**2))

    @property
    def n_knots(self) -> int:
        """Number of knots."""
        return len(self.knot_frequency)

    def log_h(self, log_values: np.ndarray, frequency: np.ndarray) -> np.ndarray:
        """Log of the correction at ``frequency`` (1/A)."""
        lv = np.asarray(log_values, float)
        k = np.asarray(frequency, float)
        if np.allclose(lv, lv[0]):
            return np.full(k.shape, float(lv[0]))
        sk = np.sqrt(np.asarray(self.knot_frequency, float))
        spline = CubicSpline(sk, lv, bc_type="natural")
        return np.asarray(spline(np.clip(np.sqrt(np.clip(k, 0, None)), sk[0], sk[-1])))

    def basis(self, frequency: np.ndarray) -> np.ndarray:
        """(len(frequency), n_knots): log h = basis @ log_values (linear in them)."""
        eye = np.eye(self.n_knots)
        return np.stack(
            [self.log_h(eye[j], frequency) for j in range(self.n_knots)], -1
        )

    def log_values(self, params: np.ndarray, monotone: bool = False) -> np.ndarray:
        """Knot values from the free parameters; the first knot is held at 0.

        ``monotone``: non-increasing values (a damping-only correction).
        """
        p = np.asarray(params, float)
        if monotone:
            return np.concatenate([[0.0], -np.cumsum(np.logaddexp(0.0, p))])
        return np.concatenate([[0.0], p])

    def initial_params(self, monotone: bool = False) -> np.ndarray:
        """Parameters of a flat correction (nearly flat for ``monotone``)."""
        return np.full(self.n_knots - 1, -6.0 if monotone else 0.0)

    def correction_curve(
        self,
        log_values: np.ndarray,
        max_frequency: float = ENVELOPE_MAX_FREQUENCY,
        n_samples: int = ENVELOPE_N_SAMPLES,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The correction h sampled from 0 to `max_frequency` (1/A).

        Parameters
        ----------
        log_values : np.ndarray
            Log h at the knots.
        max_frequency : float
            Last frequency, 1/A. Default 1 (the Nyquist frequency of 0.5 A voxels).
        n_samples : int
            Number of frequencies from 0 to `max_frequency`.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(frequency, h)``.
        """
        k = np.linspace(0.0, max_frequency, n_samples)
        return k, np.exp(self.log_h(log_values, k))


def write_envelope_csv(
    path: str | Path,
    frequency: np.ndarray,
    envelope: np.ndarray,
    comments: dict[str, Any] | None = None,
) -> None:
    """Write a radial envelope curve as CSV, the format ttsim3d applies.

    ``#`` comment lines (one per entry of `comments`, as ``# key: json value``),
    then the header ``frequency,envelope`` and one row per frequency: frequency in
    1/A, increasing from 0, and the (non-negative) envelope there.

    Parameters
    ----------
    path : str | Path
        Output path.
    frequency, envelope : np.ndarray
        ``(n,)`` frequencies in 1/A and the envelope at them.
    comments : dict[str, Any] | None
        Provenance, written as comment lines.
    """
    k = np.asarray(frequency, dtype=np.float64).reshape(-1)
    e = np.asarray(envelope, dtype=np.float64).reshape(-1)
    if k.size < 2 or k.size != e.size or k[0] != 0 or np.any(np.diff(k) <= 0):
        raise ValueError("frequencies must start at 0 and increase, one per value")
    if not np.all(np.isfinite(e)) or np.any(e < 0):
        raise ValueError("envelope values must be finite and non-negative")
    lines = [f"# {key}: {json.dumps(value)}" for key, value in (comments or {}).items()]
    lines.append(ENVELOPE_CSV_HEADER)
    lines += [f"{ki:.6g},{ei:.9g}" for ki, ei in zip(k, e, strict=True)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class PoseNeighbourhood:
    """The poses around each particle that a search could report it at.

    Grids of ``points`` values per axis, ``step`` apart, centred on the particle's
    refined pose; with ``random_offset`` the grid is shifted by a uniform fraction of
    a step per particle and axis, as a search's grid falls anywhere relative to the
    particle.

    Attributes
    ----------
    angle_step : float
        Orientation step, degrees (rotation-vector components about the pose).
    angle_points : int
        Grid points per rotation axis.
    defocus_step : float
        Defocus step, A.
    defocus_points : int
        Grid points in defocus.
    shift_step : float
        Position step, pixels.
    shift_points : int
        Grid points per position axis.
    random_offset : bool
        Shift each particle's grid by a random fraction of a step.
    """

    angle_step: float = 2.0
    angle_points: int = 3
    defocus_step: float = 200.0
    defocus_points: int = 3
    shift_step: float = 1.0
    shift_points: int = 3
    random_offset: bool = True

    def _axis(self, points: int, step: float, rng: np.random.Generator) -> np.ndarray:
        offset = rng.uniform(-0.5, 0.5) if self.random_offset else 0.0
        return (np.arange(points) - (points - 1) / 2 + offset) * step

    def sample(
        self, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One particle's rotation vectors (Ka, 3, rad), defocus (Kd, A), shifts (S, 2).

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
        """
        axes = [
            self._axis(self.angle_points, math.radians(self.angle_step), rng)
            for _ in range(3)
        ]
        rotvec = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        defocus = self._axis(self.defocus_points, self.defocus_step, rng)
        sy = self._axis(self.shift_points, self.shift_step, rng)
        sx = self._axis(self.shift_points, self.shift_step, rng)
        shifts = np.stack(np.meshgrid(sy, sx, indexing="ij"), -1).reshape(-1, 2)
        return rotvec, defocus, shifts


@dataclass
class EnvelopePieces:  # pylint: disable=too-many-instance-attributes
    """Per-bin pieces of every particle's z under a radial template filter.

    Attributes
    ----------
    bins : RadialBins
        Radial bins (cycles / px).
    pixel_size : float
        Pixel size, A.
    correlation : torch.Tensor
        (n, poses, bins, shifts) float32: each pose's unit-energy projection
        correlated with the particle's box, per bin and shift.
    power : torch.Tensor
        (n, poses, bins) float64: each pose's projection power per bin.
    local_power : torch.Tensor
        (n, bins) float64: the box's power per bin, weighted as the search weights it.
    mean_bins : torch.Tensor
        (n, planes, bins) float64: the box's correlation with the mean projection.
    group : np.ndarray
        (n,) micrograph index of each particle.
    moments : list[TemplateMoments]
        The search's template pieces per micrograph (unit-energy projections).
    micrographs : list[str]
        Micrograph names, by index.
    """

    bins: RadialBins
    pixel_size: float
    correlation: torch.Tensor
    power: torch.Tensor
    local_power: torch.Tensor
    mean_bins: torch.Tensor
    group: np.ndarray
    moments: list[TemplateMoments]
    micrographs: list[str] = field(default_factory=list)

    @property
    def frequency(self) -> np.ndarray:
        """Bin centres, 1/A."""
        return np.asarray(self.bins.centres / self.pixel_size)

    def to(self, device: torch.device | str) -> EnvelopePieces:
        """A copy with the tensors on ``device``."""
        return EnvelopePieces(
            bins=self.bins,
            pixel_size=self.pixel_size,
            correlation=self.correlation.to(device),
            power=self.power.to(device),
            local_power=self.local_power.to(device),
            mean_bins=self.mean_bins.to(device),
            group=self.group,
            moments=[m.to(device) for m in self.moments],
            micrographs=list(self.micrographs),
        )

    def subset(self, index: np.ndarray) -> EnvelopePieces:
        """The pieces of particles ``index``."""
        idx = torch.as_tensor(np.asarray(index), device=self.correlation.device)
        return EnvelopePieces(
            bins=self.bins,
            pixel_size=self.pixel_size,
            correlation=self.correlation[idx],
            power=self.power[idx],
            local_power=self.local_power[idx],
            mean_bins=self.mean_bins[idx],
            group=self.group[np.asarray(index)],
            moments=self.moments,
            micrographs=self.micrographs,
        )

    @staticmethod
    def concatenate(parts: Sequence[EnvelopePieces]) -> EnvelopePieces:
        """Concatenate the pieces of several micrographs (groups renumbered)."""
        groups: list[np.ndarray] = []
        moments: list[TemplateMoments] = []
        names: list[str] = []
        for part in parts:
            groups.append(part.group + len(moments))
            moments.extend(part.moments)
            names.extend(part.micrographs)
        first = parts[0]
        return EnvelopePieces(
            bins=first.bins,
            pixel_size=first.pixel_size,
            correlation=torch.cat([p.correlation for p in parts]),
            power=torch.cat([p.power for p in parts]),
            local_power=torch.cat([p.local_power for p in parts]),
            mean_bins=torch.cat([p.mean_bins for p in parts]),
            group=np.concatenate(groups),
            moments=moments,
            micrographs=names,
        )

    def support_frequency(self, relative: float = 1e-3) -> float:
        """The highest bin centre (1/A) where the particles' boxes have power.

        Bins whose mean power is below ``relative`` of the largest (beyond a
        band-pass, say) carry no signal, so a correction there is unidentifiable.
        """
        power = self.local_power.mean(0).cpu().numpy()
        keep = np.flatnonzero(power >= relative * power.max())
        return float(self.frequency[keep.max()]) if keep.size else 0.0

    def z(self, h: np.ndarray | torch.Tensor | None = None) -> torch.Tensor:
        """Each particle's best z over its neighbourhood, for filter h (per bin)."""
        device = self.correlation.device
        hb = (
            torch.ones(self.bins.n_bins, dtype=torch.float64, device=device)
            if h is None
            else torch.as_tensor(h, dtype=torch.float64, device=device)
        )
        scale = torch.sqrt(self.power.sum(-1) / (self.power * hb**2).sum(-1))
        cc = torch.einsum("nkbs,b->nks", self.correlation.double(), hb)
        cc = cc * scale[..., None]
        mean = torch.empty(cc.shape[0], dtype=torch.float64, device=device)
        std = torch.empty_like(mean)
        for g in np.unique(self.group):
            idx = torch.as_tensor(np.flatnonzero(self.group == g), device=device)
            null = null_moments(
                self.moments[int(g)], self.local_power[idx], self.mean_bins[idx], hb
            )
            mean[idx] = null.mean
            std[idx] = null.std
        z = (cc - mean[:, None, None]) / std[:, None, None]
        return z.flatten(1).amax(1)


# --------------------------------------------------------------------------- #
# Pieces of one micrograph's particles
# --------------------------------------------------------------------------- #


def _ctf_stack(
    kwargs: dict[str, Any],
    defocus_u: torch.Tensor,
    defocus_v: torch.Tensor,
    angle: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """CTFs (n, h, w // 2 + 1) at the given defoci (A) with the particles' optics."""
    ctf_kwargs = move_ctf_kwargs_tensors_to_device(dict(kwargs["ctf_kwargs"]), device)
    ctf_kwargs["mag_matrix"] = None  # the projection carries the matrix, not the CTF
    ctf = calculate_ctf_filter_stack_full_args(
        defocus_u=defocus_u,
        defocus_v=defocus_v,
        astigmatism_angle=angle,
        defocus_offsets=torch.zeros(1, device=device),
        pixel_size_offsets=torch.zeros(1, device=device),
        **{k: v for k, v in ctf_kwargs.items() if k != "astigmatism_angle"},
    )
    out: torch.Tensor = ctf.reshape(-1, *ctf.shape[-2:])
    return out


def micrograph_filters(
    kwargs: dict[str, Any],
    defocus_offsets: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """The search's template-side filters of one micrograph, per defocus plane.

    The template filter (whitening) times the CTF at the micrograph's median defocus
    plus each offset (A), with the particles' optics: (planes, h, w // 2 + 1).
    """
    du = float(torch.as_tensor(kwargs["defocus_u"]).median())
    dv = float(torch.as_tensor(kwargs["defocus_v"]).median())
    angle = float(torch.as_tensor(kwargs["defocus_angle"]).median())
    offsets = torch.as_tensor(defocus_offsets, dtype=torch.float32, device=device)
    ctf = _ctf_stack(
        kwargs, du + offsets, dv + offsets, torch.full_like(offsets, angle), device
    )
    out: torch.Tensor = kwargs["projective_filters"][:1].to(device) * ctf
    return out


def search_template_moments(
    kwargs: dict[str, Any],
    rings: SliceRings,
    bins: RadialBins,
    search_defocus_offsets: np.ndarray,
    device: torch.device,
) -> TemplateMoments:
    """The search's template pieces for one micrograph, on unit-energy projections."""
    filters = micrograph_filters(kwargs, search_defocus_offsets, device)
    return rings.moments(filters, bins, norm=1.0)


# pylint: disable=too-many-locals,too-many-arguments,too-many-positional-arguments
def micrograph_pieces(
    kwargs: dict[str, Any],
    template_dft: torch.Tensor,
    moments: TemplateMoments,
    neighbourhood: PoseNeighbourhood,
    rng: np.random.Generator,
    device: torch.device,
    name: str = "",
) -> EnvelopePieces:
    """Per-bin pieces of one micrograph's particles.

    Parameters
    ----------
    kwargs : dict[str, Any]
        The micrograph's particle backend kwargs
        (:func:`picasso.core.core_ctf_refine_utils.setup_particle_backend_for_micrograph`).
    template_dft : torch.Tensor
        The template's RFFT (as the kwargs' ``template_dft``), on ``device``.
    moments : TemplateMoments
        The search's template pieces for this micrograph
        (:func:`search_template_moments`).
    neighbourhood : PoseNeighbourhood
        Poses around each particle.
    rng : np.random.Generator
        For the neighbourhood's random offsets.
    device : torch.device
        Compute device.
    name : str
        The micrograph's name.

    Returns
    -------
    EnvelopePieces
    """
    bins = moments.bins
    particles = kwargs["particle_stack_dft"].to(device)
    n = particles.shape[0]
    box = (int(particles.shape[-2]), 2 * (int(particles.shape[-1]) - 1))
    tmpl = (int(template_dft.shape[-2]), 2 * (int(template_dft.shape[-1]) - 1))
    boxes = torch.fft.irfftn(particles, s=box, dim=(-2, -1)).double()
    window = moments.window(box).to(device)
    local = local_bin_power(torch.fft.rfftn(boxes * window, dim=(-2, -1)), box, bins)
    means = mean_pieces(torch.fft.rfftn(boxes, dim=(-2, -1)), moments, box)
    rotation = roma.euler_to_rotmat(
        EULER_ANGLE_FMT, kwargs["euler_angles"].to(device), degrees=True
    ).float()
    mag = kwargs.get("mag_matrix")
    mag = None if mag is None else mag.to(device=device, dtype=torch.float32)
    filters = kwargs["projective_filters"].to(device)
    dc_mask = torch.ones(tmpl[0], tmpl[1] // 2 + 1, device=device)
    dc_mask[0, 0] = 0.0
    du = torch.as_tensor(kwargs["defocus_u"]).reshape(-1).expand(n).to(device)
    dv = torch.as_tensor(kwargs["defocus_v"]).reshape(-1).expand(n).to(device)
    angle = torch.as_tensor(kwargs["defocus_angle"]).reshape(-1).expand(n).to(device)
    correlation, power = [], []
    for i in range(n):
        rotvec, defocus, shifts = neighbourhood.sample(rng)
        offset = roma.rotvec_to_rotmat(torch.as_tensor(rotvec, dtype=torch.float32))
        rot = offset.to(device) @ rotation[i]  # composed as Leopard-EM composes offsets
        slices = extract_central_slices_rfft_3d(
            volume_rfft=template_dft, rotation_matrices=rot
        )
        if mag is not None:
            slices = transform_slice_2d(
                projection_image_dfts=slices,
                rfft_shape=(tmpl[0], tmpl[1] // 2 + 1),
                stack_shape=(rot.shape[0],),
                transform_matrix=mag,
            )
        slices = -torch.fft.ifftshift(slices, dim=(-2,)) * dc_mask
        d = torch.as_tensor(defocus, dtype=torch.float32, device=device)
        ctf = _ctf_stack(kwargs, du[i] + d, dv[i] + d, angle[i].expand(len(d)), device)
        filt = filters[0] if filters.shape[0] == 1 else filters[i]
        spectrum = slices[None] * (filt * ctf)[:, None]  # (defocus, angles, ...)
        spectrum = _make_rfft_hermitian(spectrum.flatten(0, 1), tmpl[1])
        proj = torch.fft.ifftshift(
            torch.fft.irfftn(spectrum, s=tmpl, dim=(-2, -1)), dim=(-2, -1)
        )
        top, bottom = proj[..., 0, :], proj[..., -1, :]
        left, right = proj[..., 1:-1, 0], proj[..., 1:-1, -1]
        proj = (
            proj - torch.cat([top, bottom, left, right], -1).mean(-1)[..., None, None]
        )
        if tmpl != box:
            proj = place_centred(proj, box)
        proj_dft = torch.fft.rfftn(proj.double(), dim=(-2, -1))
        proj_dft[..., 0, 0] = 0
        p = local_bin_power(proj_dft, box, bins)  # (poses, bins)
        energy = p.sum(-1) * box[0] * box[1]  # sum of squares, DC excluded
        proj_dft = proj_dft / energy.sqrt()[:, None, None]
        c = bin_correlations(
            particles[i].to(torch.complex128),
            proj_dft,
            box,
            bins,
            torch.as_tensor(shifts, dtype=torch.float64),
        )  # (poses, bins, shifts)
        correlation.append(c.float().cpu())
        power.append((p / energy[:, None]).cpu())
    return EnvelopePieces(
        bins=bins,
        pixel_size=float(kwargs["ctf_kwargs"]["pixel_size"]),
        correlation=torch.stack(correlation),
        power=torch.stack(power),
        local_power=local.cpu(),
        mean_bins=means.cpu(),
        group=np.zeros(n, dtype=int),
        moments=[moments.to("cpu")],
        micrographs=[name],
    )


# --------------------------------------------------------------------------- #
# The fit
# --------------------------------------------------------------------------- #

ThresholdFn = Callable[[np.ndarray | None], float]


class LinearisedThreshold:  # pylint: disable=too-few-public-methods
    """log t(h) ~ log t(1) + sum_b g_b log h_b: a threshold linear in log h per bin.

    The analytic threshold changes smoothly and nearly linearly with log h (a
    B-factor change moves it in proportion to B over +-100 A^2), and each exact
    evaluation takes a fraction of a second, so a fit uses this model: g by central
    differences per bin (2 evaluations per bin), with the exact threshold reported
    at the solution. ``centre``: linearise about this correction instead of none
    (a second pass about the first fit's solution); t(1) stays exact.
    """

    def __init__(
        self,
        threshold: ThresholdFn,
        n_bins: int,
        step: float = 0.1,
        centre: np.ndarray | None = None,
    ):
        self.exact = threshold
        self.log_t0 = math.log(threshold(None))
        self.centre = np.ones(n_bins) if centre is None else np.asarray(centre, float)
        self.log_centre_t = math.log(threshold(self.centre))
        gradient = np.zeros(n_bins)
        for b in range(n_bins):
            up = self.centre.copy()
            down = self.centre.copy()
            up[b] *= math.exp(step)
            down[b] *= math.exp(-step)
            gradient[b] = (math.log(threshold(up)) - math.log(threshold(down))) / (
                2 * step
            )
        self.gradient = gradient

    def __call__(self, h: np.ndarray | None) -> float:
        """The linearised threshold for a correction per bin."""
        if h is None:
            return math.exp(self.log_t0)
        log_h = np.log(np.clip(np.asarray(h, float), 1e-300, None))
        log_c = np.log(np.clip(self.centre, 1e-300, None))
        return math.exp(self.log_centre_t + float(self.gradient @ (log_h - log_c)))


@dataclass
class EnvelopeFit:
    """A fitted correction and how it scores.

    Attributes
    ----------
    log_values : np.ndarray
        Knot log values (the first is 0).
    filter : np.ndarray
        The correction per bin.
    objective : float
        mean log z - log threshold, minus its value without the correction.
    z_change : float
        Change of mean log z (about the relative change of z).
    threshold_change : float
        Change of log threshold.
    evaluations : int
        Objective evaluations.
    """

    log_values: np.ndarray
    filter: np.ndarray
    objective: float
    z_change: float
    threshold_change: float
    evaluations: int


class EnvelopeObjective:
    """mean_i log z_i(h) - log t(h) for corrections given by spline parameters.

    The first knot is held at 0 (an overall factor does not change z). Knots past
    the particles' signal (:meth:`EnvelopePieces.support_frequency`, e.g. beyond a
    band-pass) are unidentifiable, so they are tied to the last knot within it.
    """

    def __init__(
        self,
        pieces: EnvelopePieces,
        spline: EnvelopeSpline,
        threshold: ThresholdFn | None = None,
        monotone: bool = False,
    ) -> None:
        self.pieces = pieces
        self.spline = spline
        self.threshold = threshold
        self.monotone = monotone
        self.basis = spline.basis(pieces.frequency)
        support = pieces.support_frequency()
        inside = np.asarray(spline.knot_frequency) <= support
        self.n_free = max(1, int(inside[1:].sum()))
        self.evaluations = 0
        self.base = self.parts(None)

    def initial_params(self) -> np.ndarray:
        """Parameters of a flat (or, for ``monotone``, nearly flat) correction."""
        return np.full(self.n_free, -6.0 if self.monotone else 0.0)

    def log_values(self, params: np.ndarray) -> np.ndarray:
        """All knots' log values; knots past the signal repeat the last free one."""
        free = self.spline.log_values(params, self.monotone)  # first knot + free
        tied = np.full(self.spline.n_knots - len(free), free[-1])
        return np.concatenate([free, tied])

    def filter(self, params: np.ndarray) -> np.ndarray:
        """The correction per bin for spline parameters."""
        return np.asarray(np.exp(self.basis @ self.log_values(params)))

    def parts(self, h: np.ndarray | None) -> tuple[float, float]:
        """(mean log z, log threshold) for a correction per bin."""
        z = self.pieces.z(h)
        log_z = float(torch.log(z.clamp_min(1e-6)).mean())
        log_t = 0.0 if self.threshold is None else math.log(self.threshold(h))
        return log_z, log_t

    def __call__(self, params: np.ndarray) -> float:
        """Negative objective relative to no correction (for minimisation)."""
        self.evaluations += 1
        log_z, log_t = self.parts(self.filter(params))
        return -((log_z - self.base[0]) - (log_t - self.base[1]))

    def result(self, params: np.ndarray) -> EnvelopeFit:
        """The fit at ``params``."""
        h = self.filter(params)
        log_z, log_t = self.parts(h)
        return EnvelopeFit(
            log_values=self.log_values(params),
            filter=h,
            objective=(log_z - self.base[0]) - (log_t - self.base[1]),
            z_change=log_z - self.base[0],
            threshold_change=log_t - self.base[1],
            evaluations=self.evaluations,
        )


def fit_envelope(
    pieces: EnvelopePieces,
    spline: EnvelopeSpline,
    threshold: ThresholdFn | None = None,
    monotone: bool = False,
    max_evaluations: int = 4000,
    bound: float = 4.0,
) -> EnvelopeFit:
    """Fit the correction that maximises mean log z - log threshold.

    Powell, then Nelder-Mead from Powell's optimum (the objective is cheap, smooth
    and low-dimensional; the threshold has no gradient), within bounds on the
    parameters.

    Parameters
    ----------
    pieces : EnvelopePieces
        The particles' pieces.
    spline : EnvelopeSpline
        The correction's knots.
    threshold : ThresholdFn | None
        The search's threshold for a correction per bin (None: z only).
    monotone : bool
        Damping-only correction (non-increasing knot values).
    max_evaluations : int
        Objective evaluations per optimiser.
    bound : float
        Bound on each knot's log value (free) or on the log of each step
        (``monotone``): h stays within exp(+-bound) of the template.

    Returns
    -------
    EnvelopeFit
    """
    objective = EnvelopeObjective(pieces, spline, threshold, monotone)
    x0 = objective.initial_params()
    bounds = (
        [(-2.0 * bound - 6.0, math.log(bound))] * len(x0)
        if monotone
        else [(-bound, bound)] * len(x0)
    )
    first = minimize(
        objective,
        x0,
        method="Powell",
        bounds=bounds,
        options={"maxfev": max_evaluations, "xtol": 1e-3, "ftol": 1e-7},
    )
    second = minimize(
        objective,
        first.x,
        method="Nelder-Mead",
        bounds=bounds,
        options={
            "maxfev": max_evaluations,
            "xatol": 1e-3,
            "fatol": 1e-7,
            "adaptive": True,
        },
    )
    best = second.x if second.fun <= first.fun else first.x
    return objective.result(best)


def held_out_check(
    pieces: EnvelopePieces,
    spline: EnvelopeSpline,
    threshold: ThresholdFn | None = None,
    monotone: bool = False,
    max_evaluations: int = 4000,
    bound: float = 4.0,
) -> dict[str, Any]:
    """Fit on alternate micrographs and score on the others, both ways round.

    Returns the held-out change of mean log z - log threshold for each half, with
    the in-sample change for comparison.
    """
    names = np.asarray(pieces.micrographs)
    order = np.argsort(names)
    half = np.zeros(len(names), dtype=int)
    half[order[1::2]] = 1
    out: dict[str, Any] = {"halves": []}
    for fit_half in (0, 1):
        fit_idx = np.flatnonzero(half[pieces.group] == fit_half)
        test_idx = np.flatnonzero(half[pieces.group] != fit_half)
        if len(fit_idx) == 0 or len(test_idx) == 0:
            continue
        fit = fit_envelope(
            pieces.subset(fit_idx), spline, threshold, monotone, max_evaluations, bound
        )
        test = EnvelopeObjective(pieces.subset(test_idx), spline, threshold, monotone)
        log_z, log_t = test.parts(fit.filter)
        out["halves"].append(
            {
                "fit_micrographs": names[half == fit_half].tolist(),
                "fit_particles": len(fit_idx),
                "test_particles": len(test_idx),
                "in_sample": fit.objective,
                "held_out": (log_z - test.base[0]) - (log_t - test.base[1]),
                "held_out_z_change": log_z - test.base[0],
                "threshold_change": log_t - test.base[1],
                "log_values": fit.log_values.tolist(),
            }
        )
    return out


def timed(function: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, float]:
    """``function(*args, **kwargs)`` and the seconds it took."""
    start = time.time()
    result = function(*args, **kwargs)
    return result, time.time() - start

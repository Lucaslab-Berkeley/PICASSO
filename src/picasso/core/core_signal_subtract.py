"""Subtract fitted particles from a micrograph.

The particle model is the one CTF refinement scores (Leopard-EM's
``do_batched_orientation_cross_correlate``): the template's central Fourier slice
at the particle's refined pose, transformed by the anisotropic magnification
matrix, contrast-flipped with the DC term zeroed, times the CTF (absolute
defocus, astigmatism, Zernike aberrations, the magnification matrix and the
B-factor envelope), inverse transformed. The projective (whitening) filter is
left out, so a model is in image units up to one amplitude.

Amplitudes come from least squares in the whitened image, jointly over the
particles of a micrograph::

    minimise || W (I - sum_j a_j D M_j) ||^2

where ``W`` is the micrograph's whitening (and bandpass) filter, ``D`` the soft
circular footprint and ``M_j`` the model of particle ``j`` placed at its centre.
The normal equations ``G a = b`` use ``b_j = <W I, W D M_j>`` and the Gram matrix
``G_ij = <W D M_i, W D M_j>`` over the pixels where both boxes lie in the image,
so overlapping particles share the density they overlap on instead of both
claiming it. The scaled models are subtracted in raw image units.

Whitening is the same filter matched filtering uses, so after subtraction each
particle's matched-filter signal at its own pose drops to about zero, while
whatever the models do not describe (other particles, the solvent, noise) stays.

If the particles moved by an amount that depends on their depth
(:mod:`picasso.core.core_depth_sums`), each model is first given the blur the motion
causes in the micrograph. The same amplitudes then scale the particles' models in
sums of the same frames made for a depth-dependent search: one per defocus plane, or
one per group of frames.
"""

import json
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import roma
import torch
from leopard_em.utils.ctf_utils import calculate_ctf_filter_stack_full_args
from leopard_em.utils.image_processing import volume_to_rfft_fourier_slice
from torch_fourier_slice import extract_central_slices_rfft_3d, transform_slice_2d

if TYPE_CHECKING:
    from leopard_em.pydantic_models.config import PreprocessingFilters

    from picasso.core.core_depth_sums import DepthSums

EULER_ANGLE_FMT = "ZYZ"  # Leopard-EM's convention


@dataclass
class AmplitudeFit:
    """Result of the whitened least-squares amplitude fit.

    Attributes
    ----------
    amplitudes : np.ndarray
        (N,) fitted amplitude of each particle.
    standard_errors : np.ndarray
        (N,) standard error of each amplitude from the residual noise.
    projections : np.ndarray
        (N,) ``b_j = <W I, W D M_j>``.
    gram : np.ndarray
        (N, N) Gram matrix of the whitened, footprint-masked models.
    residual_sd : float
        Standard deviation of the whitened residual image.
    """

    amplitudes: np.ndarray
    standard_errors: np.ndarray
    projections: np.ndarray
    gram: np.ndarray
    residual_sd: float


@dataclass
class SubtractionResult:
    """Output of :func:`core_subtract_particles` for one micrograph.

    Attributes
    ----------
    subtracted : torch.Tensor
        (H, W) micrograph minus the fitted models, raw image units.
    model : torch.Tensor
        (H, W) the subtracted model image.
    keep : np.ndarray
        (N,) bool, particles kept after deduplication (the others are not fitted
        and not subtracted).
    amplitudes : np.ndarray
        (N,) fitted amplitudes (NaN for dropped particles).
    standard_errors : np.ndarray
        (N,) standard errors of the amplitudes (NaN for dropped particles).
    signal_before : np.ndarray
        (N,) matched-filter signal of each kept particle's own model in the
        whitened micrograph, in units of the whitened image's standard deviation.
    signal_after : np.ndarray
        (N,) the same after subtraction, with the subtracted micrograph
        re-whitened by its own power spectrum.
    summary : dict[str, Any]
        Scalar summary of the fit.
    plane_models : torch.Tensor | None
        (P, H, W) the fitted particles as each defocus plane's sum shows them, on the
        CPU; None without depth sums.
    group_models : torch.Tensor | None
        (G, H, W) the same for each group of frames.
    """

    subtracted: torch.Tensor
    model: torch.Tensor
    keep: np.ndarray
    amplitudes: np.ndarray
    standard_errors: np.ndarray
    signal_before: np.ndarray
    signal_after: np.ndarray
    summary: dict[str, Any] = field(default_factory=dict)
    plane_models: torch.Tensor | None = None
    group_models: torch.Tensor | None = None


# ----------------------------------------------------------------------------
# Particle table
# ----------------------------------------------------------------------------


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()


def parse_mag_matrix(value: Any) -> torch.Tensor | None:
    """Parse a results-table ``mag_matrix`` entry into a 2x2 tensor.

    Parameters
    ----------
    value : Any
        ``[a, b, c, d]`` as a list or a string (as CTF refinement writes it), a
        nested 2x2 list, or empty / NaN.

    Returns
    -------
    torch.Tensor | None
        The matrix ``[[a, b], [c, d]]``, or None when the entry is empty.
    """
    if _is_missing(value):
        return None
    if isinstance(value, str):
        text = value.replace("[", " ").replace("]", " ").replace(",", " ")
        numbers = [float(x) for x in text.split()]
    else:
        numbers = [float(x) for x in np.asarray(value, dtype=float).ravel()]
    if len(numbers) != 4 or not np.all(np.isfinite(numbers)):
        raise ValueError(f"mag_matrix must hold four finite numbers, got {value!r}")
    return torch.tensor(numbers, dtype=torch.float32).reshape(2, 2)


def parse_zernikes(value: Any) -> dict[str, torch.Tensor] | None:
    """Parse a results-table Zernike entry (a JSON dict) into tensors.

    Parameters
    ----------
    value : Any
        A JSON string such as ``{"Z31c": -1.0, "Z31s": 3.5}``, a dict, or empty.

    Returns
    -------
    dict[str, torch.Tensor] | None
        Coefficient tensors by name, or None when the entry is empty.
    """
    if _is_missing(value):
        return None
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, dict):
        raise ValueError(f"Zernike entry must be a dict, got {value!r}")
    return {k: torch.tensor(float(v), dtype=torch.float32) for k, v in parsed.items()}


def _single_value(df: pd.DataFrame, column: str) -> Any:
    values = df[column]
    if values.astype(str).nunique() > 1:
        raise ValueError(f"'{column}' must be the same for every particle of a table")
    return values.iloc[0]


def ctf_kwargs_from_results(
    df: pd.DataFrame,
    template_shape: tuple[int, int],
    ctf_b_factor: float | None = None,
) -> dict[str, Any]:
    """CTF keyword arguments for a results table, as Leopard-EM builds them.

    Parameters
    ----------
    df : pd.DataFrame
        Results table of one micrograph.
    template_shape : tuple[int, int]
        Real-space template box (height, width).
    ctf_b_factor : float | None
        B-factor to use instead of the table's ``ctf_B_factor``.

    Returns
    -------
    dict[str, Any]
        Keyword arguments for ``calculate_ctf_filter_stack_full_args``, except
        the per-particle defocus and astigmatism angle.
    """
    pixel_column = "refined_pixel_size" if "refined_pixel_size" in df else "pixel_size"
    b_factor = (
        float(_single_value(df, "ctf_B_factor"))
        if ctf_b_factor is None
        else ctf_b_factor
    )

    def get(column: str) -> Any:
        return _single_value(df, column) if column in df else None

    return {
        "voltage": float(_single_value(df, "voltage")),
        "spherical_aberration": float(_single_value(df, "spherical_aberration")),
        "amplitude_contrast_ratio": float(
            _single_value(df, "amplitude_contrast_ratio")
        ),
        "ctf_B_factor": b_factor,
        "phase_shift": float(_single_value(df, "phase_shift")),
        "pixel_size": float(df[pixel_column].mean()),
        "template_shape": template_shape,
        "even_zernikes": parse_zernikes(get("even_zernikes")),
        "odd_zernikes": parse_zernikes(get("odd_zernikes")),
        "mag_matrix": parse_mag_matrix(get("mag_matrix")),
    }


def particle_centres(df: pd.DataFrame) -> np.ndarray:
    """(N, 2) integer particle centres (y, x) in micrograph pixels.

    Uses ``refined_pos_y_img`` / ``refined_pos_x_img`` when present, else
    ``pos_y_img`` / ``pos_x_img`` (the centre of the template box in the image).
    """
    if {"refined_pos_y_img", "refined_pos_x_img"} <= set(df.columns):
        pos = df[["refined_pos_y_img", "refined_pos_x_img"]]
    else:
        pos = df[["pos_y_img", "pos_x_img"]]
    centres: np.ndarray = np.rint(pos.to_numpy(dtype=float)).astype(np.int64)
    return centres


def particle_euler_angles(df: pd.DataFrame) -> torch.Tensor:
    """(N, 3) ZYZ Euler angles in degrees, refined ones when present."""
    cols = ["refined_phi", "refined_theta", "refined_psi"]
    if not set(cols) <= set(df.columns):
        cols = ["phi", "theta", "psi"]
    return torch.tensor(df[cols].to_numpy(dtype=float), dtype=torch.float64)


def particle_absolute_defocus(df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    """(N,) absolute defocus u and v in Angstrom (micrograph plus particle offset)."""
    if (
        "refined_relative_defocus" in df
        and np.isfinite(df["refined_relative_defocus"]).all()
    ):
        relative = df["refined_relative_defocus"].to_numpy(dtype=float)
    elif "relative_defocus" in df:
        relative = df["relative_defocus"].to_numpy(dtype=float)
    else:
        relative = np.zeros(len(df))
    u = df["defocus_u"].to_numpy(dtype=float) + relative
    v = df["defocus_v"].to_numpy(dtype=float) + relative
    return torch.tensor(u, dtype=torch.float32), torch.tensor(v, dtype=torch.float32)


def particle_scores(df: pd.DataFrame, score_column: str) -> np.ndarray:
    """Ranking score per particle: ``score_column``, else scaled_mip, else mip."""
    for column in (score_column, "scaled_mip", "mip"):
        if column in df and np.isfinite(df[column]).all():
            scores: np.ndarray = df[column].to_numpy(dtype=float)
            return scores
    warnings.warn(
        "No score column found; deduplication keeps the first rows.", stacklevel=2
    )
    return -np.arange(len(df), dtype=float)


def deduplicate_particles(
    centres: np.ndarray, scores: np.ndarray, radius: float | None
) -> np.ndarray:
    """Greedy non-maximum suppression: keep the best particle within ``radius``.

    Parameters
    ----------
    centres : np.ndarray
        (N, 2) particle centres in pixels.
    scores : np.ndarray
        (N,) higher is better.
    radius : float | None
        Suppression radius in pixels (inclusive). None or 0 keeps everything.

    Returns
    -------
    np.ndarray
        (N,) bool mask of the particles kept.
    """
    n = len(centres)
    keep = np.ones(n, dtype=bool)
    if not radius or n < 2:
        return keep
    keep[:] = False
    taken = np.zeros(n, dtype=bool)
    centres = np.asarray(centres, dtype=float)
    for i in np.argsort(-np.asarray(scores, dtype=float), kind="stable"):
        if taken[i]:
            continue
        keep[i] = True
        taken |= np.hypot(*(centres - centres[i]).T) <= radius
    return keep


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------


def soft_disc(
    box_shape: tuple[int, int], inner: float, outer: float, device: torch.device
) -> torch.Tensor:
    """(h, w) mask: 1 inside ``inner``, cosine taper to 0 at ``outer``.

    Centred at (h // 2, w // 2), where Leopard-EM's projections are centred.
    """
    h, w = box_shape
    y = torch.arange(h, device=device, dtype=torch.float32)[:, None] - h // 2
    x = torch.arange(w, device=device, dtype=torch.float32)[None, :] - w // 2
    r = torch.sqrt(y**2 + x**2)
    taper = 0.5 * (1 + torch.cos(torch.pi * (r - inner) / (outer - inner)))
    return torch.where(r <= inner, 1.0, torch.where(r >= outer, 0.0, taper))


def _make_rfft_hermitian(spectrum: torch.Tensor, full_width: int) -> torch.Tensor:
    """Make the self-conjugate columns of a (non-shifted) RFFT Hermitian."""
    height = spectrum.shape[-2]
    mirror = (-torch.arange(height, device=spectrum.device)) % height

    def _sym(column: torch.Tensor) -> torch.Tensor:
        return 0.5 * (column + column[..., mirror].conj())

    dc = _sym(spectrum[..., :, 0]).unsqueeze(-1)
    if full_width % 2 == 0 and spectrum.shape[-1] > 1:
        nyquist = _sym(spectrum[..., :, -1]).unsqueeze(-1)
        return torch.cat([dc, spectrum[..., 1:-1], nyquist], dim=-1)
    return torch.cat([dc, spectrum[..., 1:]], dim=-1)


def _to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _to_device(v, device) for k, v in value.items()}
    return value


@torch.no_grad()
def render_particle_models(
    template_dft: torch.Tensor,
    euler_angles: torch.Tensor,
    defocus_u: torch.Tensor,
    defocus_v: torch.Tensor,
    astigmatism_angle: torch.Tensor,
    ctf_kwargs: dict[str, Any],
    batch_size: int = 32,
) -> torch.Tensor:
    """Render each particle's model in image units, centred in the template box.

    Parameters
    ----------
    template_dft : torch.Tensor
        Template from ``volume_to_rfft_fourier_slice``.
    euler_angles : torch.Tensor
        (N, 3) ZYZ Euler angles in degrees.
    defocus_u, defocus_v : torch.Tensor
        (N,) absolute defocus in Angstrom.
    astigmatism_angle : torch.Tensor
        (N,) astigmatism angle in degrees.
    ctf_kwargs : dict[str, Any]
        From :func:`ctf_kwargs_from_results`; its ``template_shape`` is the
        real-space box (height, width).
    batch_size : int
        Particles per chunk.

    Returns
    -------
    torch.Tensor
        (N, h, w) models on the template's device.
    """
    device = template_dft.device
    h, w = ctf_kwargs["template_shape"]
    ctf_kwargs = _to_device(dict(ctf_kwargs), device)
    mag_matrix = ctf_kwargs.get("mag_matrix")
    dc_mask = torch.ones(h, w // 2 + 1, device=device)
    dc_mask[0, 0] = 0.0
    zero = torch.zeros(1, device=device)
    rotations = roma.euler_to_rotmat(EULER_ANGLE_FMT, euler_angles, degrees=True).to(
        device=device, dtype=torch.float32
    )
    out = []
    for start in range(0, len(rotations), batch_size):
        stop = min(start + batch_size, len(rotations))
        count = stop - start
        ctf = calculate_ctf_filter_stack_full_args(
            defocus_u=defocus_u[start:stop].to(device),
            defocus_v=defocus_v[start:stop].to(device),
            astigmatism_angle=astigmatism_angle[start:stop].to(device),
            defocus_offsets=zero,
            pixel_size_offsets=zero,
            **ctf_kwargs,
        )[0]  # (count, h, w // 2 + 1)
        fourier_slice = extract_central_slices_rfft_3d(
            volume_rfft=template_dft, rotation_matrices=rotations[start:stop]
        )
        if mag_matrix is not None:
            fourier_slice = transform_slice_2d(
                projection_image_dfts=fourier_slice,
                rfft_shape=(h, w // 2 + 1),
                stack_shape=(count,),
                transform_matrix=mag_matrix,
            )
        fourier_slice = -torch.fft.ifftshift(fourier_slice, dim=(-2,)) * dc_mask
        spectrum = _make_rfft_hermitian(fourier_slice * ctf, w)
        projection = torch.fft.irfftn(spectrum, s=(h, w), dim=(-2, -1))
        out.append(torch.fft.ifftshift(projection, dim=(-2, -1)))
    return torch.cat(out) if out else torch.zeros(0, h, w, device=device)


def whitening_filter(
    preprocessing_filters: "PreprocessingFilters",
    image_rfft: torch.Tensor,
    output_shape: tuple[int, int],
) -> torch.Tensor:
    """Leopard-EM's combined (whitening x bandpass) filter, without dropout."""
    # A GPU rfftn can return its result in column order, which torch-fourier-filter
    # 0.6 cannot flatten.
    image_rfft = image_rfft.contiguous()
    try:
        filt: torch.Tensor = preprocessing_filters.get_combined_filter(
            ref_img_rfft=image_rfft,
            output_shape=output_shape,
            apply_random_dropout=False,
        )
    except TypeError:  # older Leopard-EM without the dropout switch
        filt = preprocessing_filters.get_combined_filter(
            ref_img_rfft=image_rfft, output_shape=output_shape
        )
    return filt


def pad_centred(images: torch.Tensor, factor: int = 2) -> torch.Tensor:
    """Zero-pad (..., h, w) images to (factor h, factor w), keeping the centre.

    The centre pixel (h // 2, w // 2) moves to (factor h // 2, factor w // 2), the
    convention of every box here, so placement code is unchanged. Whitening a
    footprint-masked model in a padded box keeps the whitening kernel's spread
    instead of wrapping it around the box.
    """
    h, w = images.shape[-2:]
    top, left = (factor * h) // 2 - h // 2, (factor * w) // 2 - w // 2
    bottom, right = factor * h - h - top, factor * w - w - left
    padded: torch.Tensor = torch.nn.functional.pad(images, (left, right, top, bottom))
    return padded


def apply_filter(images: torch.Tensor, rfft_filter: torch.Tensor) -> torch.Tensor:
    """Filter real images by an RFFT-shaped filter, DC set to zero."""
    h, w = images.shape[-2:]
    spectrum = torch.fft.rfftn(images, dim=(-2, -1)) * rfft_filter
    spectrum[..., 0, 0] = 0
    filtered: torch.Tensor = torch.fft.irfftn(spectrum, s=(h, w), dim=(-2, -1))
    return filtered


# ----------------------------------------------------------------------------
# Placement and fit
# ----------------------------------------------------------------------------


def _hw(tensor: torch.Tensor) -> tuple[int, int]:
    """The last two dimensions of a tensor as a (height, width) tuple."""
    return int(tensor.shape[-2]), int(tensor.shape[-1])


def _box_slices(
    centre: np.ndarray, box_shape: tuple[int, int], image_shape: tuple[int, int]
) -> tuple[slice, slice, slice, slice] | None:
    """Image and box slices for a box centred at ``centre``, clipped to the image."""
    h, w = box_shape
    top, left = int(centre[0]) - h // 2, int(centre[1]) - w // 2
    y0, x0 = max(top, 0), max(left, 0)
    y1, x1 = min(top + h, image_shape[0]), min(left + w, image_shape[1])
    if y1 <= y0 or x1 <= x0:
        return None
    return (
        slice(y0, y1),
        slice(x0, x1),
        slice(y0 - top, y1 - top),
        slice(x0 - left, x1 - left),
    )


def _add_models(
    image: torch.Tensor,
    models: torch.Tensor,
    centres: np.ndarray,
    amplitudes: np.ndarray,
) -> None:
    """Add ``amplitudes[j] * models[j]`` to ``image`` at ``centres[j]``, in place."""
    for j, centre in enumerate(centres):
        sl = _box_slices(centre, _hw(models), _hw(image))
        if sl is not None:
            image[sl[0], sl[1]] += float(amplitudes[j]) * models[j][sl[2], sl[3]]


def place_models(
    models: torch.Tensor,
    centres: np.ndarray,
    amplitudes: np.ndarray,
    image_shape: tuple[int, int],
) -> torch.Tensor:
    """Sum of ``amplitudes[j] * models[j]`` placed at ``centres[j]``."""
    image = torch.zeros(image_shape, device=models.device, dtype=models.dtype)
    _add_models(image, models, centres, amplitudes)
    return image


def blur_models(
    padded: torch.Tensor, defocus: np.ndarray, depth: "DepthSums", batch_size: int = 32
) -> torch.Tensor:
    """Models as the ordinary sum shows them, blurred by the motion at their depth.

    Parameters
    ----------
    padded : torch.Tensor
        (N, h, w) models from :func:`pad_centred`: a moved model must stay in its box.
    defocus : np.ndarray
        (N,) absolute defocus of each particle, Angstroms.
    depth : DepthSums
        The motion and the frames' shares of the sum.
    batch_size : int
        Particles per chunk.

    Returns
    -------
    torch.Tensor
        (N, h, w) blurred models.
    """
    label, depths = depth.bin_particles(defocus)
    out = torch.empty_like(padded)
    for b, z in enumerate(depths):
        factor = depth.sum_factors(np.array([z]), _hw(padded), padded.device)
        rows = np.nonzero(label == b)[0]
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            spectrum = torch.fft.rfftn(padded[chunk], dim=(-2, -1)) * factor
            out[chunk] = torch.fft.irfftn(spectrum, s=_hw(padded), dim=(-2, -1))
    return out


def place_in_depth_sums(
    models: torch.Tensor,
    centres: np.ndarray,
    amplitudes: np.ndarray,
    defocus: np.ndarray,
    depth: "DepthSums",
    image_shape: tuple[int, int],
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The scaled particles as each defocus plane's and frame group's sum shows them.

    Parameters
    ----------
    models : torch.Tensor
        (N, h, w) footprint-masked models, without motion.
    centres : np.ndarray
        (N, 2) integer centres in the ordinary sum.
    amplitudes : np.ndarray
        (N,) amplitudes, the same in every sum.
    defocus : np.ndarray
        (N,) absolute defocus of each particle, Angstroms.
    depth : DepthSums
        The motion, the frames' shares and the sums.
    image_shape : tuple[int, int]
        Shape of each sum.
    batch_size : int
        Particles per chunk.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        (P, H, W) planes and (G, H, W) groups, on the CPU.
    """
    n_planes = len(depth.plane_defocus)
    out = torch.zeros((n_planes + depth.n_groups, *image_shape), dtype=models.dtype)
    label, depths = depth.bin_particles(defocus)
    box: tuple[int, int] = _hw(pad_centred(models[:1]))
    for b, z in enumerate(depths):
        factors = torch.cat(
            [
                depth.plane_factors(float(z), box, models.device),
                depth.group_factors(float(z), box, models.device),
            ]
        )
        rows = np.nonzero(label == b)[0]
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            spectrum = torch.fft.rfftn(pad_centred(models[chunk]), dim=(-2, -1))
            for image, factor in zip(out, factors, strict=True):
                moved = torch.fft.irfftn(spectrum * factor, s=box, dim=(-2, -1))
                _add_models(image, moved.cpu(), centres[chunk], amplitudes[chunk])
    return out[:n_planes], out[n_planes:]


def _overlap_product(
    a: torch.Tensor,
    ca: np.ndarray,
    b: torch.Tensor,
    cb: np.ndarray,
    image_shape: tuple[int, int],
) -> float:
    """<a, b> over the image pixels covered by both boxes."""
    h, w = a.shape[-2:]
    ta = (int(ca[0]) - h // 2, int(ca[1]) - w // 2)
    tb = (int(cb[0]) - h // 2, int(cb[1]) - w // 2)
    y0, x0 = max(ta[0], tb[0], 0), max(ta[1], tb[1], 0)
    y1 = min(ta[0] + h, tb[0] + h, image_shape[0])
    x1 = min(ta[1] + w, tb[1] + w, image_shape[1])
    if y1 <= y0 or x1 <= x0:
        return 0.0
    pa = a[y0 - ta[0] : y1 - ta[0], x0 - ta[1] : x1 - ta[1]]
    pb = b[y0 - tb[0] : y1 - tb[0], x0 - tb[1] : x1 - tb[1]]
    return float((pa.double() * pb.double()).sum())


def fit_amplitudes(
    whitened_image: torch.Tensor,
    whitened_models: torch.Tensor,
    centres: np.ndarray,
    mode: str = "joint",
) -> AmplitudeFit:
    """Least-squares amplitudes of placed models in the whitened image.

    Parameters
    ----------
    whitened_image : torch.Tensor
        (H, W) whitened micrograph.
    whitened_models : torch.Tensor
        (N, h, w) whitened, footprint-masked models centred in their boxes.
    centres : np.ndarray
        (N, 2) integer centres in the micrograph.
    mode : str
        ``"joint"`` (one amplitude per model) or ``"global"`` (one for all).

    Returns
    -------
    AmplitudeFit
        Amplitudes, standard errors, projections, Gram matrix, residual sd.
    """
    image_shape = _hw(whitened_image)
    box_shape = _hw(whitened_models)
    n = len(centres)
    b = np.zeros(n)
    for j, centre in enumerate(centres):
        sl = _box_slices(centre, box_shape, image_shape)
        if sl is not None:
            b[j] = float(
                (
                    whitened_image[sl[0], sl[1]].double()
                    * whitened_models[j][sl[2], sl[3]].double()
                ).sum()
            )
    gram = np.zeros((n, n))
    c = np.asarray(centres, dtype=np.int64)
    near = (np.abs(c[:, None, 0] - c[None, :, 0]) < box_shape[0]) & (
        np.abs(c[:, None, 1] - c[None, :, 1]) < box_shape[1]
    )
    for i, j in zip(*np.nonzero(np.triu(near)), strict=True):
        gram[i, j] = gram[j, i] = _overlap_product(
            whitened_models[i], c[i], whitened_models[j], c[j], image_shape
        )
    if n == 0:
        amplitudes, inverse_diag = np.zeros(0), np.zeros(0)
    elif mode == "global":
        total = gram.sum()
        amplitudes = np.full(n, b.sum() / total if total > 0 else 0.0)
        inverse_diag = np.full(n, 1.0 / total if total > 0 else np.nan)
    elif mode == "joint":
        try:
            inverse = np.linalg.inv(gram)
        except np.linalg.LinAlgError:
            warnings.warn(
                "Singular Gram matrix (duplicate particles?); "
                "using the pseudo-inverse.",
                stacklevel=2,
            )
            inverse = np.linalg.pinv(gram)
        amplitudes = inverse @ b
        inverse_diag = np.diag(inverse).copy()
    else:
        raise ValueError(f"Unknown amplitude mode '{mode}'")
    residual = whitened_image - place_models(
        whitened_models, c, amplitudes, image_shape
    )
    residual_sd = float(residual.double().std())
    return AmplitudeFit(
        amplitudes=amplitudes,
        standard_errors=residual_sd * np.sqrt(np.clip(inverse_diag, 0, None)),
        projections=b,
        gram=gram,
        residual_sd=residual_sd,
    )


def matched_signal(
    whitened_image: torch.Tensor, whitened_models: torch.Tensor, centres: np.ndarray
) -> np.ndarray:
    """Each model's matched-filter signal at its own centre.

    ``<W I, W M_j> / (||W M_j|| sd(W I))``: the fixed-pose correlation in units
    of the whitened image's standard deviation.
    """
    image_shape = _hw(whitened_image)
    box_shape = _hw(whitened_models)
    sd = float(whitened_image.double().std())
    out = np.full(len(centres), np.nan)
    for j, centre in enumerate(centres):
        sl = _box_slices(centre, box_shape, image_shape)
        if sl is None:
            continue
        m = whitened_models[j][sl[2], sl[3]].double()
        norm = float(torch.sqrt((m * m).sum()))
        if norm > 0:
            out[j] = float((whitened_image[sl[0], sl[1]].double() * m).sum()) / (
                norm * sd
            )
    return out


# ----------------------------------------------------------------------------
# One micrograph
# ----------------------------------------------------------------------------


@torch.no_grad()
def core_subtract_particles(
    image: torch.Tensor,
    template: torch.Tensor,
    particles: pd.DataFrame,
    preprocessing_filters: "PreprocessingFilters",
    amplitude_mode: str = "joint",
    deduplicate_radius: float | None = 10.0,
    score_column: str = "refined_scaled_mip",
    footprint_radii: tuple[float, float] | None = None,
    ctf_b_factor: float | None = None,
    batch_size: int = 32,
    depth: "DepthSums | None" = None,
) -> SubtractionResult:
    """Fit and subtract the particles of one micrograph.

    Parameters
    ----------
    image : torch.Tensor
        (H, W) micrograph, on the device to compute on.
    template : torch.Tensor
        (d, h, w) template volume (same pixel size as the micrograph).
    particles : pd.DataFrame
        Results table of this micrograph (Leopard-EM / PICASSO columns).
    preprocessing_filters : PreprocessingFilters
        Whitening and bandpass filters (as for CTF refinement).
    amplitude_mode : str
        ``"joint"`` or ``"global"``.
    deduplicate_radius : float | None
        Non-maximum suppression radius in pixels, or None.
    score_column : str
        Column ranking particles for deduplication.
    footprint_radii : tuple[float, float] | None
        Inner and outer radius of the soft footprint in pixels. Defaults to
        0.375 and 0.46 of the smaller box dimension.
    ctf_b_factor : float | None
        CTF B-factor override; None uses the table's ``ctf_B_factor``.
    batch_size : int
        Particles rendered per chunk.
    depth : DepthSums | None
        Depth-dependent motion of the micrograph's frames. The models then carry the
        blur it causes in the micrograph, and the result holds the particles' models
        for each plane and group sum. None (default) leaves the models as they are.

    Returns
    -------
    SubtractionResult
        Subtracted image, model image and per-particle fit results.
    """
    device = image.device
    image = image.to(torch.float32)
    image_shape = (int(image.shape[-2]), int(image.shape[-1]))
    box_shape = (int(template.shape[-2]), int(template.shape[-1]))
    n = len(particles)

    centres_all = particle_centres(particles)
    keep = deduplicate_particles(
        centres_all, particle_scores(particles, score_column), deduplicate_radius
    )
    kept = particles[keep]
    centres = centres_all[keep]

    inner, outer = footprint_radii or (0.375 * min(box_shape), 0.46 * min(box_shape))
    disc = soft_disc(box_shape, inner, outer, device)
    template_dft = volume_to_rfft_fourier_slice(template.to(device, torch.float32))
    defocus_u, defocus_v = particle_absolute_defocus(kept)
    angle = torch.tensor(
        kept["astigmatism_angle"].to_numpy(dtype=float), dtype=torch.float32
    )
    models = (
        render_particle_models(
            template_dft,
            particle_euler_angles(kept),
            defocus_u,
            defocus_v,
            angle,
            ctf_kwargs_from_results(kept, box_shape, ctf_b_factor),
            batch_size=batch_size,
        )
        * disc
    )

    padded = pad_centred(models)
    defocus = ((defocus_u + defocus_v) / 2).double().numpy()
    if depth is not None:
        padded = blur_models(padded, defocus, depth, batch_size)
    pad_rfft_shape = (padded.shape[-2], padded.shape[-1] // 2 + 1)
    image_rfft = torch.fft.rfftn(image - image.mean(), dim=(-2, -1))
    image_rfft[0, 0] = 0
    full_filter = whitening_filter(
        preprocessing_filters, image_rfft, image_rfft.shape[-2:]
    )
    box_filter = whitening_filter(preprocessing_filters, image_rfft, pad_rfft_shape)
    whitened_image = torch.fft.irfftn(
        image_rfft * full_filter, s=image_shape, dim=(-2, -1)
    )
    whitened_models = apply_filter(padded, box_filter)

    fit = fit_amplitudes(whitened_image, whitened_models, centres, amplitude_mode)
    model_image = place_models(
        models if depth is None else padded, centres, fit.amplitudes, image_shape
    )
    subtracted = image - model_image

    signal_before = matched_signal(whitened_image, whitened_models, centres)
    del whitened_models, whitened_image  # the re-whitened set below replaces them
    sub_rfft = torch.fft.rfftn(subtracted - subtracted.mean(), dim=(-2, -1))
    sub_rfft[0, 0] = 0
    sub_full = whitening_filter(preprocessing_filters, sub_rfft, sub_rfft.shape[-2:])
    sub_box = whitening_filter(preprocessing_filters, sub_rfft, pad_rfft_shape)
    signal_after = matched_signal(
        torch.fft.irfftn(sub_rfft * sub_full, s=image_shape, dim=(-2, -1)),
        apply_filter(padded, sub_box),
        centres,
    )

    plane_models = group_models = None
    if depth is not None:
        plane_models, group_models = place_in_depth_sums(
            models, centres, fit.amplitudes, defocus, depth, image_shape, batch_size
        )

    def scatter(values: np.ndarray) -> np.ndarray:
        out = np.full(n, np.nan)
        out[keep] = values
        return out

    amps = fit.amplitudes
    median = float(np.median(amps)) if len(amps) else float("nan")
    summary = {
        "n_particles": n,
        "n_fitted": int(keep.sum()),
        "n_duplicates_dropped": int(n - keep.sum()),
        "amplitude_mode": amplitude_mode,
        "amplitude_median": median,
        "amplitude_sd_over_median": float(np.std(amps) / median)
        if median
        else float("nan"),
        "amplitude_se_over_median": float(np.median(fit.standard_errors) / median)
        if median
        else float("nan"),
        "n_negative_amplitudes": int((amps < 0).sum()),
        "signal_before_median": float(np.nanmedian(signal_before))
        if len(amps)
        else float("nan"),
        "signal_after_median": float(np.nanmedian(signal_after))
        if len(amps)
        else float("nan"),
        "footprint_radii_px": [float(inner), float(outer)],
    }
    return SubtractionResult(
        subtracted=subtracted,
        model=model_image,
        keep=keep,
        amplitudes=scatter(amps),
        standard_errors=scatter(fit.standard_errors),
        signal_before=scatter(signal_before),
        signal_after=scatter(signal_after),
        summary=summary,
        plane_models=plane_models,
        group_models=group_models,
    )

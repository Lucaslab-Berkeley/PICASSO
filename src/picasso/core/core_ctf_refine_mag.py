"""Magnification matrix as isotropic scale, rotation and anisotropy.

PICASSO refines the magnification matrix ``A`` applied to the template projections
as

    A = s · R(φ) · U(a, b),    U = (I + [[a, b], [b, -a]]) / sqrt(1 - a² - b²),

with the scale stored as ``log(s)``. The three parts have different sources:

- ``s``, the isotropic scale, is the template's size relative to the micrographs'
  pixel size. Matching projections cannot tell a template built at the wrong size
  from a wrong pixel size, so ``s`` is not a property of the micrographs alone. The
  projection is rendered at the pixel size times ``A``, so ``s > 1`` shrinks the
  template: it matches best rendered at ``s`` times its pixel size.
- ``U``, symmetric with determinant 1, is the anisotropic magnification of the
  microscope. A template's size error is the same in every direction, so it does
  not enter ``U``.
- ``R``, a rotation by ``φ`` from the y (row) axis toward x, is degenerate with the
  in-plane angles of the fixed particle poses, so it is not refined by default.

``U``'s eigenvalues are ``sqrt((1 ± r) / (1 ∓ r))`` with ``r = sqrt(a² + b²)``, so
the anisotropy (difference of the eigenvalues over their mean) is ``2 r``, and the
larger eigenvalue's axis is at ``atan2(b, a) / 2`` from the y axis toward x.
"""

import math
from collections.abc import Mapping

import torch

MAG_PARAM_NAMES = ("mag_log_scale", "mag_anisotropy", "mag_rotation")


def compose_mag_matrix(mag_params: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """The ``(2, 2)`` matrix ``s · R(φ) · U(a, b)``; differentiable in the parameters.

    Parameters
    ----------
    mag_params : Mapping[str, torch.Tensor]
        ``"mag_log_scale"`` (scalar ``log s``), ``"mag_anisotropy"`` (``(2,)``,
        ``(a, b)``) and ``"mag_rotation"`` (scalar ``φ``, radians).

    Returns
    -------
    torch.Tensor
        The magnification matrix (yx).
    """
    a, b = mag_params["mag_anisotropy"].unbind()
    norm = torch.sqrt(1.0 - a * a - b * b)
    anisotropy = torch.stack([torch.stack([1.0 + a, b]), torch.stack([b, 1.0 - a])])
    phi = mag_params["mag_rotation"]
    cos, sin = torch.cos(phi), torch.sin(phi)
    rotation = torch.stack([torch.stack([cos, -sin]), torch.stack([sin, cos])])
    scale = torch.exp(mag_params["mag_log_scale"])
    return scale * (rotation @ anisotropy) / norm


def decompose_mag_matrix(matrix: torch.Tensor) -> dict[str, torch.Tensor]:
    """Parameters ``(log s, (a, b), φ)`` of a matrix, so that composing gives it back.

    Uses the polar decomposition ``A = R P`` with ``P = sqrt(Aᵀ A) = s U``.

    Parameters
    ----------
    matrix : torch.Tensor
        A ``(2, 2)`` magnification matrix with positive determinant.

    Returns
    -------
    dict[str, torch.Tensor]
        float32 CPU tensors keyed as ``compose_mag_matrix`` expects.

    Raises
    ------
    ValueError
        If the matrix is not 2 x 2 or its determinant is not positive.
    """
    m = torch.as_tensor(matrix).detach().to("cpu", torch.float64)
    if m.shape != (2, 2):
        raise ValueError(f"magnification matrix must be 2 x 2, got {tuple(m.shape)}")
    det = float(torch.linalg.det(m))
    if not det > 0.0:
        raise ValueError(
            "magnification matrix must have a positive determinant, got "
            f"{m.numpy().round(6).tolist()}"
        )
    gram = m.T @ m
    # Square root of a 2 x 2 symmetric positive definite matrix, with
    # sqrt(det(Aᵀ A)) = det(A).
    p = (gram + det * torch.eye(2, dtype=torch.float64)) / math.sqrt(
        float(torch.trace(gram)) + 2.0 * det
    )
    rotation = m @ torch.linalg.inv(p)
    trace = float(p[0, 0] + p[1, 1])
    a = float(p[0, 0] - p[1, 1]) / trace
    b = 2.0 * float(p[0, 1]) / trace
    return {
        "mag_log_scale": torch.tensor(0.5 * math.log(det)),
        "mag_anisotropy": torch.tensor([a, b]),
        "mag_rotation": torch.tensor(
            math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
        ),
    }


def micrograph_mag_matrix(
    mag_params: Mapping[str, torch.Tensor], log_scale: torch.Tensor | float
) -> torch.Tensor:
    """The matrix with its isotropic scale replaced by ``exp(log_scale)``.

    Used for the results CSVs: they keep the scale they started with, since a
    refined scale also absorbs the template's size error.
    """
    params = dict(mag_params)
    params["mag_log_scale"] = torch.as_tensor(
        log_scale, dtype=mag_params["mag_log_scale"].dtype
    ).to(mag_params["mag_log_scale"].device)
    return compose_mag_matrix(params)


def describe_mag_matrix(matrix: torch.Tensor) -> dict[str, float]:
    """Scale, anisotropy (percent and axis) and rotation of a matrix.

    Returns
    -------
    dict[str, float]
        ``"scale"`` (``s``), ``"anisotropy_percent"`` (``200 r``),
        ``"anisotropy_axis_deg"`` (larger eigenvalue's axis, from y toward x, in
        [-90, 90)) and ``"rotation_deg"`` (``φ``).
    """
    params = decompose_mag_matrix(matrix)
    a, b = (float(v) for v in params["mag_anisotropy"])
    return {
        "scale": math.exp(float(params["mag_log_scale"])),
        "anisotropy_percent": 200.0 * math.hypot(a, b),
        "anisotropy_axis_deg": math.degrees(0.5 * math.atan2(b, a)),
        "rotation_deg": math.degrees(float(params["mag_rotation"])),
    }


def format_mag_matrix(matrix: torch.Tensor) -> str:
    """One-line description of a matrix: its entries, scale, anisotropy, rotation."""
    parts = describe_mag_matrix(matrix)
    entries = torch.as_tensor(matrix).detach().cpu().double().numpy().round(6).tolist()
    return (
        f"{entries}: scale {parts['scale']:.6f}, anisotropy "
        f"{parts['anisotropy_percent']:.4f} % along "
        f"{parts['anisotropy_axis_deg']:.2f} deg (from y toward x), rotation "
        f"{parts['rotation_deg']:.4f} deg"
    )

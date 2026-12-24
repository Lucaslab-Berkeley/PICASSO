r"""What a particle looks like in sums of frames that moved with its depth.

A specimen that tilts under the beam moves its particles by an amount that depends on
their depth. RIPPLE fits that motion (``<movie>_depth_motion.json``) and writes sums a
search can use it with: one sum per defocus plane, each with the frames moved back for
that depth, and the ordinary dose-weighted sum split into groups of frames.

A particle at defocus ``z`` that sits at ``p`` in the ordinary sum is at
``p + u_f(z)`` in frame ``f``. With ``M(k)`` the transform of the particle's model,
``a_f(k)`` the frame's share of the sum (they add up to 1) and ``u_f`` centred under
those shares, it appears as::

    ordinary sum         M(k) sum_f        a_f(k) exp(-2 pi i k.u_f(z))
    group g of frames    M(k) sum_{f in g} a_f(k) exp(-2 pi i k.u_f(z))
    plane at defocus d   M(k) sum_f        a_f(k) exp(+2 pi i k.(u_f(d) - u_f(z)))

The groups add up to the ordinary sum, and in the plane at its own depth the particle is
``M`` itself. Displacements are in ``(y, x)`` order and Angstroms; defocus is absolute,
in Angstroms, underfocus positive.

This module reads RIPPLE's files and evaluates the factors that multiply ``M``. The
displacements are RIPPLE's: its splines at each summed frame's mid exposure, centred
again under the frames' shares of the 10-3.5 A band.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import CubicSpline

DEPTH_MOTION_FORMAT = "ripple_depth_motion"
DEPTH_MOTION_VERSION = 1
# resolutions (A) of the band whose shares centre the displacements, as in RIPPLE
CENTRING_BAND = (10.0, 3.5)
# largest accepted difference (A) from a plane table's largest_displacement
DISPLACEMENT_TOLERANCE = 0.1


def natural_spline(
    knots: np.ndarray, values: np.ndarray, exposure: np.ndarray
) -> np.ndarray:
    """Natural cubic spline through ``values``, a straight line outside the knots.

    Parameters
    ----------
    knots : np.ndarray
        (k,) increasing knots.
    values : np.ndarray
        (k, c) values at the knots.
    exposure : np.ndarray
        (f,) where to evaluate.

    Returns
    -------
    np.ndarray
        (f, c) values.
    """
    spline = CubicSpline(knots, values, bc_type="natural")
    inside = np.clip(exposure, knots[0], knots[-1])
    return np.asarray(spline(inside) + (exposure - inside)[:, None] * spline(inside, 1))


@dataclass
class DepthMotion:
    """Depth-dependent motion of one movie, from RIPPLE's ``_depth_motion.json``.

    Attributes
    ----------
    knots : np.ndarray
        (k,) exposure of the splines' knots, e-/A^2.
    shift : np.ndarray
        (k, 2) displacement (y, x) at ``reference_defocus`` at the knots, Angstroms.
    gradient : np.ndarray
        (k, 2) displacement (y, x) per Angstrom of defocus at the knots.
    reference_defocus : float
        Absolute defocus, Angstroms.
    exposure_range : tuple[float, float]
        Exposure the motion was fitted on, e-/A^2.
    """

    knots: np.ndarray
    shift: np.ndarray
    gradient: np.ndarray
    reference_defocus: float
    exposure_range: tuple[float, float]

    @classmethod
    def from_json(cls, path: str | Path) -> "DepthMotion":
        """Read RIPPLE's depth motion file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != DEPTH_MOTION_FORMAT:
            raise ValueError(f"{path} is not a RIPPLE depth motion file")
        if data["version"] > DEPTH_MOTION_VERSION:
            raise ValueError(
                f"{path} has version {data['version']}; "
                f"only version {DEPTH_MOTION_VERSION} is known"
            )
        spline = data["spline"]

        def pair(name: str) -> np.ndarray:
            return np.stack(
                [np.asarray(spline[f"{name}_{axis}"], float) for axis in "yx"], 1
            )

        return cls(
            knots=np.asarray(spline["exposure"], float),
            shift=pair("shift"),
            gradient=pair("gradient"),
            reference_defocus=float(data["reference_defocus"]),
            exposure_range=(
                float(data["exposure_start"][0]),
                float(data["exposure_end"][-1]),
            ),
        )

    def displacement(
        self, defocus: np.ndarray, exposure: np.ndarray, weight: np.ndarray
    ) -> np.ndarray:
        """Where particles at ``defocus`` are in each frame, relative to the sum.

        Parameters
        ----------
        defocus : np.ndarray
            (m,) absolute defocus, Angstroms.
        exposure : np.ndarray
            (f,) mid exposure of each frame, e-/A^2.
        weight : np.ndarray
            (f,) the frames' shares of the sum; the mean displacement under them is
            zero at every defocus.

        Returns
        -------
        np.ndarray
            (m, f, 2) displacement (y, x) in Angstroms.
        """
        shift = natural_spline(self.knots, self.shift, exposure)
        gradient = natural_spline(self.knots, self.gradient, exposure)
        depth = np.atleast_1d(np.asarray(defocus, float)) - self.reference_defocus
        out = shift[None] + depth[:, None, None] * gradient[None]
        mean = np.einsum("f,mfc->mc", weight / weight.sum(), out)
        return np.asarray(out - mean[:, None])


@dataclass
class FrameShares:
    """Each frame's share of a dose-weighted sum, from RIPPLE's ``_shares.csv``.

    Attributes
    ----------
    exposure_start, exposure_end : np.ndarray
        (f,) exposure before and after each summed frame, e-/A^2.
    frequency : np.ndarray
        (n,) increasing spatial frequencies, 1/A.
    shares : np.ndarray
        (f, n) share of each frame at each frequency; the columns add up to 1.
    """

    exposure_start: np.ndarray
    exposure_end: np.ndarray
    frequency: np.ndarray
    shares: np.ndarray

    @classmethod
    def from_csv(cls, path: str | Path) -> "FrameShares":
        """Read a table of frame shares."""
        table = pd.read_csv(path)
        if list(table.columns[:2]) != ["exposure_start", "exposure_end"]:
            raise ValueError(
                f"{path} must start with the columns exposure_start and exposure_end"
            )
        try:
            frequency = table.columns[2:].to_numpy(dtype=float)
        except ValueError as error:
            raise ValueError(
                f"{path}: the columns after exposure_end must be named by their "
                "spatial frequency (1/A)"
            ) from error
        shares = table.iloc[:, 2:].to_numpy(dtype=float)
        if len(frequency) < 2 or np.any(np.diff(frequency) <= 0):
            raise ValueError(f"{path} needs at least two increasing frequencies")
        if not np.allclose(shares.sum(0), 1.0, atol=1e-3):
            raise ValueError(f"{path}: the shares must add up to 1 at every frequency")
        return cls(
            exposure_start=table["exposure_start"].to_numpy(dtype=float),
            exposure_end=table["exposure_end"].to_numpy(dtype=float),
            frequency=frequency,
            shares=shares,
        )

    @property
    def exposure(self) -> np.ndarray:
        """(f,) mid exposure of each frame."""
        return np.asarray((self.exposure_start + self.exposure_end) / 2)

    def matches(self, other: "FrameShares") -> bool:
        """Whether two tables describe the same frames with the same weights."""
        return self.shares.shape == other.shares.shape and all(
            np.allclose(getattr(self, name), getattr(other, name), atol=1e-4)
            for name in ("exposure_start", "exposure_end", "frequency", "shares")
        )

    def band_weight(self, pixel_size: float) -> np.ndarray:
        """(f,) share of each frame over 10-3.5 A, evenly over the band's area.

        The band ends at the Nyquist frequency if that comes first. RIPPLE centres
        the displacements of its plane sums under these weights.
        """
        low, high = 1 / max(CENTRING_BAND), 1 / min(CENTRING_BAND)
        high = min(high, 0.5 / pixel_size)
        low = min(low, high / 2)
        k = np.linspace(low, high, 200)
        weight = np.array(
            [np.interp(k, self.frequency, row) @ k for row in self.shares]
        )
        return np.asarray(weight / weight.sum())


def assign_frames(
    shares: FrameShares, group_start: np.ndarray, group_end: np.ndarray
) -> np.ndarray:
    """(f,) index of the group each frame is in.

    Parameters
    ----------
    shares : FrameShares
        The frames.
    group_start, group_end : np.ndarray
        (g,) exposure of each group, from ``_groups.csv``.

    Returns
    -------
    np.ndarray
        Group index of each frame.
    """
    middle = shares.exposure
    inside = (middle[:, None] > group_start) & (middle[:, None] < group_end)
    group = inside.argmax(1)
    slack = 0.01 * float(np.min(shares.exposure_end - shares.exposure_start))
    whole = np.all(inside.sum(1) == 1) and np.all(inside.any(0))
    if whole:
        first = inside.argmax(0)
        last = len(middle) - 1 - inside[::-1].argmax(0)
        whole = np.allclose(
            shares.exposure_start[first], group_start, rtol=0, atol=slack
        ) and np.allclose(shares.exposure_end[last], group_end, rtol=0, atol=slack)
    if not whole:
        raise ValueError(
            "the groups' exposures are not whole numbers of the frames in the table "
            "of shares: the two files are not from the same sum"
        )
    return np.asarray(group)


@dataclass
class DepthSums:
    """The sums made of one micrograph's frames, and how the frames moved.

    Attributes
    ----------
    motion : DepthMotion
        The depth-dependent motion.
    shares : FrameShares
        The frames' shares of the ordinary sum.
    pixel_size : float
        Pixel size of the sums, Angstroms.
    plane_defocus : np.ndarray
        (p,) absolute defocus of each plane sum, Angstroms; may be empty.
    frame_group : np.ndarray | None
        (f,) group of each frame, or None without group sums.
    depth_bin : float
        Particles are put in bins of absolute defocus this wide (Angstroms), and each
        bin moves with the mean defocus of its particles.
    """

    motion: DepthMotion
    shares: FrameShares
    pixel_size: float
    plane_defocus: np.ndarray = field(default_factory=lambda: np.zeros(0))
    frame_group: np.ndarray | None = None
    depth_bin: float = 100.0

    def __post_init__(self) -> None:
        """Refuse frames exposed outside the range the motion was fitted on."""
        self.plane_defocus = np.asarray(self.plane_defocus, float).reshape(-1)
        self._weight = self.shares.band_weight(self.pixel_size)
        first, last = self.motion.exposure_range
        start, end = self.shares.exposure_start[0], self.shares.exposure_end[-1]
        slack = 0.01 * (last - first)
        if start < first - slack or end > last + slack:
            raise ValueError(
                f"the frames' exposure, {start:g} to {end:g} e-/A^2, is outside the "
                f"depth motion's, {first:g} to {last:g}"
            )

    @property
    def n_groups(self) -> int:
        """Number of group sums."""
        return 0 if self.frame_group is None else int(self.frame_group.max()) + 1

    def displacement(self, defocus: np.ndarray) -> np.ndarray:
        """(m, f, 2) displacement (y, x) in Angstroms, as RIPPLE makes the planes."""
        return self.motion.displacement(defocus, self.shares.exposure, self._weight)

    def check_planes(self, largest_displacement: np.ndarray) -> None:
        """Compare the planes' displacements with the ones RIPPLE recorded.

        Parameters
        ----------
        largest_displacement : np.ndarray
            (p,) that column of ``_planes.csv``, Angstroms.
        """
        mine = np.linalg.norm(self.displacement(self.plane_defocus), axis=2).max(1)
        worst = float(np.abs(mine - largest_displacement).max())
        if worst > DISPLACEMENT_TOLERANCE:
            raise ValueError(
                "the depth motion and frame shares do not reproduce the planes' "
                f"largest_displacement (off by {worst:.2f} A): the files are not from "
                "the same run"
            )

    def bin_particles(self, defocus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bin particles by depth.

        Parameters
        ----------
        defocus : np.ndarray
            (n,) absolute defocus of each particle, Angstroms.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            (n,) bin of each particle, and (b,) mean defocus of each bin.
        """
        cell = np.floor(np.asarray(defocus, float) / self.depth_bin).astype(int)
        _, label = np.unique(cell, return_inverse=True)
        label = label.reshape(-1)
        count = np.bincount(label)
        return label, np.bincount(label, weights=defocus) / count

    def _factors(
        self,
        displacement: np.ndarray,
        member: np.ndarray,
        box_shape: tuple[int, int],
        device: torch.device,
    ) -> torch.Tensor:
        """``sum_{f in member} a_f(k) exp(-2 pi i k.displacement_f)``, one per row.

        Parameters
        ----------
        displacement : np.ndarray
            (m, f, 2) displacement (y, x) of the content in each frame, Angstroms.
        member : np.ndarray
            (m, f) bool, the frames added up.
        box_shape : tuple[int, int]
            Real-space box (height, width).
        device : torch.device
            Compute device.

        Returns
        -------
        torch.Tensor
            (m, height, width // 2 + 1) complex factors.
        """
        h, w = box_shape
        ky = torch.fft.fftfreq(h, device=device)
        kx = torch.fft.rfftfreq(w, device=device)
        k = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2) / self.pixel_size
        frequency = torch.as_tensor(
            self.shares.frequency, dtype=torch.float32, device=device
        )
        shares = torch.as_tensor(self.shares.shares, dtype=torch.float32, device=device)
        # linear interpolation; beyond the table (the corners) its last column
        k = k.clamp(frequency[0], frequency[-1])
        low = (torch.searchsorted(frequency, k, right=True) - 1).clamp(
            0, len(frequency) - 2
        )
        t = (k - frequency[low]) / (frequency[low + 1] - frequency[low])
        pixels = torch.as_tensor(
            displacement / self.pixel_size, dtype=torch.float32, device=device
        )
        out = torch.zeros(
            (len(displacement), h, w // 2 + 1), dtype=torch.complex64, device=device
        )
        for f in range(member.shape[1]):
            rows = np.nonzero(member[:, f])[0]
            if not len(rows):
                continue
            share = torch.lerp(shares[f][low], shares[f][low + 1], t)
            for m in rows:
                dy, dx = pixels[m, f]
                phase_y = torch.exp(-2j * torch.pi * ky * dy)
                phase_x = torch.exp(-2j * torch.pi * kx * dx)
                out[m] += (share * phase_y[:, None]) * phase_x
        return out

    def sum_factors(
        self, defocus: np.ndarray, box_shape: tuple[int, int], device: torch.device
    ) -> torch.Tensor:
        """(m, h, w // 2 + 1) factor of particles at ``defocus`` in the ordinary sum."""
        moved = self.displacement(defocus)
        everything = np.ones(moved.shape[:2], bool)
        return self._factors(moved, everything, box_shape, device)

    def plane_factors(
        self, defocus: float, box_shape: tuple[int, int], device: torch.device
    ) -> torch.Tensor:
        """(p, h, w // 2 + 1) factor of a particle at ``defocus`` in every plane."""
        moved = self.displacement(np.array([defocus]))
        left = moved - self.displacement(self.plane_defocus)
        return self._factors(left, np.ones(left.shape[:2], bool), box_shape, device)

    def group_factors(
        self, defocus: float, box_shape: tuple[int, int], device: torch.device
    ) -> torch.Tensor:
        """(g, h, w // 2 + 1) factor of a particle at ``defocus`` in every group."""
        moved = self.displacement(np.array([defocus]))
        member = np.arange(self.n_groups)[:, None] == self.frame_group
        moved = np.broadcast_to(moved, (self.n_groups, *moved.shape[1:]))
        return self._factors(moved, member, box_shape, device)


def read_table(path: str | Path, columns: tuple[str, ...]) -> pd.DataFrame:
    """Read a ``_planes.csv`` or ``_groups.csv`` and check its columns."""
    table = pd.read_csv(path)
    missing = [c for c in columns if c not in table]
    if missing:
        raise ValueError(f"{path} has no column {', '.join(missing)}")
    return table

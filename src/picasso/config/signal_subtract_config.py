"""Configuration for subtracting fitted particles from micrographs."""

from pydantic import Field, model_validator
from typing_extensions import Self

from picasso.utils.custom_types import BaseModelPICASSO


class SignalSubtractConfig(BaseModelPICASSO):
    """Options for subtracting fitted particles from their micrographs.

    Each particle in a results CSV is rendered at its refined pose with the
    micrograph's optics (defocus, astigmatism, magnification matrix, Zernike
    aberrations and B-factor from the CSV, as CTF refinement writes them). The
    particles of a micrograph get amplitudes from one joint least-squares fit in
    the whitened image, so overlapping particles share the density they overlap
    on, and the scaled models are subtracted inside a soft circular footprint.

    Attributes
    ----------
    amplitude_mode : str
        ``"joint"`` fits one amplitude per particle, jointly over all particles
        of the micrograph (default). ``"global"`` fits a single amplitude per
        micrograph.
    deduplicate_radius : float | None
        Particles whose centres lie within this distance (pixels) of a
        higher-scoring particle are dropped before fitting. Duplicate picks make
        the joint fit ill-conditioned (their amplitudes split arbitrarily, e.g.
        -2.8 and +4.1). ``None`` keeps every particle.
    score_column : str
        Column used to rank particles when deduplicating. Falls back to
        ``scaled_mip`` and then ``mip`` if absent.
    footprint_inner_radius : float | None
        Radius (pixels) inside which the model is subtracted in full. Defaults to
        0.375 of the smaller template box dimension.
    footprint_outer_radius : float | None
        Radius (pixels) at which the cosine taper reaches zero. Defaults to 0.46
        of the smaller template box dimension.
    ctf_b_factor : float | None
        B-factor (A^2) of the CTF envelope applied to the models. ``None`` uses
        the CSV's ``ctf_B_factor`` (the value CTF refinement fitted with).
    write_model : bool
        Also write the subtracted model image.
    depth_bin : float
        With ``depth_sums``: particles are binned by absolute defocus this finely
        (Angstroms), and each bin moves with its particles' mean defocus.
    """

    amplitude_mode: str = "joint"
    deduplicate_radius: float | None = Field(default=10.0, ge=0.0)
    score_column: str = "refined_scaled_mip"
    footprint_inner_radius: float | None = Field(default=None, gt=0.0)
    footprint_outer_radius: float | None = Field(default=None, gt=0.0)
    ctf_b_factor: float | None = None
    write_model: bool = True
    depth_bin: float = Field(default=100.0, gt=0.0)

    @model_validator(mode="after")
    def validate_options(self) -> Self:
        """Validate the amplitude mode and the footprint radii.

        Returns
        -------
        Self
            The validated instance.

        Raises
        ------
        ValueError
            If amplitude_mode is unknown or the outer radius is not larger than
            the inner radius.
        """
        if self.amplitude_mode not in ("joint", "global"):
            raise ValueError(
                "amplitude_mode must be 'joint' or 'global', "
                f"got '{self.amplitude_mode}'"
            )
        inner, outer = self.footprint_inner_radius, self.footprint_outer_radius
        if inner is not None and outer is not None and outer <= inner:
            raise ValueError(
                "footprint_outer_radius must be larger than footprint_inner_radius, "
                f"got {outer} <= {inner}"
            )
        return self

    def footprint_radii(self, box_shape: tuple[int, int]) -> tuple[float, float]:
        """Inner and outer footprint radii (pixels) for a template box.

        Parameters
        ----------
        box_shape : tuple[int, int]
            Template box (height, width) in pixels.

        Returns
        -------
        tuple[float, float]
            Inner and outer radius.
        """
        size = min(box_shape)
        inner = (
            self.footprint_inner_radius
            if self.footprint_inner_radius is not None
            else 0.375 * size
        )
        outer = (
            self.footprint_outer_radius
            if self.footprint_outer_radius is not None
            else max(0.46 * size, inner + 1.0)
        )
        if outer <= inner:
            raise ValueError(
                f"footprint outer radius {outer} must exceed inner radius {inner}"
            )
        return float(inner), float(outer)

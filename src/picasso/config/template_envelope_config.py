"""Configuration of the template envelope fit."""

from typing import Literal

from pydantic import Field, model_validator
from typing_extensions import Self

from picasso.utils.custom_types import BaseModelPICASSO


class TemplateEnvelopeConfig(BaseModelPICASSO):
    """Settings of the smooth radial correction to the template.

    Attributes
    ----------
    n_knots : int
        Knots of the correction, uniform in sqrt(|k|). The first is held at 0 (an
        overall factor does not change z).
    resolution_range : tuple[float, float]
        Resolutions (A) of the first and last knot; the correction is flat outside.
    monotone : bool
        Damping only: knot values non-increasing with resolution.
    n_bins : int
        Radial bins, uniform in sqrt(|k|) out to the spectrum's corner.
    angle_step, angle_points : float, int
        Orientation neighbourhood scored around each particle: ``angle_points`` per
        rotation axis, ``angle_step`` degrees apart (about the search's step).
    defocus_step, defocus_points : float, int
        Defocus neighbourhood (A, points).
    shift_step, shift_points : float, int
        Position neighbourhood (pixels, points per axis).
    random_offset : bool
        Shift each particle's neighbourhood by a random fraction of a step, as a
        search's grid falls anywhere relative to a particle.
    search_defocus_min, search_defocus_max, search_defocus_step : float
        The search's defocus planes relative to each micrograph's defocus (A), for
        its null and threshold.
    search_psi_step, search_theta_step : float
        The search's orientation grid (degrees), for its threshold.
    threshold : bool
        Include the search's threshold (Leopard-EM's analytic null, re-evaluated for
        each correction). Without it the fit maximises z alone and favours sharp
        templates.
    n_threshold_micrographs : int
        Micrographs the threshold is predicted on (its change with the correction
        hardly depends on the micrograph).
    threshold_false_positives : float
        False positives per micrograph the threshold is set for.
    threshold_model : Literal["linear", "exact"]
        ``linear``: during the fit, the threshold linear in log h per bin (from
        central differences; it changes nearly linearly); ``exact``: the analytic
        null at every evaluation (slow). The exact threshold is always reported at
        the solution.
    n_slice_orientations : int
        Random orientations for the template's ring profiles (null mean and
        variance).
    held_out : bool
        Also fit on alternate micrographs and score on the others.
    max_evaluations : int
        Objective evaluations per optimiser.
    refined_params_path : str | None
        PICASSO's ``refined_ctf_params.pkl`` (magnification matrix and beam tilt) to
        use instead of the particle CSVs' optics.
    seed : int
        Seed of the neighbourhoods' offsets and of the sampled orientations.
    """

    n_knots: int = Field(default=7, ge=2)
    resolution_range: tuple[float, float] = (100.0, 2.0)
    monotone: bool = False
    n_bins: int = Field(default=48, ge=8)
    angle_step: float = Field(default=2.0, gt=0.0)
    angle_points: int = Field(default=3, ge=1)
    defocus_step: float = Field(default=200.0, gt=0.0)
    defocus_points: int = Field(default=3, ge=1)
    shift_step: float = Field(default=1.0, gt=0.0)
    shift_points: int = Field(default=3, ge=1)
    random_offset: bool = True
    search_defocus_min: float = -1200.0
    search_defocus_max: float = 1200.0
    search_defocus_step: float = Field(default=200.0, gt=0.0)
    search_psi_step: float = Field(default=1.5, gt=0.0)
    search_theta_step: float = Field(default=2.5, gt=0.0)
    threshold: bool = True
    n_threshold_micrographs: int = Field(default=1, ge=1)
    threshold_false_positives: float = Field(default=1.0, gt=0.0)
    threshold_model: Literal["linear", "exact"] = "linear"
    n_slice_orientations: int = Field(default=256, ge=8)
    held_out: bool = True
    max_evaluations: int = Field(default=4000, ge=10)
    refined_params_path: str | None = None
    seed: int = 0

    @model_validator(mode="after")
    def validate_ranges(self) -> Self:
        """Check the resolution range and the search's defocus range."""
        low, high = self.resolution_range
        if not low > high > 0:
            raise ValueError("resolution_range must be (low, high) with low > high > 0")
        if self.search_defocus_max < self.search_defocus_min:
            raise ValueError("search_defocus_max must be >= search_defocus_min")
        return self

"""Manager of the template envelope program: a smooth correction to the template."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from leopard_em.pydantic_models.config import PreprocessingFilters

from picasso.config import (
    ComputationalConfig,
    InputConfig,
    OutputConfig,
    TemplateEnvelopeConfig,
)
from picasso.utils.custom_types import BaseModelPICASSO
from picasso.utils.data_io import (
    get_results_files,
    load_template_tensor,
    read_refined_ctf_params,
)


def _first(values: Any) -> Any:
    return values.iloc[0] if hasattr(values, "iloc") else values


class TemplateEnvelopeManager(BaseModelPICASSO):
    """Fit a smooth radial correction to the template from known particles.

    Run after CTF refinement, on its refined particle CSVs (one per micrograph): the
    correction is a property of the projection, like the optics, and should not
    absorb their errors. See :mod:`picasso.core.template_envelope` for the method.

    Outputs (``output_config.output_directory``):

    * ``template_envelope_correction.csv``: the correction h(k) relative to the
      template used here, as a radial curve (``frequency,envelope`` rows, frequency in
      1/A; the knots and log values are in its ``#`` comments).
      ``ttsim3d-refilter --envelope-filepath`` applies it to the map;
    * ``template_envelope_fit.json``: the fit's diagnostics (the changes of z and of
      the threshold, the held-out check, the correction per bin).

    Attributes
    ----------
    input_config : InputConfig
        Template and particle CSVs.
    output_config : OutputConfig
        Where to write.
    computational_config : ComputationalConfig
        Device (the first of ``gpu_ids``).
    preprocessing_filters : PreprocessingFilters
        Filters, as in the search and CTF refinement.
    apply_global_filtering : bool
        Filter the whole micrograph before extracting particles (as CTF refinement).
    template_envelope_config : TemplateEnvelopeConfig
        The correction and its scoring.
    """

    input_config: InputConfig
    output_config: OutputConfig
    computational_config: ComputationalConfig
    preprocessing_filters: PreprocessingFilters
    apply_global_filtering: bool = True
    template_envelope_config: TemplateEnvelopeConfig = TemplateEnvelopeConfig()

    # pylint: disable=too-many-locals
    def run(self) -> dict[str, Any]:
        """Fit the correction and write the outputs; returns the diagnostics."""
        # pylint: disable=import-outside-toplevel
        from leopard_em.analysis.analytic_null import RadialBins, random_slice_rings

        from picasso.core.core_ctf_refine_utils import (
            setup_particle_backend_for_micrograph,
        )
        from picasso.core.template_envelope import (
            EnvelopeObjective,
            EnvelopePieces,
            EnvelopeSpline,
            LinearisedThreshold,
            PoseNeighbourhood,
            fit_envelope,
            held_out_check,
            micrograph_filters,
            micrograph_pieces,
            search_template_moments,
            write_envelope_csv,
        )

        cfg = self.template_envelope_config
        out_dir = self.output_config.output_directory
        if out_dir is None:
            raise ValueError("output_config.output_directory must be set.")
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        device = torch.device(self.computational_config.gpu_devices[0])
        template = load_template_tensor(
            template_volume=None, template_volume_path=self.input_config.template_path
        )
        files = get_results_files(
            results_directory=self.input_config.results_directory,
            results_pattern=self.input_config.results_pattern,
        )
        mag, odd = self._refined_optics()
        bins = RadialBins.uniform_sqrt(cfg.n_bins)
        offsets = np.arange(
            cfg.search_defocus_min,
            cfg.search_defocus_max + 0.5 * cfg.search_defocus_step,
            cfg.search_defocus_step,
        )
        neighbourhood = PoseNeighbourhood(
            angle_step=cfg.angle_step,
            angle_points=cfg.angle_points,
            defocus_step=cfg.defocus_step,
            defocus_points=cfg.defocus_points,
            shift_step=cfg.shift_step,
            shift_points=cfg.shift_points,
            random_offset=cfg.random_offset,
        )
        rng = np.random.default_rng(cfg.seed)
        parts = []
        rings = template_dft = None
        for path in files:
            kwargs = setup_particle_backend_for_micrograph(
                results_path=path,
                template=template,
                template_box_size=self.input_config.template_box_size,
                device=device,
                preprocessing_filters=self.preprocessing_filters,
                euler_angle_offsets=torch.zeros(1, 3),
                defocus_offsets=torch.zeros(1),
                pixel_size_offsets=torch.zeros(1),
                apply_global_filtering=self.apply_global_filtering,
                anistropic_mag=mag,
                odd_zernikes=odd,
            )
            if template_dft is None:
                template_dft = kwargs["template_dft"].to(device)
            if rings is None:
                # energy profile through the first micrograph's filter and CTF
                rings = random_slice_rings(
                    template_dft,
                    cfg.n_slice_orientations,
                    mag_matrix=kwargs.get("mag_matrix"),
                    energy_filter=micrograph_filters(kwargs, np.zeros(1), device)[0],
                    seed=cfg.seed,
                )
            moments = search_template_moments(kwargs, rings, bins, offsets, device)
            parts.append(
                micrograph_pieces(
                    kwargs,
                    template_dft,
                    moments,
                    neighbourhood,
                    rng,
                    device,
                    name=Path(path).stem,
                )
            )
            del kwargs
        pieces = EnvelopePieces.concatenate(parts).to(device)
        threshold = (
            self._threshold(files[: cfg.n_threshold_micrographs], template, bins, mag)
            if cfg.threshold
            else None
        )
        spline = EnvelopeSpline.uniform(cfg.n_knots, cfg.resolution_range)
        fit_threshold = threshold
        if threshold is not None and cfg.threshold_model == "linear":
            fit_threshold = LinearisedThreshold(threshold, bins.n_bins)
        fit = fit_envelope(
            pieces, spline, fit_threshold, cfg.monotone, cfg.max_evaluations
        )
        if threshold is not None and cfg.threshold_model == "linear":
            # second pass: the threshold linearised about the first solution
            fit_threshold = LinearisedThreshold(
                threshold, bins.n_bins, centre=fit.filter
            )
            fit = fit_envelope(
                pieces, spline, fit_threshold, cfg.monotone, cfg.max_evaluations
            )
        exact = EnvelopeObjective(pieces, spline, threshold, cfg.monotone)
        log_z, log_t = exact.parts(fit.filter)
        net = (log_z - exact.base[0]) - (log_t - exact.base[1])
        diagnostics: dict[str, Any] = {
            "particles": int(pieces.correlation.shape[0]),
            "micrographs": pieces.micrographs,
            "poses_per_particle": int(pieces.correlation.shape[1]),
            "shifts_per_pose": int(pieces.correlation.shape[3]),
            "frequency": pieces.frequency.tolist(),
            "correction": fit.filter.tolist(),
            "knot_frequency": spline.knot_frequency.tolist(),
            "log_values": fit.log_values.tolist(),
            "objective": net,
            "z_change": log_z - exact.base[0],
            "threshold_change": log_t - exact.base[1],
            "threshold_change_fit_model": fit.threshold_change,
            "net_percent": 100.0 * math.expm1(net),
            "evaluations": fit.evaluations,
            "config": cfg.model_dump(),
        }
        if cfg.held_out:
            diagnostics["held_out"] = held_out_check(
                pieces, spline, fit_threshold, cfg.monotone, cfg.max_evaluations
            )
        frequency, correction = spline.correction_curve(fit.log_values)
        write_envelope_csv(
            Path(out_dir) / "template_envelope_correction.csv",
            frequency,
            correction,
            comments={
                "program": "PICASSO template_envelope",
                "template": str(self.input_config.template_path),
                "knot_frequency": spline.knot_frequency.tolist(),
                "log_values": fit.log_values.tolist(),
                "net_percent": diagnostics["net_percent"],
            },
        )
        with open(
            Path(out_dir) / "template_envelope_fit.json", "w", encoding="utf-8"
        ) as f:
            json.dump(diagnostics, f, indent=1)
        return diagnostics

    def _refined_optics(
        self,
    ) -> tuple[torch.Tensor | None, dict[str, torch.Tensor] | None]:
        """Magnification matrix and odd Zernikes from refined_params_path, if set."""
        path = self.template_envelope_config.refined_params_path
        if path is None:
            return None, None
        params = read_refined_ctf_params(path)
        mag = params.get("anistropic_mag")
        odd = params.get("odd_zernikes")
        if odd is not None:
            # the refined values (Z31c, Z31s); setup takes them in asinh space
            odd = {
                f"asinh_{key}": torch.asinh(
                    torch.as_tensor(value).detach().double().cpu() / 1e6
                )
                for key, value in odd.items()
            }
        if mag is not None:
            mag = torch.as_tensor(mag).detach().float().cpu()
        return mag, odd

    # pylint: disable=too-many-locals
    def _threshold(
        self,
        files: list[str],
        template: torch.Tensor,
        bins: Any,
        mag: torch.Tensor | None,
    ) -> Any:
        """t(h): the search's 1-false-positive threshold for a correction per bin.

        Leopard-EM's analytic null of a match_template search with this config's
        grid, on the first micrographs, re-evaluated for each correction
        (geometric mean over the micrographs).
        """
        cfg = self.template_envelope_config
        nulls = self.threshold_nulls(files, template, bins, mag)

        def threshold(h: np.ndarray | None) -> float:
            logs = [
                math.log(n.zscore_cutoff(h, cfg.threshold_false_positives))
                for n in nulls
            ]
            return math.exp(float(np.mean(logs)))

        return threshold

    def threshold_nulls(
        self,
        files: list[str],
        template: torch.Tensor,
        bins: Any,
        mag: torch.Tensor | None,
    ) -> list[Any]:
        """Leopard-EM's filterable analytic null of the search, per micrograph."""
        # pylint: disable=import-outside-toplevel
        from leopard_em.analysis.analytic_null import (
            prepare_filtered_match_template_null,
        )
        from leopard_em.pydantic_models.config import (
            ComputationalConfigMatch,
            DefocusSearchConfig,
            FastFFTPaddingConfig,
            OrientationSearchConfig,
        )
        from leopard_em.pydantic_models.data_structures import OpticsGroup
        from leopard_em.pydantic_models.managers import MatchTemplateManager

        from picasso.utils.data_io import load_mrc_image

        cfg = self.template_envelope_config
        device = torch.device(self.computational_config.gpu_devices[0])
        nulls = []
        for path in files:
            df = pd.read_csv(path)
            image = load_mrc_image(_first(df["micrograph_path"]))
            optics = OpticsGroup(
                label="picasso_template_envelope",
                pixel_size=float(_first(df["pixel_size"])),
                voltage=float(_first(df["voltage"])),
                spherical_aberration=float(_first(df["spherical_aberration"])),
                amplitude_contrast_ratio=float(_first(df["amplitude_contrast_ratio"])),
                phase_shift=float(_first(df.get("phase_shift", pd.Series([0.0])))),
                defocus_u=float(df["defocus_u"].median()),
                defocus_v=float(df["defocus_v"].median()),
                astigmatism_angle=float(df["astigmatism_angle"].median()),
                ctf_B_factor=float(_first(df.get("ctf_B_factor", pd.Series([0.0])))),
            )
            manager = MatchTemplateManager.model_construct(
                micrograph_path=str(_first(df["micrograph_path"])),
                template_volume_path=self.input_config.template_path,
                optics_group=optics,
                defocus_search_config=DefocusSearchConfig(
                    enabled=True,
                    defocus_min=cfg.search_defocus_min,
                    defocus_max=cfg.search_defocus_max,
                    defocus_step=cfg.search_defocus_step,
                ),
                orientation_search_config=OrientationSearchConfig(
                    psi_step=cfg.search_psi_step, theta_step=cfg.search_theta_step
                ),
                preprocessing_filters=self.preprocessing_filters,
                fast_fft_padding=FastFFTPaddingConfig(enabled=False),
                computational_config=ComputationalConfigMatch(),
            )
            manager.micrograph = image
            manager.template_volume = template
            kwargs = manager.make_backend_core_function_kwargs()
            if mag is not None:
                kwargs["mag_matrix"] = mag
            h, w = template.shape[-2:]
            valid_area = float((image.shape[-2] - h + 1) * (image.shape[-1] - w + 1))
            null = prepare_filtered_match_template_null(
                kwargs, valid_area, bins, device=device, seed=cfg.seed
            )
            nulls.append(null.fast(cfg.threshold_false_positives))
            del kwargs, manager
        return nulls

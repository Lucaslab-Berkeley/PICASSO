"""Manager for subtracting fitted particles from their micrographs."""

import json
from pathlib import Path
from typing import Any

import mrcfile
import numpy as np
import pandas as pd
import torch
from leopard_em.pydantic_models.config import PreprocessingFilters
from pydantic import Field

from picasso.config import (
    ComputationalConfig,
    InputConfig,
    OutputConfig,
    SignalSubtractConfig,
)
from picasso.core.core_signal_subtract import core_subtract_particles
from picasso.utils.custom_types import BaseModelPICASSO
from picasso.utils.data_io import get_results_files, load_template_tensor


class SignalSubtractManager(BaseModelPICASSO):
    """Subtract the fitted particles of each results table from its micrograph.

    Typical use: after CTF refinement, point ``input_config`` at the
    ``*_ctf-refine.csv`` tables (refined poses plus the refined optics) and the
    template that was refined against. For every table the particles are
    rendered with those optics, fitted jointly in the whitened micrograph and
    subtracted; the subtracted micrograph can then be searched for other
    targets.

    Attributes
    ----------
    input_config : InputConfig
        Template, results directory and pattern, batch size.
    output_config : OutputConfig
        Output directory (required) and overwrite policy.
    computational_config : ComputationalConfig
        Device to compute on (the first one if several are given).
    signal_subtract_config : SignalSubtractConfig
        Amplitude mode, deduplication, footprint, B-factor.
    preprocessing_filters : PreprocessingFilters
        Whitening and bandpass filters for the fit (as for CTF refinement).

    Methods
    -------
    subtract_results_file(results_path) -> dict[str, Any]
        Subtract one table's particles and write the outputs.
    subtract_all() -> dict[str, dict[str, Any]]
        Run every table matching the input pattern and write a summary JSON.
    """

    input_config: InputConfig
    output_config: OutputConfig
    computational_config: ComputationalConfig = Field(
        default_factory=ComputationalConfig
    )
    signal_subtract_config: SignalSubtractConfig = Field(
        default_factory=SignalSubtractConfig
    )
    preprocessing_filters: PreprocessingFilters = Field(
        default_factory=PreprocessingFilters
    )

    def _output_directory(self) -> Path:
        if self.output_config.output_directory is None:
            raise ValueError("output_config.output_directory must be set.")
        out = Path(self.output_config.output_directory)
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _check_writable(self, path: Path) -> None:
        if path.exists() and not self.output_config.allow_file_overwrite:
            raise ValueError(
                f"'{path}' exists and output_config.allow_file_overwrite is False."
            )

    def _load_template(self) -> torch.Tensor:
        template = load_template_tensor(
            template_volume_path=self.input_config.template_path
        )
        box = tuple(self.input_config.template_box_size)
        if tuple(template.shape[-2:]) != box:
            raise ValueError(
                f"Template shape {tuple(template.shape)} does not match "
                f"template_box_size {box}."
            )
        return template

    def subtract_results_file(
        self, results_path: str, template: torch.Tensor | None = None
    ) -> dict[str, Any]:
        """Fit and subtract the particles of one results table.

        Writes ``<micrograph>_subtracted.mrc``, optionally
        ``<micrograph>_subtracted_model.mrc``, and ``<table>_subtracted.csv`` (the
        table plus ``subtract_*`` columns) to the output directory.

        Parameters
        ----------
        results_path : str
            Results CSV of one micrograph.
        template : torch.Tensor | None
            Template volume; loaded from ``input_config`` when None.

        Returns
        -------
        dict[str, Any]
            Summary of the fit and the output paths.
        """
        out = self._output_directory()
        cfg = self.signal_subtract_config
        device = self.computational_config.gpu_device
        if template is None:
            template = self._load_template()

        particles = pd.read_csv(results_path)
        if "Unnamed: 0" in particles.columns:
            particles = particles.drop(columns="Unnamed: 0")
        micrographs = particles["micrograph_path"].unique()
        if len(micrographs) != 1:
            raise ValueError(
                f"{results_path} must hold the particles of exactly one micrograph, "
                f"found {len(micrographs)}."
            )
        micrograph_path = Path(micrographs[0])
        with mrcfile.open(micrograph_path, permissive=True) as mrc:
            image = torch.from_numpy(np.asarray(mrc.data, dtype=np.float32).copy())
            voxel_size = mrc.voxel_size.copy()

        result = core_subtract_particles(
            image=image.to(device),
            template=template.to(device),
            particles=particles,
            preprocessing_filters=self.preprocessing_filters,
            amplitude_mode=cfg.amplitude_mode,
            deduplicate_radius=cfg.deduplicate_radius,
            score_column=cfg.score_column,
            footprint_radii=cfg.footprint_radii(
                (int(template.shape[-2]), int(template.shape[-1]))
            ),
            ctf_b_factor=cfg.ctf_b_factor,
            batch_size=self.input_config.batch_size,
        )

        stem = micrograph_path.stem
        paths = {"subtracted": out / f"{stem}_subtracted.mrc"}
        if cfg.write_model:
            paths["model"] = out / f"{stem}_subtracted_model.mrc"
        paths["table"] = out / f"{Path(results_path).stem}_subtracted.csv"
        for path in paths.values():
            self._check_writable(path)
        for key, data in (("subtracted", result.subtracted), ("model", result.model)):
            if key in paths:
                with mrcfile.new(paths[key], overwrite=True) as mrc:
                    mrc.set_data(data.detach().cpu().numpy().astype(np.float32))
                    mrc.voxel_size = voxel_size

        table = particles.copy()
        table["subtract_kept"] = result.keep
        table["subtract_amplitude"] = result.amplitudes
        table["subtract_amplitude_se"] = result.standard_errors
        table["subtract_signal_before"] = result.signal_before
        table["subtract_signal_after"] = result.signal_after
        table["subtracted_micrograph_path"] = str(paths["subtracted"])
        table.to_csv(paths["table"], index=False)

        return {
            **result.summary,
            "results_path": str(results_path),
            "micrograph_path": str(micrograph_path),
            **{f"{k}_path": str(v) for k, v in paths.items()},
        }

    def subtract_all(self) -> dict[str, dict[str, Any]]:
        """Subtract every results table matching the input pattern.

        Returns
        -------
        dict[str, dict[str, Any]]
            Summary per results file; also written to
            ``signal_subtract_summary.json`` in the output directory.
        """
        out = self._output_directory()
        template = self._load_template()
        files = get_results_files(
            self.input_config.results_directory, self.input_config.results_pattern
        )
        summaries = {}
        for path in files:
            summaries[Path(path).name] = self.subtract_results_file(path, template)
        summary_path = out / "signal_subtract_summary.json"
        self._check_writable(summary_path)
        summary_path.write_text(json.dumps(summaries, indent=1))
        return summaries

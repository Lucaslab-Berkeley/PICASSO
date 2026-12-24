"""Read RIPPLE's depth-corrected and grouped sums, and write them subtracted."""

import shutil
from dataclasses import dataclass
from pathlib import Path

import mrcfile
import numpy as np
import pandas as pd

from picasso.config.depth_sums_config import DepthSumsConfig
from picasso.core.core_depth_sums import (
    DepthMotion,
    DepthSums,
    FrameShares,
    assign_frames,
    read_table,
)


def write_image(path: Path, data: np.ndarray, voxel_size: np.recarray) -> None:
    """Write a float32 image, or a stack of images, with a voxel size."""
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.asarray(data, dtype=np.float32))
        mrc.voxel_size = voxel_size


def _header(path: Path) -> tuple[tuple[int, ...], float]:
    """Shape and pixel size (A) of an MRC file, without reading its data."""
    with mrcfile.mmap(path, permissive=True) as mrc:
        pixel_size = float(mrc.voxel_size.x)
        if pixel_size <= 0:
            raise ValueError(f"{path} has no pixel size in its header")
        return tuple(mrc.data.shape), pixel_size


@dataclass
class DepthSumsFiles:
    """The files of one micrograph's depth sums.

    Attributes
    ----------
    config : DepthSumsConfig
        Where they are.
    depth : DepthSums
        The motion, the frames' shares and the sums' geometry.
    planes : pd.DataFrame | None
        ``_planes.csv``.
    """

    config: DepthSumsConfig
    depth: DepthSums
    planes: pd.DataFrame | None

    @classmethod
    def load(
        cls, config: DepthSumsConfig, image_shape: tuple[int, int], depth_bin: float
    ) -> "DepthSumsFiles":
        """Read the tables and check them against each other and the images.

        Parameters
        ----------
        config : DepthSumsConfig
            The micrograph's files.
        image_shape : tuple[int, int]
            Shape of the ordinary sum.
        depth_bin : float
            Width of the particles' depth bins, Angstroms.

        Returns
        -------
        DepthSumsFiles
        """
        tables = [FrameShares.from_csv(path) for path in cls._shares_paths(config)]
        if not tables[0].matches(tables[-1]):
            raise ValueError(
                "the plane sums and the group sums were made with different frames or "
                "frame weights (their _shares.csv differ)"
            )
        planes = frame_group = None
        headers = []
        if config.planes_path is not None:
            path = Path(config.planes_path)
            planes = read_table(path, ("file", "defocus", "largest_displacement"))
            headers += [(f, *_header(path.with_name(f))) for f in planes["file"]]
        if config.groups_path is not None:
            path = Path(config.groups_path)
            groups = read_table(
                path.with_name(f"{path.stem}_groups.csv"),
                ("exposure_start", "exposure_end"),
            )
            frame_group = assign_frames(
                tables[0],
                groups["exposure_start"].to_numpy(dtype=float),
                groups["exposure_end"].to_numpy(dtype=float),
            )
            shape, pixel_size = _header(path)
            if len(shape) != 3 or shape[0] != len(groups):
                raise ValueError(f"{path} must hold {len(groups)} images, has {shape}")
            headers.append((path.name, shape[1:], pixel_size))
        for name, shape, pixel_size in headers:
            if shape != tuple(image_shape) or not np.isclose(
                pixel_size, headers[0][2], rtol=1e-4
            ):
                raise ValueError(
                    f"{name} ({shape}, {pixel_size:g} A) does not match the micrograph "
                    f"({tuple(image_shape)}, {headers[0][2]:g} A)"
                )
        depth = DepthSums(
            motion=DepthMotion.from_json(config.depth_motion_path),
            shares=tables[0],
            pixel_size=headers[0][2],
            plane_defocus=np.zeros(0) if planes is None else planes["defocus"],
            frame_group=frame_group,
            depth_bin=depth_bin,
        )
        if planes is not None:
            depth.check_planes(planes["largest_displacement"].to_numpy(dtype=float))
        return cls(config, depth, planes)

    @staticmethod
    def _shares_paths(config: DepthSumsConfig) -> list[Path]:
        """``<name>_shares.csv`` of the planes and of the groups, those given."""
        return [
            Path(path).with_name(f"{name}_shares.csv")
            for path, name in (
                (config.planes_path, config.planes_name),
                (config.groups_path, config.groups_name),
            )
            if path is not None
        ]

    def _output_planes(self) -> pd.DataFrame:
        """``_planes.csv`` of the subtracted planes."""
        assert self.planes is not None
        name = str(self.config.planes_name)
        table = self.planes.copy()
        if not table["file"].str.startswith(name).all():
            raise ValueError(f"the planes' files must be named {name}_dz<offset>.mrc")
        table["file"] = [f"{name}_subtracted{f[len(name) :]}" for f in table["file"]]
        return table

    def output_paths(self, directory: Path) -> dict[str, Path]:
        """Every file :meth:`write_subtracted` writes, by what it is.

        Parameters
        ----------
        directory : Path
            Output directory.

        Returns
        -------
        dict[str, Path]
            ``<name>`` becomes ``<name>_subtracted``; the rest of each name is kept.
        """
        paths = {}
        if self.planes is not None:
            name = f"{self.config.planes_name}_subtracted"
            paths["planes"] = directory / f"{name}_planes.csv"
            paths["planes_shares"] = directory / f"{name}_shares.csv"
            for file in self._output_planes()["file"]:
                paths[file] = directory / file
        if self.config.groups_path is not None:
            name = f"{self.config.groups_name}_subtracted"
            paths["groups"] = directory / f"{name}.mrc"
            paths["groups_table"] = directory / f"{name}_groups.csv"
            paths["groups_shares"] = directory / f"{name}_shares.csv"
        return paths

    def write_subtracted(
        self, directory: Path, plane_models: np.ndarray, group_models: np.ndarray
    ) -> None:
        """Subtract the models and write the sums in the layout they were read in.

        Parameters
        ----------
        directory : Path
            Output directory.
        plane_models, group_models : np.ndarray
            (P, H, W) and (G, H, W) model images.
        """
        paths = self.output_paths(directory)
        shares = self._shares_paths(self.config)
        if self.planes is not None:
            source = Path(str(self.config.planes_path))
            table = self._output_planes()
            for file, new, model in zip(
                self.planes["file"], table["file"], plane_models, strict=True
            ):
                with mrcfile.open(source.with_name(file), permissive=True) as mrc:
                    write_image(paths[new], mrc.data - model, mrc.voxel_size.copy())
            table.to_csv(paths["planes"], index=False)
            shutil.copyfile(shares[0], paths["planes_shares"])
        if self.config.groups_path is not None:
            source = Path(self.config.groups_path)
            with mrcfile.mmap(source, permissive=True) as mrc:
                write_image(
                    paths["groups"], mrc.data - group_models, mrc.voxel_size.copy()
                )
            shutil.copyfile(
                source.with_name(f"{source.stem}_groups.csv"), paths["groups_table"]
            )
            shutil.copyfile(shares[-1], paths["groups_shares"])

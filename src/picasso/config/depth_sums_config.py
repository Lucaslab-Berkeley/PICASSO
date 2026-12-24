"""Configuration of a micrograph's sums for a depth-dependent search."""

from pathlib import Path

from pydantic import model_validator
from typing_extensions import Self

from picasso.utils.custom_types import BaseModelPICASSO

PLANES_SUFFIX = "_planes.csv"


class DepthSumsConfig(BaseModelPICASSO):
    """RIPPLE's depth-corrected and grouped sums of one micrograph.

    Each set of sums has a ``<name>``. Its tables are read from next to it:
    ``<name>_shares.csv`` for both sets, and ``<name>_groups.csv`` for a group stack.

    Attributes
    ----------
    micrograph_path : str
        The ordinary sum, as the results table's ``micrograph_path`` names it.
    depth_motion_path : str
        The movie's ``_depth_motion.json``.
    planes_path : str | None
        ``<name>_planes.csv``: one sum per defocus plane, each corrected for the
        motion at that depth. The images are next to it.
    groups_path : str | None
        ``<name>.mrc``: the ordinary sum split into groups of frames.
    """

    micrograph_path: str
    depth_motion_path: str
    planes_path: str | None = None
    groups_path: str | None = None

    @model_validator(mode="after")
    def validate_sums(self) -> Self:
        """Require at least one set of sums, and the planes' table by its name.

        Returns
        -------
        Self
            The validated instance.

        Raises
        ------
        ValueError
            If neither set is given or planes_path is not a ``_planes.csv``.
        """
        if self.planes_path is None and self.groups_path is None:
            raise ValueError("set planes_path, groups_path or both")
        if self.planes_path is not None and not self.planes_path.endswith(
            PLANES_SUFFIX
        ):
            raise ValueError(
                f"planes_path must be a <name>{PLANES_SUFFIX}, got '{self.planes_path}'"
            )
        return self

    @property
    def planes_name(self) -> str | None:
        """``<name>`` of the plane sums."""
        if self.planes_path is None:
            return None
        return Path(self.planes_path).name.removesuffix(PLANES_SUFFIX)

    @property
    def groups_name(self) -> str | None:
        """``<name>`` of the group sums."""
        return None if self.groups_path is None else Path(self.groups_path).stem

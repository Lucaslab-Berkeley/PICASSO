"""Fitting configuration for the CTF estimation program."""

from pydantic import Field
from torch_ctf_estimation.models import CTFFittingParams


class CtfEstimateFittingConfig(CTFFittingParams):
    """torch-ctf-estimation fitting parameters plus PICASSO's astigmatism start.

    Astigmatism values here are ``defocus_u - defocus_v`` in Angstroms (the
    CTFFIND convention), i.e. twice torch-ctf's ``astigmatism``.

    Attributes
    ----------
    astigmatism_search : bool
        Grid-search astigmatism and angle on the patch-mean spectrum and start
        the 2D fit there, with the step sizes below. If False, the 2D fit uses
        torch-ctf-estimation's own start (500 A) and steps.
    astigmatism_search_max_angstroms : float
        Largest ``defocus_u - defocus_v`` searched.
    astigmatism_search_step_angstroms : float
        Coarse search step for ``defocus_u - defocus_v``.
    astigmatism_lr_angstroms : float
        Adam step on ``defocus_u - defocus_v`` in the 2D fit.
    astigmatism_angle_lr : float
        Adam step on the astigmatism direction (unit-vector components; 0.01
        is about 0.6 degrees).
    """

    astigmatism_search: bool = True
    astigmatism_search_max_angstroms: float = Field(default=5000.0, gt=0.0)
    astigmatism_search_step_angstroms: float = Field(default=50.0, gt=0.0)
    astigmatism_lr_angstroms: float = Field(default=20.0, gt=0.0)
    astigmatism_angle_lr: float = Field(default=0.01, gt=0.0)

"""Fitting configuration for the CTF estimation program.

The program's ``fitting_config`` is torch-ctf-estimation's ``CTFFittingParams``.
That includes the astigmatism search (``astigmatism_search``,
``astigmatism_search_max_angstroms``, ``astigmatism_search_step_angstroms``,
``astigmatism_lr_angstroms`` and ``astigmatism_angle_lr``; values in Angstroms of
``defocus_u - defocus_v``), which used to be PICASSO's own fields. The name is
kept so existing imports and YAML files work unchanged.
"""

from torch_ctf_estimation.models import CTFFittingParams

CtfEstimateFittingConfig = CTFFittingParams

__all__ = ["CtfEstimateFittingConfig"]

"""Tests for subtracting particles from depth-corrected and grouped sums.

The images are made here frame by frame, in numpy, from the particles' models: frame
``f`` holds a particle at ``p + u_f(z)``, times the frame's share. A plane is the sum of
the frames moved back by ``u_f(d)``. Nothing of the depth code under test is used.
"""

import json
import shutil

import mrcfile
import numpy as np
import pandas as pd
import pytest
import torch
from leopard_em.pydantic_models.config import PreprocessingFilters
from test_signal_subtract import BOX, _render, _table, _template

from picasso.config import DepthSumsConfig
from picasso.core.core_depth_sums import (
    DepthMotion,
    DepthSums,
    FrameShares,
    assign_frames,
)
from picasso.core.core_signal_subtract import (
    core_subtract_particles,
    place_in_depth_sums,
    place_models,
    soft_disc,
)
from picasso.managers import SignalSubtractManager

SHAPE = (192, 224)
PIXEL = 1.0
N_FRAMES = 12
PER_FRAME = 2.0
EDGES = np.arange(N_FRAMES + 1) * PER_FRAME
MIDDLE = (EDGES[1:] + EDGES[:-1]) / 2
REFERENCE = 7800.0
PLANES = REFERENCE + np.array([-400.0, -200.0, 0.0, 200.0, 400.0])
GROUPS = [slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12)]
CENTRES = np.array([[40, 40], [58, 62], [100, 150], [150, 60]])
ANGLES = np.array([[10, 40, 70], [200, 120, 15], [90, 60, 300], [30, 20, 50.0]])
DEPTHS = np.array([-400.0, -120.0, 150.0, 400.0])  # from REFERENCE, one per bin
TRUTH = np.array([1.0, 1.5, 0.8, 1.2])
# displacement at the reference and per Angstrom of defocus, both linear in exposure
SHIFT = np.array([0.05, -0.08])  # A (y, x) per e-/A^2
GRADIENT = np.array([5e-4, -3e-4])  # A (y, x) per A of defocus and e-/A^2
FREQUENCY = np.linspace(0, 0.5 / PIXEL, 65)


def _shares(k: np.ndarray) -> np.ndarray:
    """(frames, *k.shape): later frames keep less of the high frequencies."""
    decay = MIDDLE.reshape(-1, *[1] * np.ndim(k))
    weight = np.exp(-decay * (0.02 + 3.0 * np.minimum(k, FREQUENCY[-1]) ** 2))
    return weight / weight.sum(0)


def _moved(defocus: float, factor: float = 1.0) -> np.ndarray:
    """(frames, 2) displacement in pixels, zero on average over 10-3.5 A."""
    k = np.linspace(1 / 10, 1 / 3.5, 400)
    weight = (_shares(k) * k).sum(1)
    weight /= weight.sum()
    u = (SHIFT + GRADIENT * (defocus - REFERENCE)) * MIDDLE[:, None]
    return factor * (u - weight @ u) / PIXEL


def _shift(image_dft: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Move an image's content by ``d`` (y, x) pixels."""
    ky, kx = np.fft.fftfreq(SHAPE[0])[:, None], np.fft.rfftfreq(SHAPE[1])[None]
    return image_dft * np.exp(-2j * np.pi * (ky * d[0] + kx * d[1]))


def _k() -> np.ndarray:
    return (
        np.hypot(np.fft.fftfreq(SHAPE[0])[:, None], np.fft.rfftfreq(SHAPE[1])[None])
        / PIXEL
    )


def _particles() -> tuple[torch.Tensor, pd.DataFrame, torch.Tensor]:
    """Template, table with the particles' depths, and their masked models."""
    template = _template()
    table = _table(CENTRES, ANGLES)
    assert (table["defocus_u"] + table["defocus_v"]).iloc[0] / 2 == REFERENCE
    table["refined_relative_defocus"] = DEPTHS
    disc = soft_disc((BOX, BOX), 12.0, 15.0, torch.device("cpu"))
    return template, table, _render(table, template) * disc


def _sums(
    models: torch.Tensor, factor: float = 1.0, noise: float = 0.0, seed: int = 0
) -> dict[str, np.ndarray]:
    """The ordinary, grouped and depth-corrected sums of synthetic frames."""
    shares, rng = _shares(_k()), np.random.default_rng(seed)
    frames = np.zeros((N_FRAMES, SHAPE[0], SHAPE[1] // 2 + 1), complex)
    for j, z in enumerate(REFERENCE + DEPTHS):
        still = place_models(models[[j]], CENTRES[[j]], TRUTH[[j]], SHAPE)
        dft = np.fft.rfft2(still.double().numpy())
        for f, u in enumerate(_moved(z, factor)):
            frames[f] += shares[f] * _shift(dft, u)
    sd = np.fft.irfft2(frames.sum(0), s=SHAPE).std()
    for f in range(N_FRAMES):
        # as shot noise in a dose-weighted sum: power in proportion to the share
        frames[f] += np.sqrt(shares[f]) * np.fft.rfft2(rng.normal(0, noise * sd, SHAPE))
    planes = [sum(map(_shift, frames, -_moved(d, factor))) for d in PLANES]
    return {
        "ordinary": np.fft.irfft2(frames.sum(0), s=SHAPE),
        "groups": np.stack([np.fft.irfft2(frames[g].sum(0), s=SHAPE) for g in GROUPS]),
        "planes": np.stack([np.fft.irfft2(p, s=SHAPE) for p in planes]),
    }


def _write_motion(path, factor: float = 1.0) -> None:
    knots = np.array([0.0, 4.0, 10.0, EDGES[-1]])
    pair = {
        f"{name}_{axis}": (factor * rate[i] * knots).tolist()
        for name, rate in (("shift", SHIFT), ("gradient", GRADIENT))
        for i, axis in enumerate("yx")
    }
    data = {
        "format": "ripple_depth_motion",
        "version": 1,
        "reference_defocus": REFERENCE,
        "exposure_start": EDGES[:-1].tolist(),
        "exposure_end": EDGES[1:].tolist(),
        "spline": {"exposure": knots.tolist(), **pair},
    }
    path.write_text(json.dumps(data))


def _write_shares(path) -> None:
    table = pd.DataFrame(_shares(FREQUENCY), columns=[f"{k:.8f}" for k in FREQUENCY])
    table.insert(0, "exposure_start", EDGES[:-1])
    table.insert(1, "exposure_end", EDGES[1:])
    table.to_csv(path, index=False)


def _depth(tmp_path, factor: float = 1.0) -> DepthSums:
    _write_motion(tmp_path / "motion.json", factor)
    _write_shares(tmp_path / "shares.csv")
    return DepthSums(
        motion=DepthMotion.from_json(tmp_path / "motion.json"),
        shares=FrameShares.from_csv(tmp_path / "shares.csv"),
        pixel_size=PIXEL,
        plane_defocus=PLANES,
        frame_group=np.repeat(np.arange(4), 3),
    )


def _rms(x) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, float) ** 2)))


def _subtract(image, template, table, depth=None):
    return core_subtract_particles(
        image=torch.from_numpy(np.asarray(image, np.float32)),
        template=template,
        particles=table,
        preprocessing_filters=PreprocessingFilters(),
        footprint_radii=(12.0, 15.0),
        depth=depth,
    )


class TestGeometry:
    """Displacements, as RIPPLE makes the sums with."""

    def test_displacement_matches_closed_form(self, tmp_path):
        depth = _depth(tmp_path)
        got = depth.displacement(PLANES)
        for d, u in zip(PLANES, got, strict=True):
            assert np.allclose(u / PIXEL, _moved(d), atol=2e-3)
        assert np.abs(got).max() > 3  # the test moves particles by several pixels

    def test_planes_from_another_run_are_refused(self, tmp_path):
        depth = _depth(tmp_path)
        largest = np.array([np.linalg.norm(_moved(d), axis=1).max() for d in PLANES])
        depth.check_planes(largest)
        with pytest.raises(ValueError, match="same run"):
            depth.check_planes(1.5 * largest)

    def test_other_exposures_are_refused(self, tmp_path):
        depth = _depth(tmp_path)
        depth.shares.exposure_end[-1] += 5
        with pytest.raises(ValueError, match="outside the depth motion's"):
            DepthSums(depth.motion, depth.shares, PIXEL)

    def test_groups_must_be_whole_frames(self, tmp_path):
        shares = _depth(tmp_path).shares
        assert assign_frames(shares, EDGES[:-1:3], EDGES[3::3]).tolist() == (
            np.repeat(np.arange(4), 3).tolist()
        )
        with pytest.raises(ValueError, match="whole numbers"):
            assign_frames(shares, EDGES[:-1:3] + 0.5, EDGES[3::3] + 0.5)
        with pytest.raises(ValueError, match="whole numbers"):  # frames left out
            assign_frames(shares, EDGES[:-4:3], EDGES[3:-1:3])

    def test_other_json_is_refused(self, tmp_path):
        (tmp_path / "x.json").write_text("{}")
        with pytest.raises(ValueError, match="not a RIPPLE depth motion"):
            DepthMotion.from_json(tmp_path / "x.json")

    def test_shares_must_add_up_to_one(self, tmp_path):
        _write_shares(tmp_path / "s.csv")
        pd.read_csv(tmp_path / "s.csv").iloc[:-3].to_csv(tmp_path / "s.csv", index=0)
        with pytest.raises(ValueError, match="add up to 1"):
            FrameShares.from_csv(tmp_path / "s.csv")


class TestModels:
    """Particles as the planes and groups show them, with known amplitudes."""

    def _place(self, depth, models):
        planes, groups = place_in_depth_sums(
            models, CENTRES, TRUTH, REFERENCE + DEPTHS, depth, SHAPE, batch_size=2
        )
        return planes.numpy(), groups.numpy()

    def test_nothing_is_left_in_any_plane_or_group(self, tmp_path):
        _, _, models = _particles()
        sums = _sums(models)
        planes, groups = self._place(_depth(tmp_path), models)
        for got, made in ((planes, sums["planes"]), (groups, sums["groups"])):
            for g, m in zip(got, made, strict=True):
                assert _rms(m - g) < 0.01 * _rms(sums["ordinary"])

    def test_mean_position_leaves_a_residual_in_other_planes(self):
        _, _, models = _particles()
        sums = _sums(models)
        still = place_models(models, CENTRES, TRUTH, SHAPE).numpy()
        y, x = CENTRES[3]  # on its own, and its depth is the last plane's
        box = np.s_[y - 24 : y + 24, x - 24 : x + 24]
        left = [_rms((p - still)[box]) / _rms(still[box]) for p in sums["planes"]]
        assert left[4] < 0.01
        assert left[2] > 0.2 and left[0] > left[2]

    def test_opposite_motion_does_not_fit(self, tmp_path):
        _, _, models = _particles()
        sums = _sums(models)
        planes, groups = self._place(_depth(tmp_path, -1.0), models)
        assert _rms(sums["planes"][0] - planes[0]) > 0.3 * _rms(sums["ordinary"])
        assert _rms(sums["groups"][0] - groups[0]) > 0.3 * _rms(groups[0])


class TestCore:
    """The fit with the motion in the model."""

    def test_amplitudes_and_every_sum(self, tmp_path):
        template, table, models = _particles()
        noisy, clean = _sums(models, noise=2.0), _sums(models)
        result = _subtract(noisy["ordinary"], template, table, _depth(tmp_path))
        z = (result.amplitudes - TRUTH) / result.standard_errors
        assert np.all(np.abs(z) < 4)
        assert np.all(np.abs(result.signal_after) < 4)
        for got, name in (
            (result.model, "ordinary"),
            (result.plane_models, "planes"),
            (result.group_models, "groups"),
        ):
            assert _rms(got.numpy() - clean[name]) < 0.1 * _rms(clean[name])
        # without the motion the same fit is too weak: the blur is not in its model
        still = _subtract(noisy["ordinary"], template, table)
        assert np.all(still.amplitudes < result.amplitudes)
        assert np.mean(still.amplitudes / TRUTH) < 0.95

    def test_groups_add_up_to_the_ordinary_model(self, tmp_path):
        template, table, models = _particles()
        image = _sums(models, noise=2.0)["ordinary"]
        result = _subtract(image, template, table, _depth(tmp_path))
        total = result.group_models.sum(0)
        assert _rms(total - result.model) < 1e-5 * _rms(result.model)

    def test_no_motion_is_the_ordinary_subtraction(self, tmp_path):
        template, table, models = _particles()
        image = _sums(models, factor=0.0, noise=2.0)["ordinary"]
        plain = _subtract(image, template, table)
        still = _subtract(image, template, table, _depth(tmp_path, 0.0))
        assert plain.plane_models is None and plain.group_models is None
        assert np.allclose(still.amplitudes, plain.amplitudes, rtol=1e-4)
        assert _rms(still.model - plain.model) < 1e-4 * _rms(plain.model)
        for plane in still.plane_models:
            assert _rms(plane - plain.model) < 1e-4 * _rms(plain.model)


@pytest.fixture
def run(tmp_path):
    """A micrograph with its depth sums on disk, and the manager's options."""
    template, table, models = _particles()
    sums = _sums(models, noise=2.0)

    def write(name, data):
        with mrcfile.new(tmp_path / name) as mrc:
            mrc.set_data(np.asarray(data, np.float32))
            mrc.voxel_size = PIXEL

    write("template.mrc", template)
    write("mic.mrc", sums["ordinary"])
    write("mic_groups.mrc", sums["groups"])
    offsets = PLANES - REFERENCE
    files = [f"mic_depth_dz{o:+05.0f}.mrc" for o in offsets]
    for file, plane in zip(files, sums["planes"], strict=True):
        write(file, plane)
    largest = [np.linalg.norm(_moved(d), axis=1).max() for d in PLANES]
    pd.DataFrame(
        {
            "file": files,
            "defocus": PLANES,
            "defocus_offset": offsets,
            "largest_displacement": largest,
        }
    ).to_csv(tmp_path / "mic_depth_planes.csv", index=False)
    pd.DataFrame(
        {
            "exposure_start": [EDGES[g.start] for g in GROUPS],
            "exposure_end": [EDGES[g.stop] for g in GROUPS],
            "weight": 0.25,
        }
    ).to_csv(tmp_path / "mic_groups_groups.csv", index=False)
    _write_shares(tmp_path / "mic_depth_shares.csv")
    shutil.copy(tmp_path / "mic_depth_shares.csv", tmp_path / "mic_groups_shares.csv")
    _write_motion(tmp_path / "mic_depth_motion.json")
    (tmp_path / "results").mkdir()
    table["micrograph_path"] = str(tmp_path / "mic.mrc")
    table.to_csv(tmp_path / "results" / "mic_results.csv", index=False)
    options = {
        "input_config": {
            "template_path": str(tmp_path / "template.mrc"),
            "template_box_size": [BOX, BOX],
            "results_directory": str(tmp_path / "results"),
        },
        "output_config": {"output_directory": str(tmp_path / "out")},
        "computational_config": {"gpu_ids": "cpu"},
        "signal_subtract_config": {
            "footprint_inner_radius": 12,
            "footprint_outer_radius": 15,
        },
        "depth_sums": [
            {
                "micrograph_path": str(tmp_path / "mic.mrc"),
                "depth_motion_path": str(tmp_path / "mic_depth_motion.json"),
                "planes_path": str(tmp_path / "mic_depth_planes.csv"),
                "groups_path": str(tmp_path / "mic_groups.mrc"),
            }
        ],
    }
    return tmp_path, options


class TestManager:
    """Files in, the same files out, subtracted."""

    def test_outputs_have_the_input_layout(self, run):
        tmp_path, options = run
        out = tmp_path / "out"
        summary = SignalSubtractManager(**options).subtract_all()["mic_results.csv"]
        assert summary["planes_path"] == str(out / "mic_depth_subtracted_planes.csv")
        assert summary["groups_path"] == str(out / "mic_groups_subtracted.mrc")

        before = pd.read_csv(tmp_path / "mic_depth_planes.csv")
        after = pd.read_csv(out / "mic_depth_subtracted_planes.csv")
        assert after.drop(columns="file").equals(before.drop(columns="file"))
        assert after["file"].tolist() == [
            f.replace("mic_depth_dz", "mic_depth_subtracted_dz") for f in before["file"]
        ]
        for name in ("mic_depth", "mic_groups"):
            copied = (out / f"{name}_subtracted_shares.csv").read_bytes()
            assert copied == (tmp_path / f"{name}_shares.csv").read_bytes()
        copied = (out / "mic_groups_subtracted_groups.csv").read_bytes()
        assert copied == (tmp_path / "mic_groups_groups.csv").read_bytes()

        clean = _sums(_particles()[2])
        signal = _rms(clean["ordinary"])
        for i, (old, new) in enumerate(zip(before["file"], after["file"], strict=True)):
            with mrcfile.open(out / new) as mrc:
                removed = mrcfile.read(tmp_path / old) - mrc.data
                assert mrc.voxel_size.x == pytest.approx(PIXEL)
            assert _rms(removed - clean["planes"][i]) < 0.1 * signal
        with mrcfile.open(out / "mic_groups_subtracted.mrc") as mrc:
            groups = mrc.data.copy()
            assert mrc.voxel_size.x == pytest.approx(PIXEL)
        assert groups.shape == (len(GROUPS), *SHAPE)
        ordinary = mrcfile.read(out / "mic_subtracted.mrc")
        assert np.allclose(groups.sum(0), ordinary, atol=1e-4 * ordinary.std())

        # a second run reads its own output layout
        config = DepthSumsConfig(
            micrograph_path="mic.mrc",
            depth_motion_path=str(tmp_path / "mic_depth_motion.json"),
            planes_path=summary["planes_path"],
            groups_path=summary["groups_path"],
        )
        from picasso.utils.depth_sums_io import DepthSumsFiles

        assert DepthSumsFiles.load(config, SHAPE, 100.0).depth.n_groups == len(GROUPS)

    def test_existing_files_are_kept(self, run):
        tmp_path, options = run
        (tmp_path / "out").mkdir()
        kept = tmp_path / "out" / "mic_depth_subtracted_dz+0200.mrc"
        kept.write_text("")
        options["output_config"]["allow_file_overwrite"] = False
        with pytest.raises(ValueError, match="exists"):
            SignalSubtractManager(**options).subtract_all()

    def test_files_of_different_sums_are_refused(self, run):
        tmp_path, options = run
        table = pd.read_csv(tmp_path / "mic_groups_shares.csv")
        table.iloc[[0, 1], 2:] = table.iloc[[1, 0], 2:].to_numpy()
        table.to_csv(tmp_path / "mic_groups_shares.csv", index=False)
        with pytest.raises(ValueError, match="different frames"):
            SignalSubtractManager(**options).subtract_all()

    def test_every_micrograph_needs_an_entry(self, run):
        _, options = run
        options["depth_sums"][0]["micrograph_path"] = "other.mrc"
        with pytest.raises(ValueError, match="no entry"):
            SignalSubtractManager(**options).subtract_all()

    def test_outputs_must_not_collide(self, run):
        _, options = run
        entry = options["depth_sums"][0]
        options["depth_sums"] = [entry, {**entry, "micrograph_path": "b.mrc"}]
        with pytest.raises(ValueError, match="different names"):
            SignalSubtractManager(**options)
        options["depth_sums"] = [entry, entry]
        with pytest.raises(ValueError, match="two entries"):
            SignalSubtractManager(**options)

    def test_an_entry_needs_sums(self):
        with pytest.raises(ValueError, match="planes_path, groups_path"):
            DepthSumsConfig(micrograph_path="a", depth_motion_path="b")
        with pytest.raises(ValueError, match=r"_planes\.csv"):
            DepthSumsConfig(micrograph_path="a", depth_motion_path="b", planes_path="c")

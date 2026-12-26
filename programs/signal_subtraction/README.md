# Signal subtraction

`run_signal_subtract.py` removes fitted particles from their micrographs so the
subtracted images can be searched for other targets: for example, subtract the
60S large ribosomal subunit and then search for the 40S small subunit, or other
cytoplasmic targets the 60S covers.

## What it does

For every results table (one micrograph each):

1. **Deduplicate.** Particles within `deduplicate_radius` pixels (default 10, the
   usual peak-calling radius) of a higher-scoring particle are dropped. Duplicate
   picks make the joint fit ill-conditioned; their amplitudes split arbitrarily
   (e.g. -2.8 and +4.1 for one 60S).
2. **Render.** Each particle is rendered with the model CTF refinement scores:
   - the template's central slice at the refined pose;
   - the magnification matrix, applied to the slice and to the CTF grid;
   - contrast flip with DC zeroed;
   - the CTF (absolute defocus, astigmatism, odd and even Zernikes, B-factor);
   - inverse transform.
   The whitening filter is left out, so the models are in image units up to one
   amplitude. The model is multiplied by a soft circular footprint (full inside
   the inner radius, cosine taper to zero at the outer radius).
3. **Fit.** The amplitudes solve one least-squares problem in the whitened
   micrograph, jointly over all particles of the micrograph:
   minimise `|| W (I - sum_j a_j D M_j) ||^2`.
   - The Gram matrix includes the overlap between neighbouring particles, so two
     particles stacked in projection each get their share instead of both claiming
     the overlap.
   - The models are whitened in boxes padded to twice the template box, so the
     whitening kernel does not wrap.
   - `amplitude_mode: global` fits one amplitude per micrograph instead.
4. **Subtract.** The scaled models are subtracted in raw image units.

## Inputs and outputs

Input: the `*_ctf-refine.csv` tables CTF refinement writes, or any results tables
with refined poses and CTF columns, plus the template they were refined against.
`mag_matrix` (`[a,b,c,d]`) and `odd_zernikes` / `even_zernikes` (JSON) columns are
used when present. See `signal_subtract_example_config.yaml`.

Outputs, in `output_directory`:

| file | content |
|---|---|
| `<micrograph>_subtracted.mrc` | micrograph minus the fitted models (same voxel size) |
| `<micrograph>_subtracted_model.mrc` | the subtracted model (`write_model`) |
| `<table>_subtracted.csv` | the table plus `subtract_kept`, `subtract_amplitude`, `subtract_amplitude_se`, `subtract_signal_before`, `subtract_signal_after`, `subtracted_micrograph_path` |
| `signal_subtract_summary.json` | per micrograph: particles fitted, duplicates dropped, amplitude median and spread, negative amplitudes, median own signal before and after |

`subtract_signal_before` / `_after` is each particle's matched-filter signal at
its own pose, in units of the whitened image's standard deviation. "After" uses
the subtracted micrograph re-whitened by its own power spectrum, as a later search
would whiten it. After a good subtraction it is about zero.

## Sums for a depth-dependent search

A specimen that tilts under the beam moves its particles by an amount that depends on
their depth. RIPPLE measures that motion (`estimate_depth_motion`), and its resum program
writes sums a search can use it with: one per defocus plane, each with the frames moved
back for that depth, and the ordinary dose-weighted sum split into groups of frames.

Subtracting a particle at its mean position is not enough there. The planes of other
depths move the frames differently, so the particle reappears in them. With `depth_sums`
set, each particle is subtracted where every frame shows it. In frame `f`, a particle at
defocus `z` is at `p + u_f(z)`. With `M(k)` its model and `a_f(k)` the frame's share of
the sum, it is subtracted as:

| sum | particle |
|---|---|
| ordinary sum | `M(k) sum_f a_f(k) exp(-2 pi i k.u_f(z))` |
| group `g` of frames | `M(k) sum_{f in g} a_f(k) exp(-2 pi i k.u_f(z))` |
| plane at defocus `d` | `M(k) sum_f a_f(k) exp(2 pi i k.(u_f(d) - u_f(z)))` |

The displacements are the ones RIPPLE made the planes with: its splines at each summed
frame's mid exposure, centred under the frames' shares of the 10-3.5 Å band.

**Amplitudes** are fitted once, on the ordinary sum, with the motion's blur in the model
(first row), and the same amplitudes are used for every plane and group. A fit without
the blur gives amplitudes that are too small, the more so the further a particle is from
the depth that moves least.

One entry per micrograph (every results table needs one):

```yaml
depth_sums:
  - micrograph_path: /path/to/movie_1.mrc             # as in the results table
    depth_motion_path: /path/to/movie_1_depth_motion.json
    planes_path: /path/to/movie_1_depth_planes.csv    # planes_path, groups_path or both
    groups_path: /path/to/movie_1_groups.mrc
```

| input, next to each other | output, in `output_directory` |
|---|---|
| `<name>_planes.csv`, `<name>_dz+0200.mrc`, ... | `<name>_subtracted_planes.csv`, `<name>_subtracted_dz+0200.mrc`, ... |
| `<name>.mrc` (the group stack), `<name>_groups.csv` | `<name>_subtracted.mrc`, `<name>_subtracted_groups.csv` |
| `<name>_shares.csv` | `<name>_subtracted_shares.csv` (a copy) |

The tables keep their columns; only the file names in `_planes.csv` change. A search
reads the subtracted sums exactly as it reads the originals. The subtracted groups add up
to `<micrograph>_subtracted.mrc`, which here has the blurred models subtracted. Names must
differ between micrographs, since all outputs go to one directory. Without `depth_sums`
nothing changes.

The program stops if the files do not belong together: frames outside the exposure the
motion was fitted on, planes whose recorded `largest_displacement` it cannot reproduce,
groups that are not whole frames, or two different tables of shares.

What to know before using it:

- The table's micrograph must be the ordinary sum of the same frames with the same
  weights, and its particles need their own defocus, on the same absolute scale as in
  the depth motion estimate.
- `a_f(k)` is the frame's share of the particle's signal if the frame weights match the
  radiation damage. If they do not, single groups are over- or under-subtracted a little.
- Particles are binned by defocus (`depth_bin`, default 100 Å), and each bin moves with
  its particles' mean defocus. Smaller bins take longer.
- The change of the template's size with exposure, which RIPPLE can also fit, is not
  applied to the subtracted models.
- RIPPLE moves whole frames, so in a plane the image wraps around within
  `largest_displacement` of its edges. The models do not.

## Choices

- **`ctf_b_factor`.** The default (`null`) uses the tables' `ctf_B_factor`, the
  envelope CTF refinement fitted with. A single amplitude per particle cannot
  correct a template whose radial envelope differs from the data, so some signal
  is left at the resolutions where the template is too weak, and some
  over-subtracted where it is too strong.
- **Footprint.** The default radii are 0.375 and 0.46 of the template box (192 /
  236 px for a 512 box). They should cover the particle with margin.
- **Memory.** All models of a micrograph are held at once; padded whitened models
  take `4 * (2 * box)^2` bytes each (4 MB for a 512 box).

## Validation (xe30kv yeast lamellae, 60S)

The 60S of xenon_279 (310 rows, 277 after deduplication) were fitted with PICASSO's
refined optics and compared with an independent implementation of the same fit.
That analysis subtracted the 60S on 12 micrographs and searched the 40S in the
subtracted sums: about 30 % more constrained 40S at the same false-positive cuts,
with the null unchanged.

| | independent analysis | this program (B 0) | this program (table B 60) |
|---|---|---|---|
| particles fitted / duplicates dropped | 277 / 33 | 277 / 33 | 277 / 33 |
| negative amplitudes | 0 | 0 | 0 |
| amplitude sd / median (SE / median 0.07) | 0.176 | 0.176 | 0.165 |
| 60S own signal before → after | 14.0 → 0.02 | 14.2 → 0.01 | 13.3 → -0.04 |
| power left, 12–20 / 20–40 Å | 0.953 / 0.934 | 0.951 / 0.933 | 0.953 / 0.935 |
| model correlation with the analysis | 1 | 0.989 | 0.962 |

The remaining difference at B 0 comes from the conventions: this program uses
CTF refinement's model, which also transforms the CTF grid by the magnification
matrix. Runtime is about 11 s per micrograph on CPU.

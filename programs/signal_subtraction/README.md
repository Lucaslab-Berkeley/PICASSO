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

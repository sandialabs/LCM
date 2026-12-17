# LCM cap-plasticity calibration (MatCal + Dakota)

Fit the LCM (Albany) `CapModel` to a measured **stress-strain** or
**load-displacement** curve, using
[MatCal](https://github.com/sandialabs/matcal) and
[Dakota](https://github.com/snl-dakota/dakota).

MatCal renders a templated `materials.yaml`, runs `Albany` on an internally
generated single element with every degree of freedom prescribed (so the finite
element problem *is* a material point), reads the resulting curve back, and
compares it to yours. Dakota adjusts the cap parameters and repeats until the
two curves agree. One parameter set can be constrained against several load
paths at once, which is how the shear-surface and cap-surface parameters become
separately identifiable.

**New here? Read [`SETUP.md`](SETUP.md) first** and work through it to the end.
It installs everything and finishes with a calibration that recovers a known
answer. This document assumes that is done.

---

## Contents

- [Every session starts like this](#every-session-starts-like-this)
- [Quick start](#quick-start)
- [Calibrating against your own data](#calibrating-against-your-own-data)
- [Kinematics](#kinematics)
- [Triaxial compression: the `txc` path](#triaxial-compression-the-txc-path)
- [Units](#units)
- [Reference](#reference)
- [Layout](#layout)
- [Platforms](#platforms)
- [Notes and gotchas](#notes-and-gotchas)
- [Verification status](#verification-status)

---

## Every session starts like this

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate matcal
cd ~/LCM/LCM/tools/calibration/harness
```

If anything misbehaves later, come back and run this first. It reports on
everything the harness needs and runs no simulations:

```bash
python calibrate.py check
```

---

## Quick start

Three commands, about a minute. This manufactures a curve from known
parameters and then recovers one of them, which confirms the whole chain works:

```bash
python calibrate.py check
python calibrate.py make-reference --load-path confined
python calibrate.py calibrate --load-path confined --param R:20:35:22
```

The last command must end with:

```
BEST: R: 28.0

***** X-CONVERGENCE *****
```

`R = 28` is what the reference was generated at. The `:22` on the end of
`R:20:35:22` starts the search away from it, so the run has something to
recover. Leaving it off starts the search already at the answer, which
converges instantly and demonstrates nothing.

---

## Calibrating against your own data

This is what the harness is for. Five decisions, then one command.

### 1. Put your curve in a CSV

One header row naming the columns, then two columns of numbers:

```
Axial Strain,Axial Stress
0.0,0.0
-0.002,-15600000.0
-0.004,-31200000.0
```

Blank lines and lines starting with `#` are ignored. The column names can be
anything; you tell the harness which to use in step 5.

Two things about the numbers matter, and both are common mistakes:

- **Base SI.** Strain dimensionless (not percent), stress in Pa, displacement
  in m, force in N. See [Units](#units).
- **Compression is negative.** These are compression load paths, and the
  simulation reports compressive stress and strain as negative. A
  compression-positive curve will not be matched.

The harness warns on standard input if your data looks like it has either
problem, but it cannot be certain, so it warns rather than stopping.

### 2. Choose the curve type

| `--curve` | Independent | Dependent | Units |
|-----------|-------------|-----------|-------|
| `true-stress-strain` (default) | logarithmic strain `ln(1 + u/L0)` | Cauchy (true) stress | -, Pa |
| `eng-stress-strain` | engineering strain `u/L0` | engineering stress `force/A0` | -, Pa |
| `load-displacement` | face displacement | face reaction force | m, N |
| `dev-stress-strain` | engineering strain `u/L0` | deviatoric Cauchy stress `sigma_1 - sigma_3` | -, Pa |
| `volumetric-strain` | engineering axial strain | volumetric strain, dilation positive | -, - |
| `dev-stress-volumetric` | engineering axial strain | **both** the deviatoric stress and the volumetric strain, one objective each | -, Pa, - |
| `time-stress` | LOCA continuation parameter | Cauchy stress | -, Pa |

Pick whichever your instrument actually recorded, and read
[Kinematics](#kinematics) before choosing: under finite deformation these are
genuinely different curves, differing by up to 7 per cent at the strain levels
these decks reach. `load-displacement` is the safest when you are unsure,
because displacement and force mean the same thing under both formulations.

`true-stress-strain` is the default because it is the pair the
finite-deformation kernel actually works in. If your laboratory reports
engineering stress and strain, as most do, either pass
`--curve eng-stress-strain` every run or change the default once: see
[Changing the defaults](#changing-the-defaults).

### 3. Choose the load path

| `--load-path` | Loading | Constrains |
|---------------|---------|------------|
| `hydrostatic` | equal compression on all three axes | the cap: `R`, `W`, `D1`, `kappa0`, `calpha` |
| `confined` | 1D (oedometric) compression, lateral strains held at zero | shear and cap together |
| `triaxial` | three unequal compressive strains | shear and non-associative terms: `A`, `C`, `theta`, `psi`, `L`, `phi`, `Q` |
| `txc` | consolidate to a confining pressure, then shear at constant pressure | the same, and this is the one that takes measured data |

The first three prescribe every strain component and are the verification
paths, taken from `tests/LCM/CapModelPlasticity3D`. `txc` is the laboratory
test: see [Triaxial compression](#triaxial-compression-the-txc-path) before
using it.

`--load-path` is repeatable. Each one you give becomes a separate comparison
that the *same* parameter set has to satisfy, which is the whole point: cap
parameters are material constants, so one set must fit every path at once.

### 4. Choose which parameters to fit

`--param NAME:LO:HI[:INIT]`, repeatable. `LO` and `HI` bound the search, `INIT`
is where it starts (defaulting to the Salem limestone value in the table
[below](#cap-parameters)). Bounds are in base SI: `A:5e8:8e8`, not `A:500:800`.

Fit few parameters at a time. Every parameter you add costs Albany runs and
makes it easier for the optimizer to find a curve that matches for the wrong
reasons. Anything you do not name keeps its default; override a default without
fitting it using `--set NAME=VALUE`.

### 5. Run it

```bash
python calibrate.py calibrate --load-path confined --curve eng-stress-strain --data "confined:/path/to/oedometer.csv:Axial Strain:Axial Stress" --param A:3e8:9e8
```

The `--data` argument is `LOADPATH:CSV:XCOL:YCOL`. The last two name the
columns of *your* file holding the independent and dependent quantities. Drop
them if your file already uses the harness's own names (`strain_xx`,
`stress_xx`, `displacement_x`, `force_x`). Give one `--data` per load path.
Wrap the whole argument in double quotes, as above, whenever a column name
contains a space.

The run prints which file it read and what it compared, then Dakota's progress,
then:

```
BEST: A: 681275829.17

***** RELATIVE FUNCTION CONVERGENCE *****
```

### Reading the result

- **A convergence message** ending in `CONVERGENCE` means Dakota stopped on
  purpose. `X-CONVERGENCE` and `ABSOLUTE FUNCTION CONVERGENCE` are the clean
  ones.
- **`SINGULAR CONVERGENCE`, or a result sitting exactly at its starting value,**
  means the objective did not respond to the parameter. Either the data is in
  the wrong units or sign (check the warnings), or that parameter is not
  identifiable from that load path (see the table in step 3).
- **A result pinned to `LO` or `HI`** means the true value is probably outside
  your bounds, or the data is off by a factor of `1e6` because it is in MPa.

Everything MatCal and Dakota wrote is left in `examples/calibration_run/`,
including one working directory per evaluation, so you can look at any
individual Albany run.

---

## Kinematics

**The harness runs the finite-deformation cap model by default.** The materials
file's `Finite Deformation` flag is templated, `--small-strain` flips it for one
run, and `DEFAULT_FINITE_DEFORMATION` in `site_matcal/lcm_model.py` flips it
permanently (see [Changing the defaults](#changing-the-defaults)).

The two kernels are not two discretizations of the same thing:

| | `--finite-deformation` (default) | `--small-strain` |
|---|---|---|
| Kinematics | multiplicative, `be = F Cp^-1 F^T` | additive |
| Integrated in | logarithmic elastic strain, Kirchhoff stress | infinitesimal strain |
| Consumes | `F`, `J`, `Fp` | `Strain` |
| Writes a strain field | **no** | yes (`Strain_i_j`) |
| Reports | Cauchy stress (converted by `1/J`) | Cauchy stress |

The same verified integrator runs in both; only the kinematics wrap around it.

Two consequences matter in practice.

**The model writes no strain field under finite deformation.** The harness
therefore reconstructs strain from the nodal displacement of the loaded face,
`u/L0` and `ln(1 + u/L0)`. That is exact here, because a single element with
every degree of freedom prescribed deforms homogeneously, and it means every
curve is available under both formulations.

**The strain and stress measures separate.** At the strains these decks reach,
logarithmic strain differs from engineering strain by 1.0 per cent at 2 per
cent nominal and 2.0 per cent at 4 per cent. Engineering stress `force/A0`
differs from Cauchy stress by the area change of the loaded face: nothing at
all on the confined path, whose lateral strains are held at zero so its area is
preserved, but a factor of `0.98^2 = 0.9604` on the hydrostatic path. Under
`--small-strain` all of this collapses and the measures coincide.

The response itself moves by more than any of that:

| Load path | peak Cauchy stress, small strain | finite deformation | difference |
|-----------|----------------------------------|--------------------|------------|
| confined | `3.106368e+08` Pa | `3.270823e+08` Pa | +5.3% |
| hydrostatic | `3.094229e+08` Pa | `3.313530e+08` Pa | +7.1% |
| triaxial | `3.085363e+08` Pa | `3.250095e+08` Pa | +5.3% |

### The Salem limestone defaults are small-strain values

The `SALEM_LIMESTONE` constants come from Sun, Chen and Ostien (2014), who
identified them under a small-strain formulation. They remain a sound **starting
point** under finite deformation, and that is how the harness uses them: as
`--param` defaults for `INIT`. They are not the finite-deformation answer to the
same data.

How much that matters is measurable. Generating the reference under
`--small-strain` and then fitting it with the finite-deformation model, starting
from the Salem values themselves, moves them:

| Parameter | Salem (small strain) | refit under finite deformation | shift |
|-----------|----------------------|-------------------------------|-------|
| `R` | `28.0` | `27.731329063` | -1.0% |
| `W` | `0.08` | `0.090377625831` | +13.0% |

So `R` is nearly formulation-independent and `W` is not. Do not quote a
published small-strain parameter set as a finite-deformation result, and do not
treat agreement with one as a validation.

Note that a **round trip is self-consistent either way**: `make-reference`
generates its reference with the same flag the subsequent `calibrate` uses, so
the recovery tests below return the exact input parameters under both
formulations. That checks the machinery, not the physics.

## Triaxial compression: the `txc` path

The other three paths prescribe all 24 degrees of freedom of the element, so
the finite element problem is a material point with no solve in it. `txc` is
the test a triaxial cell actually runs, and it is different in kind: only the
axial direction is prescribed. The two lateral faces carry a constant normal
traction and their displacement is **predicted**. That is what lets the path
see dilatancy, because the specimen is free to change volume against the
confinement, and it is why this is the path that takes measured triaxial data.

### What the deck does

One continuation run, two stages:

| `Time` | stage | axial face | lateral faces |
|--------|-------|-----------|---------------|
| `0` to `preload_fraction` | consolidation | displaced to `-Pc(1-2nu)/E` | traction ramps `0` to `-Pc` |
| `preload_fraction` to `1` | shear | displaced by `axial_strain` further | traction held at `-Pc` |

The consolidation stage is exact, and not by luck: under lateral tractions
`-Pc`, prescribing the axial strain at the elastic hydrostatic value returns an
axial stress of exactly `-Pc`, so the state at the end of the stage is
hydrostatic. Measured: the residual deviator is `5.4e-4` of `Pc` under finite
deformation and `9e-15` of it under small strain. It is exact only while the
response to `Pc` is elastic, which holds whenever `Pc` is inside the initial
cap, `3 Pc < |kappa0|`.

The elastic hydrostatic strain is computed **in the deck**, from
`elastic_modulus` and `poissons_ratio`, and rendered on every evaluation. So it
tracks those two if you calibrate them rather than going stale.

The reader then trims the consolidation stage off the curve it returns and
refers displacement, strain and the reference area to the consolidated state.
The curve you compare against therefore starts at zero strain under a
hydrostatic stress, which is exactly where a laboratory starts measuring.

### Three decisions it adds

```bash
python calibrate.py calibrate --load-path txc --curve dev-stress-strain \
    --defaults permafrost \
    --set confining_pressure=1.0e6 --set axial_strain=-0.20 \
    --data "txc:/path/to/test.csv:Axial Strain:q" --param A:1.5e6:2.5e6
```

- **`--set confining_pressure`** (Pa, a positive magnitude) is the cell
  pressure. One per curve.
- **`--set axial_strain`** (negative) is how far the shear stage goes. Make it
  reach past the end of your data: MatCal interpolates the model onto the
  data's abscissa, and a model curve that stops short leaves the far end
  unconstrained.
- **`--curve dev-stress-strain`** compares `q = sigma_1 - sigma_3` against
  engineering axial strain, which is what a triaxial laboratory reports. The
  confining pressure cancels out of the difference, so the data file needs only
  the two columns the laboratory already has. Negative in compression, like
  everything else here.

### Use the permafrost defaults, not Salem

`--defaults permafrost` is not a convenience on this path, it is close to a
requirement. Salem limestone has its cap at `kappa0 = -8.05e6` Pa and an
unconfined deviatoric strength of `3.5e7` Pa, so **every** triaxial test of it
at a confinement inside its own cap is cap-dominated rather than a test of the
shear envelope. Worse, its strength comes from `A - C = 1.4e7` Pa, a difference
of two numbers near `6.8e8`: a 4 per cent change in `A` alone swings `A - C`
through zero. Fitting `A` on `txc` with the Salem set and any honest bounds
gives a response that is not even monotonic in `A` (peak `q` measured at
`-49.8`, `-19.5`, `-24.1`, `-17.9`, `-46.8` MPa for `A` from `6.4e8` to
`6.892e8`). That is the parameter set, not the deck. With
`--defaults permafrost` the same sweep is a straight line.

### What it costs in fidelity

Three things are worth knowing before quoting a number from this path.

- **The confining pressure is a dead load unless you pass `--follower`.**
  Albany's `P` condition acts on the *reference* normal, so what is held
  constant is the force on the undeformed face, not the Cauchy stress on the
  deformed one, and the lateral stress drifts as the specimen dilates: measured
  3.5 per cent at 2 per cent axial strain and 18.3 per cent by 28 per cent. The
  drift is in the direction that *hides* softening, so a softening parameter
  fitted without the correction comes out biased. `--follower` runs each
  evaluation twice (`harness/txc_twopass.py`), rewriting the lateral pressure
  with the measured area ratio in between; one iteration holds the Cauchy
  confining stress within 0.5 per cent. It is a stopgap for a follower-pressure
  condition in Albany, which would also serve the ACE wave-pressure path.
- **`force_y` and `force_z` are not reaction forces here,** because those faces
  are free. `stress_eng_y` and `stress_eng_z` are meaningless on this path.
  Everything axial is fine: the axial face is prescribed on every path.
- **The area convention for `q` is yours to match.** The model reports the true
  deviatoric Cauchy stress. A laboratory that applied its own area correction,
  or none, is reporting something else at large strain. Convert the data.

### Preparing digitized laboratory data

`harness/prepare_data.py` converts the Arctic team's digitized curves (Engauge
output with a metadata row in curly brackets) into files this path can read:

```bash
python prepare_data.py --out-dir data ~/test/calibration/Xu_Pc*_-6.csv
python prepare_data.py --out-dir data --max-strain 0.20 ~/test/calibration/Yang_*.csv
```

It writes the harness's own column names (`strain_eng_x`, `stress_dev_x`), so
`--data txc:data/Xu_Pc1e6_-6.csv` needs no column mapping, and it prints the
`--set confining_pressure=` and `--set axial_strain=` line each file needs,
read from the file's own metadata row.

Three conversions, each of which the data has needed:

- **Sign.** Detected from the axial strain column rather than assumed, and
  reported per file, because the files received so far are compression positive
  while the next batch is meant to be compression negative.
- **Zero offset.** Digitized curves start at up to `2.3e5` Pa at zero strain,
  from picking the curve off the axis. Removed.
- **Truncation.** `--max-strain 0.20` for the Yang curves, whose last points
  are Engauge extrapolating past the plotted data.

**The volumetric column is never flipped**, and this is the one thing to get
right by hand if you convert data yourself. It is plotted positive upward as
dilation in the source figures, and expansion positive already *is* compression
negative. Flipping it along with the other two inverts the dilatancy, and the
resulting fit looks perfectly reasonable.

The volumetric response is what reaches the flow rule at all. The axial curve
alone cannot: `phi` scales the plastic volume change, which leaves the
deviatoric stress-strain curve almost untouched, so a fit to `q` alone returns
whatever `phi` it started from. Of the non-associative group only `phi` is
pinned by one series of triaxial tests; `L` and `Q` need a wider range of
stress paths. `prepare_data.py` therefore writes the volumetric strain as a
third column, `strain_vol`, resampled onto the stress curve's strain grid, so
that `--curve dev-stress-volumetric` fits both at once. `--volumetric`
additionally writes the measurement on its own grid, for plotting only.

**Know what the volumetric column measures.** The harness's `strain_vol` is
`eps_a + 2 eps_r`, the sum of the engineering strains, which is what a
laboratory computes from axial and lateral gauges. A cell that measures the
specimen's volume directly, with a sensor in its oil circuit, reports `J - 1`
instead. The two differ at large strain: a specimen at constant volume at an
axial strain of -0.15 has `eps_a + 2 eps_r = +0.019`. Compared unconverted,
that difference reads as compaction, and the fit pulls the cap in to supply
it. `--volume-change` declares the column to be `J - 1` and converts it:

```bash
python prepare_data.py --out-dir data --volume-change Yang_b_*_-6*.csv
```

Lateral strains that a paper derives from such a measurement are `J - 1`
data too. The test is to pair the axial and lateral curves at equal stress: if
`eps_a + 2 eps_r` reproduces the reported volume strain to digitizing
accuracy, the lateral curve was computed from the volume, not measured.

### Measured records and hydrostatic histories

The Lee frozen-soil data (SAND2002-0524) are laboratory records rather than
digitized curves, and they include a hydrostatic test. `prepare_data.py`
recognizes both and handles them differently from the digitized format, whose
conversion is unchanged:

```bash
python prepare_data.py --out-dir data --toe-correct Lee-AFS-TA-01.csv Lee-AFS-TA-03.csv
python prepare_data.py --out-dir data --toe-correct --max-strain 0.0245 Lee-AFS-TA-02.csv
python prepare_data.py --out-dir data --max-pressure 1.0e8 Lee-AFS-HS-12.csv
```

- **Sign convention stated in the file.** A `SignConven` field
  (`CompressPos` or `CompressNeg`) applies to every column, the volumetric one
  included, and replaces both the detection and the rule that the volumetric
  column is never flipped. In the Lee files volume strain is compaction
  positive, so the Xu rule would invert their dilatancy.
- **Measured triaxial records**, recognized by an axial strain that goes back
  and forth, lose the rows before the zero of axial strain (in the Lee files
  they are not consolidation: they disagree with the hydrostatic test at the
  same pressure by up to a factor of 40), are smoothed by a moving average of
  `--window` rows (7), and are thinned to points where the strain has
  advanced and the strain or the stress has changed appreciably, which keeps
  the steep initial rise. `--toe-correct` moves the strain origin to where a
  least-squares line through the rise, between 5 and 30 percent of the peak
  stress, reaches zero stress, and re-zeroes the volumetric column there. For
  the three Lee tests the fitted slopes, `4.8e8`, `1.25e9` and `2.7e9` Pa,
  agree with the moduli in Table 6 of the report.
- **Hydrostatic records** (`TestType: HS`) become a history for the
  `hydrostatic` load path: `time, stress_xx, strain_vol` at knots uniform in
  time, including every reversal of the pressure, with `stress_xx = -P` and
  `strain_vol = J - 1` from the axial and radial strains. `--max-pressure`
  truncates it; the report attributes the change in the Lee test near `1e8`
  Pa to pressure melting of the ice.

Given such a file, the hydrostatic path prescribes that volume history on the
element, `J^(1/3) - 1` on every face with two steps per knot, and compares the
pressure at the same times:

```bash
python calibrate.py calibrate --load-path hydrostatic --curve time-stress \
    --defaults permafrost --data hydrostatic:data/Lee-AFS-HS-12.csv --param ...
```

Pressure against volumetric strain cannot be the comparison: with unloading
and reloading that curve doubles back on itself. Time as the abscissa is well
posed and still weighs the unloading branches, which carry the bulk modulus.
The deck's defaults reproduce the verification ramp exactly, so every other
use of the path is unchanged. One history per run: several hydrostatic tests
would need a deck per MatCal state.

### Fitting a confining-pressure series

Give `--data txc:...` once per curve. Each becomes a MatCal *state* of the one
model, all of them are run at every parameter set, and one objective is formed
over the lot, so a single parameter set has to fit the whole series:

```bash
python calibrate.py calibrate --load-path txc --curve dev-stress-volumetric \
    --defaults permafrost --set elastic_modulus=6.4e7 --softening --follower \
    --data txc:data/Xu_Pc3e5_-6.csv --data txc:data/Xu_Pc6e5_-6.csv \
    --data txc:data/Xu_Pc8e5_-6.csv --data txc:data/Xu_Pc1e6_-6.csv \
    --param A:2.0e5:2.5e6:1.13e6 --param theta:0.0:0.6:0.218 \
    --param phi:0.0:0.30:0.0856 \
    --param coherence_residual:0.05:0.95:0.30 --param failure_strain:1.0e-3:0.25:0.03 \
    --param failure_speed:0.2:20.0:2.0 --field-weight strain_vol=0.3 --core-limit 32
```

No `--set confining_pressure` here: each curve carries its own, read from the
`# harness-state:` line `prepare_data.py` wrote into it, and applied as a
per-state model constant that beats the deck default. The consolidation strain
is recomputed per state too, so each deck preloads to its own pressure. `--set`
still works and still applies to every state, which is what you want for a
material parameter you are holding fixed.

This is what separates `theta` from `A` honestly. A single curve samples the
failure envelope over the narrow range of `I1` that one test sweeps, so `A` and
`theta` trade off against each other; the series samples it at four pressures.

**Fit the softening together with the envelope, never after it.** Holding `A`,
`theta` and `phi` at values fitted without softening and then fitting the three
softening parameters alone returns almost no softening (a coherence residual of
0.90 with the failure strain at its bound). The envelope-only fit had to
compromise between the peaks and the tails and undershoots every peak by 11 to
17 per cent, so softening on top of it can only make the peaks worse and the
optimizer suppresses it. Fitted together, the objective drops by a factor of
7.6 and the envelope rises to meet the peaks. The check that this is right:
`theta` then lands at 0.2236 against 0.218 from a Mohr-Coulomb fit to the four
peaks alone, where the envelope-only fit had been dragged down to 0.2010. See
[Verification status](#verification-status) for the numbers.

### Fitting across temperatures: `--model permafrost`

`--model permafrost` renders `templates/permafrost/materials.yaml` in place of
`materials.yaml`. That template runs the `Permafrost` model with `Temperature
Dependence` on (see `src/LCM/models/Permafrost_Def.hpp` and the developers
guide). It is defined for the load paths that use `materials.yaml`
(`hydrostatic`, `confined`, `txc`).

Every Cap placeholder keeps its name. The elastic constants, `A`, `C`, `N`,
`calpha`, `kappa0`, `W` and `D1` become the frozen end member at the reference
undercooling. `D`, `theta`, `L`, `phi`, `R`, `Q`, `psi` and `D2` are shared by
both end members. The template adds these placeholders, which `--param` and
`--set` accept:

| Placeholder | Meaning | Default |
|---|---|---|
| `reference_undercooling` | T_f - T_ref of the frozen end member, K | 1.3 |
| `temperature_exponent` | m, exponent of g = (ΔT/ΔT_ref)^m on `A`, `C`, `N`, `calpha` | 0.467 |
| `modulus_temperature_exponent` | m_E, exponent of g_E on the frozen moduli | 0.587 |
| `thawed_elastic_modulus`, `thawed_poissons_ratio` | thawed elastic constants | 1.0e7 Pa, 0.3 |
| `thawed_A`, `thawed_C`, `thawed_N`, `thawed_calpha` | thawed cohesive group | 0 |
| `reference_porosity` | n_ref; no bulk porosity is given, so φ_ice = S | 0.3 |
| `undercooling` | T_f - T of the test, K (per test) | 1.3 |
| `ice_saturation` | S, ice volume per pore volume (per test) | 1.0 |

With the thawed cohesive group at 0, the cohesive group of a test is
S g(ΔT) times the frozen one. The crush parameters do not depend on S.

`undercooling` and `ice_saturation` describe the test, so a data file may carry
them on its `# harness-state:` line next to the confining pressure:

```
# harness-state: confining_pressure=1.0e6 axial_strain=-0.28 undercooling=10.3 ice_saturation=1.0
```

A series at several temperatures is then fitted with one parameter set, with
`temperature_exponent` and `modulus_temperature_exponent` free. At
`undercooling` = `reference_undercooling` and `ice_saturation` = 1 the model
reproduces `--model cap` on the `txc` path to a relative difference of 9e-7 in q
(sirius, 2026-12-16). The difference comes from the conversion of (E, ν) to (K, G).

---

## Units

Everything here is **base SI**, with magnitudes written in scientific notation
rather than as prefixed units: `2.2547e10` Pa, never `22547` MPa. That covers
the defaults, the templated materials files, `--param` bounds and initial
values, `--set` overrides, and both columns of any `--data` file.

| Quantity | Unit | Where |
|----------|------|-------|
| stress | Pa | `A` `C` `N` `kappa0` `calpha` `elastic_modulus`, `stress_*` columns |
| 1/stress | 1/Pa | `D` `L` `D1` |
| 1/stress^2 | 1/Pa^2 | `D2` |
| dimensionless | - | `poissons_ratio` `theta` `R` `W` `psi` `phi` `Q`, `strain_*` columns |
| force | N | `force_*` columns |
| length | m | `displacement_*` columns |

The cap model is unit-agnostic and needs only one consistent system, so this is
a convention rather than a constraint. It matches the ACE permafrost production
decks, which are already in Pa and scientific notation
(`tests/LCM/ACE/MiniErosionPermafrost/materials_mechanical_permafrost.yaml`:
`A: 2.0e+06`, `kappa0: -1.0e+07`, `D1: 1.0e-08`), so a parameter set calibrated
here drops into one without rescaling. The verification decks in
`tests/LCM/CapModelPlasticity3D` that these templates came from are in base SI
too. It does mean the values differ from the MPa table of Sun, Chen and Ostien
(2014) by the appropriate power of `1e6`.

A curve supplied in MPa is fit by stress-like parameters `1e6` too small.
**Convert the data, not the harness.**

---

## Reference

### Actions

| Command | What it does |
|---------|--------------|
| `python calibrate.py check` | Reports on the environment. Runs no simulations. Exits nonzero if anything fails. |
| `python calibrate.py make-reference` | Runs Albany once per load path at the default parameters and writes the resulting curve to `examples/<load_path>_reference.csv`. Use it to generate practice data. |
| `python calibrate.py calibrate` | Runs the Dakota study. |

### Options

| Option | Meaning |
|--------|---------|
| `--load-path NAME` | `hydrostatic`, `confined` or `triaxial`. Repeatable. Default `confined`. |
| `--curve [LOADPATH=]CURVE` | `true-stress-strain` (default), `eng-stress-strain`, `load-displacement`, `dev-stress-strain`, `volumetric-strain`, `dev-stress-volumetric` or `time-stress`. A bare name applies to every load path; `LOADPATH=CURVE` to one, so a joint run can use `--curve hydrostatic=time-stress --curve txc=dev-stress-strain`. Repeatable. |
| `--finite-deformation` / `--small-strain` | Kinematics. Finite deformation is the default; see [Kinematics](#kinematics). |
| `--param NAME:LO:HI[:INIT]` | Parameter to fit, base SI. Repeatable. |
| `--data LOADPATH:CSV[:XCOL:YCOL]` | Experimental data for one load path, base SI. Repeatable, including several times for one path: each curve then becomes a MatCal state and all are fitted with one parameter set. Defaults to `examples/<load_path>_reference.csv`. |
| `--set NAME=VALUE` | Override a cap parameter or a deck constant (`confining_pressure`, `axial_strain`, `preload_fraction`, `step_size`) without fitting it, base SI. Repeatable. |
| `--history-substeps N` | Steps per knot of a prescribed hydrostatic history. Default 2; see the note on step size below. |
| `--model cap\|permafrost` | Material model. `permafrost` adds the temperature dependence; see [Fitting across temperatures](#fitting-across-temperatures---model-permafrost). Default `cap`. |
| `--defaults salem\|permafrost` | Starting parameter set: where `--param` `INIT` and every un-fitted placeholder come from. Default `salem`. |
| `--softening` | Enable cohesion softening by bond breakage. The placeholders `coherence_residual`, `failure_strain`, `failure_speed` are inert without it. |
| `--follower` | Treat the `txc` confining pressure as a follower load, by running each evaluation twice. Costs one extra Albany run per evaluation. |
| `--field-weight FIELD=FACTOR` | Scale one dependent field's objective, for curves with several (`dev-stress-volumetric`). `strain_vol=0.3` is what the frozen-sand fits used. Repeatable. |
| `--study gradient\|scipy` | Dakota gradient study (default) or SciPy. |
| `--platform rigel\|sirius\|cee` | Force a platform. Default: detected from the hostname. |
| `--core-limit N` | Concurrent Albany evaluations. Default 4. |
| `--out-dir DIR` | Where references and run directories go. Default `../examples`. |

Bad input is rejected before any simulation runs: unknown parameter or load
path names, bounds that are not increasing, an `INIT` outside its bounds, a
data file whose columns do not match the chosen curve.

### Changing the defaults

Two choices are made for you, and both are stated on every run: the header line
of `calibrate` reads `curve=... kinematics=...`, and `make-reference` records
both in the line it prints and nothing else changes silently.

| Default | Value | Override for one run | Change permanently |
|---------|-------|----------------------|--------------------|
| Curve | `true-stress-strain` | `--curve eng-stress-strain` (or any other) | `DEFAULT_CURVE` in `site_matcal/load_paths.py` |
| Kinematics | finite deformation | `--small-strain` | `DEFAULT_FINITE_DEFORMATION` in `site_matcal/lcm_model.py` |
| Load path | `confined` | `--load-path NAME`, repeatable | - |
| Parameter set | Salem limestone | `--defaults permafrost` | `DEFAULT_SET` in `site_matcal/lcm_model.py` |
| Cores | 4 | `--core-limit N` | - |

Each permanent default is a single named constant, read by both the library and
the command line, so editing it is the whole change. For example, to make
engineering stress-strain the site default:

```python
DEFAULT_CURVE = "eng-stress-strain"    # site_matcal/load_paths.py
```

`--help` picks the change up automatically: whichever kinematics constant is
set gets the `(default)` label, and the `--curve` help text names the current
default. Nothing else needs editing, and no deck or template is touched.

Changing a default does **not** rewrite existing reference CSVs. Those carry
the column names of the curve they were generated with, so a stale one is
caught by the column check rather than silently misread; regenerate with
`make-reference`.

`--curve time-stress` compares the LOCA continuation parameter (which runs over
`[0, 1]` and is affine in applied displacement) against axial Cauchy stress. It
is kept for regression checks that want the abscissa the deck stepped on rather
than a measured one.

### Cap parameters

Every name below is a placeholder in the templated materials file and can be
given to `--param` or `--set`. Defaults are Salem limestone, Table 1 of Sun,
Chen and Ostien, *Acta Geotechnica* **9** (2014) 903-934, converted to base SI.

| Name | Default | Unit | Name | Default | Unit |
|------|---------|------|------|---------|------|
| `elastic_modulus` | `2.2547e10` | Pa | `W` | `0.08` | - |
| `poissons_ratio` | `0.2524` | - | `D1` | `1.47e-9` | 1/Pa |
| `A` | `6.892e8` | Pa | `D2` | `0.0` | 1/Pa^2 |
| `C` | `6.752e8` | Pa | `calpha` | `1.0e11` | Pa |
| `D` | `3.94e-10` | 1/Pa | `psi` | `1.0` | - |
| `theta` | `0.0` | - | `N` | `6.0e6` | Pa |
| `R` | `28.0` | - | `L` | `3.94e-10` | 1/Pa |
| `kappa0` | `-8.05e6` | Pa | `phi` | `0.0` | - |
| | | | `Q` | `28.0` | - |

Three more placeholders, `coherence_residual`, `failure_strain` and
`failure_speed`, drive the cohesion-softening law (Kayenta's form, see
`CapSoftening.hpp` and the developers guide) and are inert unless the run is
made with `--softening`. Softening is what the post-peak fall of the frozen-sand
curves needs: the strength lost is 70 to 80 percent of the cohesive share at
every confining pressure, which is exactly the reduction the law applies. Fit
them on the `txc` path with the two-pass follower correction, since the dead
confining load hides part of the softening they are meant to capture.

A second named set, `PERMAFROST_FROZEN`, holds the frozen end member of
`tests/LCM/ACE/MiniErosionPermafrost/materials_mechanical_permafrost.yaml`
(`E = 1.0e9`, `nu = 0.2`, `A = 2.0e6`, `C = 2.679e5`, `theta = 0.10`,
`kappa0 = -1.0e7`, `W = 0.60`, `R = Q = 5.0`, `phi = 0.08`). Select it with
`--defaults permafrost`. It is the set to start a frozen-soil calibration from
and the one the `txc` path needs.

### Fields the simulation reports

Available as `--curve` components and as CSV column names:

| Field | Meaning |
|-------|---------|
| `time` | LOCA continuation parameter, `[0, 1]` |
| `stress_xx/yy/zz/xy` | Cauchy (true) stress |
| `stress_dev_x/y/z` | deviatoric Cauchy stress about that axis, `sigma_aa - (sigma_bb + sigma_cc)/2`; `sigma_1 - sigma_3` on a triaxial path |
| `stress_eng_x/y/z` | engineering stress, `force/A0` |
| `strain_eng_x/y/z` | engineering strain, `u/L0` |
| `strain_log_x/y/z` | logarithmic (true) strain, `ln(1 + u/L0)` |
| `displacement_x/y/z` | loaded-face displacement |
| `force_x/y/z` | loaded-face reaction force |
| `kappa`, `evp` | cap hardening parameter, volumetric plastic strain |
| `strain_xx/yy/zz/xy` | the model's own small-strain tensor. **`--small-strain` only**; the finite-deformation kernel never forms it. |

---

## Layout

```
tools/calibration/
  README.md                  this file: how to calibrate
  SETUP.md                   how to install everything, from scratch
  site_matcal/               top-level package MatCal auto-imports
    __init__.py              exposes helpers (also on the matcal namespace)
    register_factories.py    clean-shell env + jinja templating (on import)
    platforms.py             platform registry: rigel, sirius, cee
    load_paths.py            load-path and curve registries
    lcm_model.py             make_lcm_cap_model(...); SALEM_LIMESTONE and
                             PERMAFROST_FROZEN parameter sets; PERMAFROST_MODEL
                             and PERMAFROST_STATE (--model permafrost)
    exodus_reader.py         read_lcm_cap_exodus() -> MatCal Data
  templates/
    materials.yaml           jinja cap params (CapModel)         hydrostatic, confined, txc
    materials_triaxial.yaml  jinja cap params (CapModelTriaxial)  triaxial
    permafrost/materials.yaml  jinja Permafrost params (--model permafrost)
    input_{hydrostatic,confined,triaxial}.yaml   Albany decks (single element)
    input_txc.yaml           Albany deck, triaxial cell (jinja: confining
                             pressure, strain range, consolidation strain)
  harness/
    calibrate.py             the CLI: check / make-reference / calibrate
    prepare_data.py          digitized laboratory curves -> harness CSVs
  examples/                  generated references and run output (git-ignored)
```

The first three decks are copies of the verification decks in
`tests/LCM/CapModelPlasticity3D`, with the materials file jinja-templated.
`input_txc.yaml` has no counterpart there: it is the laboratory test, and its
own boundary conditions are templated as well.

---

## Platforms

Platform specifics live in `site_matcal/platforms.py`. All three are working.

| Platform | Albany | Dakota |
|----------|--------|--------|
| `cee` (`hpws*`) | `~/LCM/lcm-build-serial-gcc-release/src/Albany` | `/projects/dakota/install/rhel8/6.24.0` (on disk) |
| `rigel` | same | `~/dakota/6.24.0` (downloaded) |
| `sirius` | same | `~/dakota/6.24.0` (downloaded) |

None of them needs a runtime environment: the serial Albany build resolves its
Trilinos libraries through a baked-in RUNPATH. Selection is
`$LCM_MATCAL_PLATFORM`, then hostname, then rigel as the fallback. Override
just the executable with `$LCM_ALBANY`.

To add a platform, add a `Platform` entry in `site_matcal/platforms.py`: the
Albany path, any environment variables the build needs at run time (or a small
wrapper script that does the `module load`s and then `exec Albany "$@"`), and
hostname substrings for auto-detection. Nothing else changes; the model,
harness and readers are platform-agnostic.

---

## Notes and gotchas

- **One calibration per `python` command.** Dakota-as-a-library cannot run two
  studies in one interpreter; it segfaults on the second. This is a documented
  MatCal limitation. Separate calibrations means separate `python` commands.
- **Keep Dakota off `LD_LIBRARY_PATH`.** Dakota's programs and bindings resolve
  their own libraries. If Dakota's `bin` is on `LD_LIBRARY_PATH`, the Albany
  subprocess loads Dakota's bundled `libmpi.so.40` ahead of its own and
  segfaults at MPI finalize. `check` tests for this.
- **Identifiability depends on the load path.** The confined path is
  cap-dominated, so `A` and `C` are weakly constrained there: a fit can match
  the curve at the wrong `A` and `C`. Calibrate cap-active parameters (`R`,
  `W`, `D1`, `kappa0`) on confined and hydrostatic, and add the triaxial path
  to pin the shear and non-associative terms.
- **Templates end with a blank line on purpose.** jinja2 strips one trailing
  newline, and Albany's YAML parser fails at end-of-file without one.
- **On `txc`, consolidation past the cap is accounted for.** The axial strain
  of the consolidation stage is the elastic part plus a third of the plastic
  compaction the crush curve gives at `I1 = -3 Pc`, so the stage ends
  hydrostatic even when the cell pressure crushes the cap, as it does for a
  frozen soil whose cap starts near zero pressure. Inside the cap the plastic
  part is zero and the result is unchanged. For the Lee tests the residual
  deviator at the start of shear is `2e4` to `2e5` Pa, below 5 per cent of the
  peak.
- **Check that the answer does not depend on the step.** The return
  mapping used to integrate plastically from inside the yield surface, and
  with the cap's branch point on the tensile side, as for the Lee soil, a
  large increment was returned onto a tensile stress (issue 125, fixed: the
  elastic part of an increment is now applied first). Since the fix the
  hydrostatic history is converged at the default two steps per knot, within
  `2.3e-3` of the 20-step answer (it was 10 per cent off before). The `txc`
  path at its default step still differs from the converged answer by 1.4 to
  3.1 per cent on the Lee tests, before and after the fix alike: that is the
  ordinary discretization error of large deviatoric increments, and the Lee
  fits use `--set step_size=5.0e-4`, within `1.7e-3` of the `2.5e-4`
  answer.
- **`txc` steps adaptively, and the other three do not.** With a constant step
  LOCA reports a step whose Newton solve failed and carries straight on, and
  Albany writes the unconverged state to Exodus like any other point. The curve
  then contains points that are not solutions, and since which steps fail
  depends on the parameters, the objective stops being a smooth function of
  them. Adaptive stepping cuts the step and retries. Failures are worth
  grepping for in `simulation.out` when a `txc` fit misbehaves.
- **The reference CSV is overwritten by `make-reference`,** including when you
  change `--curve`. If a later `calibrate` complains that a column is missing,
  regenerate the reference with the curve you actually want.

---

## Verification status

### Frozen sand at -4 and -6 C (Yang et al., 2010), sirius and rigel, 2026-09-23

Two papers on one sand, digitized by Diana Bull: Yang, Lai and Li, Cold
Regions Science and Technology 60 (2010) 245-250, nine triaxial tests at -4 C
and water content 0.15, confining pressures `5e5` to `1.8e7` Pa, deviator
stress only; and Yang, Lai and Chang, Cold Regions Science and Technology 64
(2010) 39-45, at -6 C, six confining pressures from `5e5` to `1.2e7` Pa at
water content 0.15 with volume strain, and water contents 0.10, 0.15 and 0.20
at `5e5` and `1e7` Pa. The -6 C volume strain is `J - 1` from the cell's oil
circuit and is converted with `--volume-change` (see
[Preparing digitized laboratory data](#preparing-digitized-laboratory-data)).
The -4 C curves are truncated at 0.20. Finite deformation, follower
correction, volume weight 0.3.

Two ways of fitting were run and compared:

- **Staged** (sirius). Stage A takes `E` from the initial slopes, `nu` from the
  initial slope of the volume strain, and `A`, `C`, `D` through the maximum of
  each test, with no simulation. Stage B fits `N`, `calpha`, `phi`, `kappa0`,
  `W`, `D1` with those held. About 30 minutes per fit.
- **Simultaneous** (rigel, `--core-limit 160`). All 14 parameters of the -6 C
  set at once: 25 evaluations in 2.5 hours.

**Keep the initial elastic domain alive at the lowest pressure.** Its size at
the consolidated state is `F_f(-3 Pc) - N`. With the cohesion `A - C` free,
the optimizer drives it to zero at `Pc = 5e5` Pa: Newton fails at the end of
consolidation in the first follower pass, the second pass runs past its
traction table, and Albany aborts in `TimeTracBC` ("Time is growing
unbounded!"), which MatCal reports as exit code 250 and ends the study. A
bound on `N` only moves the failure, because `C` and `D` then rise to meet it.
The staged fits fix `A - C = 1.5e6` Pa from the data; the accepted
simultaneous fits end with `F_f - N` at `7.2e5` Pa or more.

| Parameter | -6 C, w = 0.15 | -6 C, w = 0.20 | -4 C, w = 0.15 |
|-----------|----------------|----------------|----------------|
| `elastic_modulus`, `poissons_ratio` | `2.440e8`, 0.3528 | `4.927e8`, 0.2846 | `1.910e8`, 0.3528 |
| `A`, `C` | `5.6045e6`, `3.3334e6` | `3.5807e6`, `2.9136e6` | `3.9135e6`, `2.4135e6` |
| `D` | `6.642e-8` | `2.675e-7` | `1.6749e-7` |
| `N`, `calpha` | `1.8e6` (bound), `6.391e7` | `9.117e5`, `1.167e7` | `1.376e6`, `2.478e7` |
| `phi` | -0.02151 | 0.02392 | -0.02151 |
| `kappa0`, `W`, `D1` | `-1.3324e7`, `2.0e-3` (bound), `5.0e-9` (bound) | `-1.4029e7`, 0.0453, `5.0e-9` (bound) | as -6 C, w = 0.15 |
| fitted | simultaneous; false convergence on a plateau, then `R` freed: relative function convergence at `R = 4.995` | simultaneous; relative function convergence | staged, flow and cap from -6 C; `E`, `N`, `calpha` fitted |

Held in all three: `theta = 0`, `L = 0`, `D2 = 0`, `R = 5`. No softening.

| rms, per cent of the data range | `5e5` | `1e6` | `3e6` | `8e6` | `1e7` | `1.2e7` Pa |
|-----|------|------|------|------|------|------|
| -6 C, `q`, simultaneous / staged | 8.0 / 8.7 | 5.4 / 3.7 | 7.0 / 8.5 | 2.4 / 3.2 | 6.4 / 3.6 | 4.5 / 4.1 |
| -6 C, volume, simultaneous / staged | 25 / 15 | 15 / 15 | 20 / 58 | 6 / 26 | 13 / 10 | 13 / 17 |

At -4 C, `q` rms is 2.3 to 6.9 per cent from `1e6` to `1.4e7` Pa, 11.9 at
`5e5` Pa, which softens, and 18.9 at `1.8e7` Pa, where the measured strength
falls with confinement. At w = 0.20: 1.4 and 2.1 per cent in `q`, 12.6 and 6.1
in volume.

What the data show about the model:

- **The cap carries no compaction at w = 0.15.** It bounds the strength at high
  pressure, but `W` and `D1` sit on their lower bounds. A second basin exists,
  found from an interior start: cap at the origin, `R = 14.7`, `W = 0.0185`.
  It fits the volume slightly better and `q` worse, with an abrupt yield knee
  near `5e6` Pa at high pressure, and its objective is 14 per cent higher.
- **Softening never begins.** Onset requires the back stress within `1e-6` of
  `N` and the stress on the shear branch. With `N / calpha` near 0.02 in
  plastic strain, that takes about 0.3, twice the range of these tests. The
  three softening parameters had zero gradient in every run, and the
  post-peak falls at `5e5` and `1e6` Pa stay unfitted.
- **w = 0.10 is not representable at `1e7` Pa.** It compacts 5.5 per cent, about
  its air-void content (porosity 0.264 against an ice fraction of 0.213), while
  `q` rises to `1.43e7` Pa. That is compaction hardening in shear; an engaged
  cap only lowers the strength here, and a cap near the origin with a large
  crush volume ends in the Newton failure above.

### Alaskan frozen soil at -10 C (Lee et al., SAND2002-0524), sirius, 2026-09-22

One hydrostatic test to `1.25e8` Pa, fitted below `1e8` Pa, and three
triaxial tests at `6.9e6`, `1.38e7` and `2.07e7` Pa, converted as in
[Measured records and hydrostatic histories](#measured-records-and-hydrostatic-histories).
Finite deformation, follower correction on `txc`, converged stepping, no
softening, associative flow as in the report's own model.

| Parameter | Value | How it was obtained |
|-----------|-------|---------------------|
| `elastic_modulus`, `poissons_ratio` | `3.6e9` Pa, 0.48 | bulk modulus `3.0e10` Pa from the unloading and reloading slopes of the hydrostatic test (`3.18e10`, `2.87e10`; the report gives `2.95e10`), Poisson ratio chosen so that E matches the report's unload-reload Young's modulus of about `3.5e9` Pa |
| `A`, `C`, `D`, `theta` | `3.69e6` Pa, `1.45e6` Pa, `2.82e-8` 1/Pa, 0 | the report's envelope; solving the envelope at the ends of the lowest and highest pressure tests gives `A = 3.69e6`, `C = 1.56e6` |
| `R` | 22.55 | the report |
| `kappa0` | `2.21e7` Pa | fitted on the hydrostatic test, at the bound `X0 = 0`: the soil yields under any hydrostatic compression, as the report found (`X0 = -1.08e5` Pa) |
| `W`, `D1`, `D2` | 0.0192, `8.11e-9` 1/Pa, 0 | fitted on the hydrostatic test |
| `N`, `calpha` | `5.81e5` Pa, `2.39e7` Pa | fitted on the three triaxial tests, deviator stress only |
| `L`, `phi`, `Q`, `psi` | `2.82e-8` 1/Pa, 0, 22.55, 1 | associative |

| rms, per cent of the data range | hydrostatic pressure | `6.9e6` Pa | `1.38e7` Pa | `2.07e7` Pa |
|-------------|------|------|------|------|
| the report's parameters, in this model | 2.3 | 21.1 | 45.7 | 22.4 |
| cap fitted, no kinematic hardening | 3.2 | 14.4 | 9.6 | 10.6 |
| cap and kinematic hardening fitted | 3.2 | 8.2 | 5.9 | 5.6 |

The report's set reproduces its own figures here, which confirms the
mapping: a good hydrostatic fit, and triaxial curves that rise far too softly
because its shear modulus is `4.96e7` Pa, the elasticity absorbing plastic
hardening. Deviator stress at 2 per cent axial strain, model against data:
`4.06e6`/`4.07e6`, `4.64e6`/`4.67e6`, `5.01e6`/`4.63e6` Pa.

Not fitted: the volumetric strain in shear. In all three triaxial records the
volume strain equals the axial strain for the first 0.012 of shear, which
means zero radial strain and is not physical, and the report does not explain
it. The model compacts 0.003 where these records show 0.010 to 0.018.

### Frozen silty sand at -6 C, the first real data, rigel, 2026-09-07

Xu et al., four confining pressures fitted at once with the command in
[Fitting a confining-pressure series](#fitting-a-confining-pressure-series):
`--curve dev-stress-volumetric --softening --follower --field-weight strain_vol=0.3`,
run on rigel with `--core-limit 32`. Fitted:

| Parameter | Envelope only | With softening |
|-----------|---------------|----------------|
| `A - C` | `6.890e5` Pa | `7.410e5` Pa |
| `theta` | 0.2010 | 0.2236 |
| `phi` | 0.0856 | 0.0823 |
| `coherence_residual`, `failure_strain`, `failure_speed` | - | 0.676, 0.117, 1.77 |

| `confining_pressure` | `q` rms, envelope only | `q` rms, with softening | peak error | softening ratio, data / model | `strain_vol` rms |
|-----|------|------|------|------|------|
| `3e5` | 11.5 % | 3.2 % | -6.8 % | 0.621 / 0.700 | 22 % |
| `6e5` | 9.5 % | 3.7 % | -4.3 % | 0.695 / 0.754 | 30 % |
| `8e5` | 8.1 % | 1.8 % | -2.8 % | 0.739 / 0.780 | 35 % |
| `1e6` | 7.3 % | 2.7 % | -1.4 % | 0.773 / 0.800 | 41 % |

rms is relative to the data range of the field; the softening ratio is
`q(end) / q(peak)` at about 26 per cent axial strain. What the fit reproduces:
the envelope and the post-peak fall together, the peaks to a few per cent, and
the trend of more softening at lower confinement. What it does not: the last
0.03 to 0.08 of the softening ratio, and the volumetric magnitude, where the
model compacts 2 to 3 per cent early while the measurement does not compact at
all. That early compaction is elastic and cap behavior, which `phi` cannot
reach, and it is what a hydrostatic or oedometric test on the same soil would
pin. The 0.3 weight is deliberate: it lets the deviatoric fit win the trade.

### Triaxial compression (`txc`), sirius, 2026-09-02

Added with the path. Everything below is `--defaults permafrost`,
`--curve dev-stress-strain`, finite deformation, `confining_pressure = 1.0e6`,
`axial_strain = -0.20`, and zero LOCA convergence failures in every run.

Forward run, the shape a triaxial test should have:

| quantity | value |
|----------|-------|
| deviator at the end of consolidation | `-5.4e+02` Pa, against `Pc = 1.0e+06` |
| peak `q` | `-4.272999e+06` Pa at 0.67 per cent axial strain |
| `q` at 20 per cent axial strain | `-3.98e+06` Pa |
| volumetric strain | `-0.0019` (compaction) then `+0.144` (dilation) |
| lateral Cauchy stress | `-1.0012e+06` Pa at the peak, `-1.0679e+06` Pa at the end |

The same run under `--small-strain`: deviator at the end of consolidation
`-9.1e-09` Pa, so the consolidation stage is exact to roundoff once the finite
deformation of the dead pressure load is out of the way; peak `q`
`-4.258566e+06` Pa, 0.34 per cent from the finite-deformation value.

Sweeping `A` about the truth, to check the objective is well conditioned:

| `A` | `1.6e6` | `1.8e6` | `2.0e6` | `2.2e6` | `2.4e6` |
|-----|---------|---------|---------|---------|---------|
| peak `q` (Pa) | `-3.4304e+06` | `-3.8515e+06` | `-4.2730e+06` | `-4.6946e+06` | `-5.1164e+06` |

Straight, to three digits, in equal steps. Round trips against a reference
generated at the values above:

| Study | Result | Convergence |
|-------|--------|-------------|
| `A` from `1.7e6` | `A: 2000000.0` | X-CONVERGENCE |
| `A` with no `INIT` (taken from `--defaults permafrost`) | `A: 2000000.0` | X- AND RELATIVE FUNCTION CONVERGENCE |
| `phi` from `0.02` | `phi: 0.079999999895` | X-CONVERGENCE |
| `A`, `theta` from `(1.6e6, 0.20)` | `A: 2000000.0003`, `theta: 0.099999999957` | X-CONVERGENCE |

`phi` is the point of the path: it is a non-associative *flow* parameter, and
this is the only path on which the axial response sees it at all, because the
lateral faces are free and the dilatancy it controls feeds back weakly into
`q`. Do not over-read the round trip. It converges because the reference is the
model's own exact, noise-free curve; on the measured curves a fit of `q` alone
returned `phi` essentially where it started, and it took the volumetric curve
(`--curve dev-stress-volumetric`) to move it. The last row says `A` and `theta`
separate even at a single confining pressure, because the confinement drifts
under the dead load and the envelope is therefore sampled over a range of `I1`.
Do not read that as a reason to skip the pressure series: it is a weak
separation resting on an artifact.

The three verification paths were rerun after this change and reproduce every
value in the table below to the digit, including all six round trips.

### Finite deformation (the default), all three platforms, 2026-08-26

sirius, rigel and CEE (`hpws00344`) each pulled the commit and returned
identical values to every printed digit. sirius ran the full table below;
rigel and CEE ran the three forward runs, the `true-stress-strain` and
`load-displacement` round trips, the `kappa0` round trip, and the
`--small-strain` peak.

Forward runs, peak Cauchy stress at the default parameters:

| Load path | peak `stress_xx` |
|-----------|------------------|
| confined | `3.270823e+08` Pa |
| hydrostatic | `3.313530e+08` Pa |
| triaxial | `3.250095e+08` Pa |

Round trips, each recovering the parameter its reference was generated at:

| Study | Result | Convergence | Cost |
|-------|--------|-------------|------|
| `R` from 22, confined, `true-stress-strain` | `R: 28.0` | X-CONVERGENCE | 15 s |
| `R` from 22, confined, `eng-stress-strain` | `R: 28.0` | X-CONVERGENCE | 15 s |
| `R` from 22, confined, `load-displacement` | `R: 28.0` | X-CONVERGENCE | 15 s |
| `R` from 22, confined, `time-stress` | `R: 28.0` | X-CONVERGENCE | 15 s |
| `kappa0` from `-1.2e7`, hydrostatic | `kappa0: -8050000.0` | X-CONVERGENCE | 12 s |
| `R`, `W` from (22, 0.05), confined + hydrostatic | `R: 28.0`, `W: 0.08` | X-CONVERGENCE | 28 s on 4 cores |
| `R` from 22, confined, `--study scipy` | `R: 27.983` | (looser tolerance by design) | 17 s |

All four curves recover the same answer exactly, which is the point: they are
four reductions of one simulation, and the objective is conditioned onto the
data range either way.

Cross-formulation, the check behind the
[Salem caveat](#the-salem-limestone-defaults-are-small-strain-values):
a reference generated under `--small-strain` and then fitted with the
finite-deformation model, starting from the Salem values, returns
`R: 27.731329063`, `W: 0.090377625831` (RELATIVE FUNCTION CONVERGENCE).

### Small strain (`--small-strain`), all three platforms, 2026-08-26

| Platform | OS | MatCal | Dakota |
|----------|----|--------|--------|
| sirius | Fedora 44 | 1.4.28 | 6.24.0, `~/dakota` |
| rigel | RHEL 9.8 | 1.4.27 | 6.24.0, `~/dakota` |
| cee (`hpws00344`) | RHEL 9.7 | 1.4.27 | 6.24.0, `/projects` |

All three confirmed the confined small-strain peak of `3.106368e+08` Pa under
the current code, which is what pins the two kinematics apart. The fuller
small-strain sweep below predates the finite-deformation default and was run
when small strain was the only option.

All three return identical values to every printed digit. Forward-run peaks are
`3.106368e+08`, `3.094229e+08` and `3.085363e+08` Pa for confined, hydrostatic
and triaxial. The round trips recover `R: 28.0` (from 22, both under
stress-strain and load-displacement), `kappa0: -8050000.0` (from `-1.2e7`) and
`R: 28.0`, `W: 0.08` across two paths, all X-CONVERGENCE.

Coverage of that multi-platform run, all matching exactly where run: sirius ran
everything; rigel ran all three forward runs and the first four round trips;
CEE ran the confined and hydrostatic forward runs and three round trips.
`--study scipy` was run on sirius only.

Only timings differ between platforms: rigel takes about twice as long per
study as sirius (31 s against 15 s for the single-parameter confined round
trip). That is per-core speed on what is a serial workload, not a configuration
problem; pinning `OMP_NUM_THREADS=1` on rigel's 336-core node changes nothing
(30.3 s against 31.6 s).

### Notes on both

`kappa0` is the case the unit convention actually touches: Dakota normalizes
each parameter onto `[0, 1]` over its bounds, so a stress-like parameter is
searched no differently from a dimensionless one.

**Unit invariance**, checked when the harness moved to base SI: each load path
rerun with the original MPa parameter set reproduces the Pa run to a maximum
relative difference of `3e-15` in stress (confined `2.4e-15`, hydrostatic
`2.9e-15`, triaxial `2.4e-15`), which is the roundoff floor. The drift
tolerance is scaled by `E^2` in `CapModel_Def.hpp` and the Newton test acts on
prescribed displacements, so nothing in the solve carries an absolute stress
scale. Converged calibration results are likewise unaffected, because
`CurveBasedInterpolatedObjective` conditions each field onto a fixed range
before differencing (MatCal's `RangeDataConditioner`), leaving the objective
dimensionless.


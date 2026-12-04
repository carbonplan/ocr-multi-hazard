# Hurricane risk methods overview

## Summary

The aim is global tropical-cyclone wind hazard maps for the recent climate and for future climate
scenarios. We follow the approach of [Meiler et al. (2026)](https://doi.org/10.1038/s41597-025-06452-0):
synthetic storms from CHAZ, the Columbia statistical-dynamical tropical-cyclone hazard model, turned
into wind fields with CLIMADA. CHAZ makes many synthetic storm tracks with wind histories from the
large-scale environment. We implement each step ourselves so that every step can be rerun and
checked.

1. **Forcing** (ERA5 1981–2019 done). Build the environmental fields CHAZ reads, from ERA5 and from
   CMIP6 climate models.
2. **Genesis** (ERA5 1981–2019 done). Compute the tropical-cyclone genesis index (TCGI), which sets where
   and how often CHAZ seeds storms.
3. **Tracks and intensity** (ERA5 1981–2019 runs done, with the public code's settings). Run CHAZ.
4. **Climate models** (one model so far). Repeat steps 1 to 3 with CMIP6 fields, bias-correcting the
   fields TCGI is computed from toward ERA5.
5. **Wind fields and hazard maps** (not started). Use CLIMADA to turn each synthetic track into a
   wind field. Make return-period wind maps from those wind fields.
6. **Damage** (not started). Apply a damage curve to each storm's winds, then combine the damage
   across storms using how often each one occurs.

Each step is a module of `ocr.risks.hurricane`, run as `python -m ocr.risks.hurricane.<module>`;
`--help` prints the module's description and its commands.

Where things stand:

- **Against observations.** Over 1981–2019, our ERA5 run with the public code's settings brings
  about as many storms to 34 kt as observed (85.0 a year, against 88.6). It makes too few US
  hurricane landfalls (0.60 of observed, scaled to the observed North Atlantic storm count), too
  little time at major strength in the Philippine Sea (0.27 of observed) and far too much hurricane
  time at high latitudes (13.2 times observed south of 30°S) ([intensity.ipynb](intensity.ipynb)).
- **Against the CHAZ team's tracks.** The CHAZ team shared 40 files of tracks they made with CHAZ on
  ERA5, without the settings. We use all 40 together, but don't know whether they come from one run.
  They also have too few US hurricane landfalls (0.46 of observed). Our run makes 1.30 times as
  many, and its storms weaken more slowly ([tracks.ipynb](tracks.ipynb)).
- **Our ERA5 settings.** Four of the public code's settings give the intensity model inputs that are
  further from its fit than another choice does. Our ERA5 runs use the four settings closer to the
  fit, which lower the 12-hour prediction error (RMSE) for later years, though US hurricane
  landfalls fall from 0.60 to 0.56 of observed ([details](#what-the-intensity-model-was-fit-on)).
  The results above are from the run with the public code's settings.
- **Open decision.** Whether and how to correct the low US landfalls before making the final hazard
  maps.
- **Next.** Turn the tracks into wind fields (step 5). Before the final runs and maps, we need to
  make that decision, fix the random seed and check the track ends ([caveats](#cost-and-caveats)).

## Approach

### 1. Forcing

CHAZ reads monthly 250 and 850 hPa winds, mid-level relative humidity, potential intensity (PI) and
the daily covariance of the winds, all on a 2° grid. The CHAZ authors publish a pre-processing
tutorial that builds these files from ERA5, along with its output for 2017
([Zenodo 11631930](https://doi.org/10.5281/zenodo.11631930)). `ocr.risks.hurricane.forcing` ports the
tutorial and builds the files for 1981–2019, with PI from tcpyPI
([Gilford 2021](https://doi.org/10.5194/gmd-14-2351-2021)). For 2017 our files match the tutorial's to
within rounding, except PI at one coastal cell where the land masks differ, which matters little to
CHAZ. See [forcing.ipynb](forcing.ipynb).

### 2. Genesis index

TCGI is a Poisson regression of observed genesis on vorticity, a moisture variable, PI and shear
([Tippett et al. 2011](https://doi.org/10.1175/2010JCLI3811.1);
[Camargo et al. 2014](https://doi.org/10.1175/JCLI-D-13-00505.1)). There are two versions, with column
relative humidity (CRH) or saturation deficit (SD) as the moisture variable. They agree in the
recent climate and diverge in the future ([Lee et al. 2020](https://doi.org/10.1175/JCLI-D-19-0452.1)).
We use the ERA5 coefficients of
[Fosu et al. (2024)](https://doi.org/10.63024/dpva-2pa1).
The ERA5 runs use TCGI-CRH; the climate-model runs are made once with each. `ocr.risks.hurricane.tcgi` computes TCGI. It
computes the saturation column water vapour as Yi Xia's TCGI code did until March 2026
([yixia23/TCGI](https://github.com/yixia23/TCGI); [Xia et al. 2026](https://doi.org/10.1175/JCLI-D-25-0317.1)),
converting kelvin to Celsius by subtracting 273.3 rather than 273.15. We reproduce the tutorial's
TCGI only with that offset: our 2017 TCGI then matches it in every basin (each basin's ratio rounds
to 1.000).

CHAZ seeds storm precursors each month in proportion to TCGI. One ratio per run scales TCGI to
seeds. As in the public code, it is set so that the seeds over 1981–2005, times a survival rate of
0.78, come to about the number of storms in the tutorial's observed-track file in those years
(see the seeding-count caveat below). A climate-model run takes the ratio of its
own historical run, so its future run keeps it. See [genesis-index.ipynb](genesis-index.ipynb).

### 3. Tracks and intensity (CHAZ)

CHAZ ([Lee et al. 2018](https://doi.org/10.1002/2017MS001186)) moves each seeded storm with the
beta-and-advection model ([Emanuel et al. 2006](https://doi.org/10.1175/BAMS-87-3-299)): the
large-scale steering wind, plus a synthetic sub-monthly wind (the steering noise), plus a beta
drift. Along each track CHAZ runs a set of intensity
members, 40 in our runs. Each member's wind follows an autoregressive linear regression over 12-hour steps on the
storm's own wind and its change over the previous 12 hours, and on the environment along the track:
PI, shear, humidity, and a land term that weakens storms over land. A random error is added at each
step ([Lee et al. 2015](https://doi.org/10.1175/MWR-D-14-00171.1),
[2016](https://doi.org/10.1175/JCLI-D-15-0909.1)). Lee et al. (2016) fit the regression on
ERA-Interim along the observed tracks of 1981–1999, with the land term a 0.5° land mask averaged
over 300 km, and draw the random error from the regression's errors on observed steps that start at
a similar wind. The nine ocean coefficients in the tutorial data differ from their Table 2 by at
most 0.044 ([intensity.ipynb](intensity.ipynb), section 3); the near-land coefficients differ more.
The tutorial data also hold the observed tracks of 1981–2012. Refitting the
coefficients on the predictors stored with those tracks reproduces the shipped ones with 1982–1998,
but not with 1981–1999, the fit years Lee et al. (2016) give
([fit-match.ipynb](fit-match.ipynb)).

`ocr.risks.hurricane.chaz` ports the public CHAZ code
([cl3225/CHAZ](https://github.com/cl3225/CHAZ)) and runs it as batch jobs on Coiled cloud machines,
with the tutorial's files. ERA5 runs with the shipped intensity coefficients use four settings that
match what those coefficients were fit on. Other runs, including the climate-model runs and the
refits, default to the public code's settings. A run's name lists each setting that differs from the
public code's. The main command-line options of `chaz`:

- `--steering diagonal` draws the steering noise of each wind component independently. The default
  (`lower`) uses the full lower Cholesky factor that the tutorial's forcing files hold; the
  tutorial's notebook code transposes that factor, which leaves CHAZ reading only its diagonal. The
  CHAZ team's ERA5 tracks are consistent with the diagonal version.
- `--land`, `--landchange`, `--pi` and `--normalization` change the intensity model's inputs. For
  ERA5 they default to `half`, `step`, `nonzero` and `training`, the settings closer to the fit
  ([compared below](#what-the-intensity-model-was-fit-on)). The public code's are `shared`, `next`,
  `all` and `model`. Two more
  land options are `--land separate`, which averages the 2° mask within 300 km, and `--land fine`,
  which reads the 1/12° mask at the storm's position. `--normalization port` reads the ERA5-built
  normalization, which we calculated along the observed tracks with our version of the public code's
  `getMeanStd.py`.
- `--intensity refit` uses intensity regressions refit on our ERA5 environment along the tutorial's
  observed tracks. `refit-pi` and `refit-basin` also change how the random error is drawn: from
  observed steps with similar PI, and for `refit-basin` also in the same basin. We tested these
  options but don't use them. The default (`tutorial`) uses the coefficients shipped with the public
  code.

The notebooks count US landfalls by the first-crossing rule of
[Emanuel (2025)](https://doi.org/10.1088/2752-5295/add9ba), which
[John et al. (2026)](https://doi.org/10.1088/2752-5295/ae7202) also use when they test CHAZ: each
storm counts once, at its first crossing from sea onto the Atlantic or Gulf coast, at the wind
interpolated to the time of the crossing. Our version is adapted. It counts the first time a
track's centre is on US land, not crossings of coastal gates, and it puts a Poisson band on coast
totals, which Emanuel judges instead by the share of basin storms that cross the coast
([landfall.ipynb](landfall.ipynb) lists the differences). The per-country landfalls in
intensity.ipynb use the same rule.

landfall.ipynb also tests how much the result depends on how the wind is read near landfall. Neither
record gives the wind at the moment of landfall (IBTrACS has a wind every 6 hours, CHAZ every 12),
and Emanuel (2025) notes that interpolating to the crossing can affect observed and synthetic winds
differently. landfall.ipynb also reads the wind at each storm's strongest crossing, at its last wind over water,
and with IBTrACS's winds thinned to CHAZ's 12-hour form, and compares the counts with HURDAT's
landfall records.

[tracks.ipynb](tracks.ipynb) compares our ERA5 run with the public code's settings against IBTrACS
and against an ERA5 track set the CHAZ team shared with us (all 40 files, each with 40 members), and
tests `--steering diagonal`, `--land separate` and `--normalization training`. Status below gives
what it finds. [intensity.ipynb](intensity.ipynb) compares the land and intensity options with
IBTrACS around the globe.

The ERA5 run in intensity.ipynb, tracks.ipynb and landfall.ipynb uses the public code's settings;
these notebooks move to our ERA5 settings with the final runs. Its intensity model follows Lee et
al. (2016), which Meiler et al. (2026) cite for the hazard maps we will compare ours with. Our
climate-model runs use the same model, as Lee et al. (2020) and Fosu et al. (2024) do.
intensity.ipynb tests the options against it with the two measures of Lee et al. (2018), who built
CHAZ: where each observed count ranks among a run's 400 realizations, and Lee et al.'s t statistic.
The test applies them to 39 counts of landfalls and time at strength around the globe, over
2000–2019, with the refits fit on 1981–1999.

The refits have a lower mean |t| than the public settings (0.506 with plain refit and 0.364 with
refit-basin, against 0.638), but we don't use them. Refit-basin failed the rule we set before the
test, and we only added the mean |t| afterwards. Plain refit has a worse median |t| than the public
settings (0.517 against 0.419). Lee et al. (2016) also warned that tuning by basin could add errors
under climate change. [intensity.ipynb](intensity.ipynb) has the full results.

[north-atlantic.ipynb](north-atlantic.ipynb) applies the skill tests of Emanuel (2025) to the
North Atlantic metrics that [John et al. (2026)](https://doi.org/10.1088/2752-5295/ae7202) use to
score CHAZ. To check our code, it partly reproduces their scores for RAFT, a synthetic set whose
tracks are public. With the public settings, our run scores close to observed there for the basin,
and lower at landfall. The metrics scale the storm count away, so we use them as a check and
compare setups in intensity.ipynb.

### 4. Climate models

For a CMIP6 model, the four TCGI input fields (vorticity, shear, PI and the moisture variable) are
bias-corrected toward ERA5 before computing TCGI: the model's monthly climatology for 1981–2010 is
replaced by ERA5's. The fields for tracks and intensity, including the PI the intensity model reads,
are used as the model gives them, with the intensity predictors normalized for the model (Fosu et
al. 2024 describe normalizing by each model's tropical mean). Our climate-model normalization starts
from the tutorial's `coefficient_meanstd.nc`, then shifts and scales it by how the predictors differ
between the model and ERA5 along the observed tracks ([cmip.ipynb](cmip.ipynb)). This normalization
is built from PI averages that include zero cells and from the 2° land mask, so `chaz` rejects
`--pi nonzero` and `--land half` for climate-model runs until a matching one is built. [Camargo et al.
(2025)](https://doi.org/10.1175/JCLI-D-24-0629.1) compute a model's monthly climatology from its
ensemble mean; our bias correction uses the one member we run. `ocr.risks.hurricane.cmip` and
`ocr.risks.hurricane.meanstd` build the forcing and normalization. So far CHAZ has run on one model,
UKESM1-0-LL r1i1p1f2, for 1995–2014 (historical) and 2081–2100 (SSP5-8.5), with both TCGI versions.
[cmip.ipynb](cmip.ipynb) reviews that run.

The maps need SSP3-7.0 for 2041–2060 and 2081–2100 from the six models Meiler et al. use. The copy of
CMIP6 on AWS (see Datasets) has the inputs for the historical and SSP5-8.5 runs of all six models,
but for SSP3-7.0 none of the six has the daily 250 and 850 hPa winds there, so those have to come
from another CMIP6 archive.

### 5. Wind fields and hazard maps (not started)

The plan follows [Meiler et al. (2026)](https://doi.org/10.1038/s41597-025-06452-0). CLIMADA's
parametric wind model ([Aznar-Siguan and Bresch 2019](https://doi.org/10.5194/gmd-12-3085-2019))
turns each synthetic track into a wind field, the storm's peak wind at each location. Meiler et al.
weight the storms so that the baseline number of storms a year in each basin matches the observed
1980–2018 average. They use the same weights for every period and scenario, so the number of storms
can still change in a future climate. The return-period wind maps combine the wind fields of all the
storms, using these weights. Step 6 needs each storm's winds, so we will either save them or
calculate damage as each wind field is made.

[Lee et al. (2023)](https://doi.org/10.1029/2023EF003539) adjust each year's storm count in a basin
using the means and standard deviations of the observed and
historical simulated counts. For regional risk, they choose a set of lines, called gates, and apply
a factor at each one so that storms above 40 kt cross it as often as observed.

We will compare our maps with the ones Meiler et al. (2026) published
([data](https://doi.org/10.5061/dryad.qfttdz0vz)), which show the winds for six return periods
(10 to 1,000 years). [Meiler et al. (2025)](https://doi.org/10.1126/sciadv.adn4607) break down the
uncertainty in future tropical-cyclone risk estimates by source.

### 6. Damage (not started)

We will apply the damage curve to each storm's peak wind at each location. In CLIMADA, the curve
gives the share of value lost, which is multiplied by the value at that location to get the damage
([Aznar-Siguan and Bresch 2019](https://doi.org/10.5194/gmd-12-3085-2019)). CLIMADA then combines
the damage in two ways:

- **Across storms, for average annual damage at each location.** Each storm's damage is weighted by
  how often the storm occurs.
- **Across locations, for each storm's total damage.** Together with how often each storm occurs,
  the totals show how often regional damage of a given size occurs. The return-period maps can't
  give this, because the 100-year winds at different locations may come from different storms.

How often each storm occurs includes any frequency correction from step 5. The damage curve is not
yet chosen.

## Status and open questions

### The public-settings run against observations

Where the ERA5 run with the public code's settings stands against IBTrACS
([intensity.ipynb](intensity.ipynb), [landfall.ipynb](landfall.ipynb)):

- On the US Atlantic and Gulf coasts, by the first-crossing rule and without the scaling to the
  observed North Atlantic storm count, the run makes 0.88 of the observed landfalls at 34 kt and
  above, 0.59 at hurricane strength (64 kt) and 0.66 at major-hurricane strength (96 kt). The
  hurricane total over 1981–2019 lies above the 5th–95th percentile band of Poisson noise around the
  run's expected count (31.4 against 53 observed), however the wind near landfall is read; the major
  total lies inside it.
  Normalized to the observed total, the run's landfalls are distributed as observed in each coastal
  region with more than 5 observed landfalls (Emanuel's K′ of 1). By the test of Lee
  et al. (2018) the run makes too few landfalls on the Atlantic coast. The hurricane shortfall is larger in 1981–1999 than in 2000–2019
  ([landfall.ipynb](landfall.ipynb)).
- At hurricane and major strength the run spends too little time in the Philippine Sea, the North
  Atlantic tropics and the Caribbean: at 96 kt, 0.27, 0.56 and 0.35 of the observed time.
- It spends far too long at hurricane strength at high latitudes: 13.2 times the observed time
  south of 30°S and 7.4 times north of 35°N in the western Pacific.
- Our runs make more storms in 2000–2019 than in 1981–1999. Storms reaching 34 kt rise by a factor
  of 1.145 from 1981–1997 to 2000–2019 with the public settings, while IBTrACS changes by 0.991. Our
  ERA5 TCGI steps up around 1998–2000: its 2000–2019 mean is 1.233 times its 1981–1997 mean. PI
  carries most of the step, with a smaller part from humidity
  ([genesis-index.ipynb](genesis-index.ipynb), section 5).

In UKESM1-0-LL, US Atlantic and Gulf hurricane landfalls in 2081–2100 are 0.64 of those in
1995–2014 with TCGI-CRH and 0.31 with TCGI-SD ([cmip.ipynb](cmip.ipynb)). The UKESM runs use the
public code's settings, as the ERA5 run above does.

### The public-settings run against the CHAZ team's tracks

[tracks.ipynb](tracks.ipynb) compares them:

- **Tracks.** They cross the US coast about as often as ours. Of our members that reach 34 kt in the North Atlantic, 38.2% have tracks
  that cross the US coast, against 37.2% of theirs.
- **Intensity.** Scaled to the same number of North Atlantic storms, our run makes 1.30
  times the CHAZ team's US hurricane landfalls. Of the members whose track crosses the US coast, the
  intensity model has stopped 35.5% of theirs before the crossing, so they carry no wind there,
  against 26.3% of ours. Over open water after their peak, theirs weaken 0.5 to 0.8 kt per 12 hours
  faster. Neither the diagonal steering noise their tracks are consistent with nor the 300 km land
  mean explains this (sections 1–3 of the notebook).

### What the intensity model was fit on

[fit-match.ipynb](fit-match.ipynb) compares the run with the public code's settings with the
predictors stored in the tutorial's observed-track file. Refitting the coefficients on those
predictors for 1982–1998 reproduces the shipped ones. This refit is only a check and is separate
from the `--intensity refit` option. It shows which normalization and land-change end the fit used.
The 0.5° land average follows Lee et al. (2016), with our own mask. Leaving zeros out of the PI
average brings it much closer to the stored values, but we don't know exactly how the fit averaged
PI.

The normalization file holds the means and standard deviations that scale the predictors and the
12-hour wind change. The model has one regression over water and another for steps near land. The
land change is the change in the land value along the track, and only the land regression uses it.

| Setting | Public code | Closer to the fit (our ERA5 default) | What the checks show |
|---|---|---|---|
| Normalization file | `coefficient_meanstd.nc` | `observed_data.nc` (`--normalization training`) | the 1982–1998 refit reproduces the means and standard deviations in `observed_data.nc`, but not those in `coefficient_meanstd.nc` |
| PI average within 500 km of the storm | includes cells where PI is 0 | leaves them out unless every cell is 0 (`--pi nonzero`) | where only some cells are 0 and land is nearby, the mean gap to the stored PI for 1982–2012 falls from 40 to 4 kt; where every cell is 0 (259 positions), both averages are 0 but the stored PI averages 99 kt |
| Land value (ocean is -1, land is 0) | the 2° cell the storm is in | the average within 300 km over 0.5° cells (`--land half`) | near land in 1999–2012, the mean gap to the stored values falls from 0.209 to 0.010 |
| End of the land change | 6 hours after the 12-hour step | the end of the step (`--landchange step`) | ending it with the step reproduces the shipped land coefficients, but ending it 6 hours later doesn't |

Together, the four changes lower the 12-hour prediction error (RMSE) for 1999–2012, after the
refit's years, from 8.68 to 8.34 kt overall. Over steps where the stored land values call for the
land regression, they lower it from 12.03 to 10.63 kt. The mean error over all steps goes from -0.07
to -0.22 kt. Over land steps it falls from 3.57 to 0.01 kt, but that leaves out each track's last
land step, which we can't score the public settings on. Including those steps, it is 0.67 kt with
all four changes.

Our three runs in the next table have the same tracks and differ only in the intensity model. The
results are for 1981–2019 unless marked. US landfalls are per year, scaled to the observed North
Atlantic storm count:

| | Public code | `observed_data.nc` only | All four changes | CHAZ team | Observed |
|---|---|---|---|---|---|
| US hurricane landfalls | 0.815 | 0.612 | 0.766 | 0.628 | 1.359 |
| US major-hurricane landfalls | 0.171 | 0.114 | 0.174 | 0.124 | 0.256 |
| US landfalls, ≥34 kt | 2.741 | 2.348 | 2.457 | 2.219 | 3.077 |
| Storms a year worldwide, ≥34 kt | 85.0 | 95.7 | 92.5 | 88.1 | 88.6 |
| Hurricane time south of 30°S, × observed | 13.2 | 10.1 | 10.3 | 5.8 | 1 |
| Among North Atlantic members that reach 34 kt and whose track crosses the US coast, share whose wind ends first | 0.263 | 0.333 | 0.320 | 0.355 | – |
| Wind 12 hours after a hurricane landfall ÷ wind at the first hour on land (median, members that still have wind) | 0.835 | 0.782 | 0.790 | 0.748 | 0.627 |
| Mean (median) \|t\| over 39 counts, 2000–2019 | 0.638 (0.419) | 0.551 (0.514) | 0.479 (0.460) | 0.565 (0.560) | – |

The t statistic, from Lee et al. (2018), is the simulated minus observed mean in pooled standard
deviations, so a smaller |t| is closer to observed. We added |t| to
the comparison in fit-match.ipynb after seeing the other results for the run with `--pi nonzero` and
`observed_data.nc`, but before the run with all four changes.

- **US landfalls.** With all four changes, US hurricane landfalls fall further below observed, and
  they fall in each of the 10 sets of tracks. As fractions of observed, US landfalls at 34 kt and
  above go from 0.89 with the public code's settings to 0.80 with all four changes (0.72 for the CHAZ
  team's tracks), and US hurricane landfalls from 0.60 to 0.56 (0.46). Major landfalls stay about
  the same. fit-match.ipynb also has a run with only `--pi nonzero`, and one with
  `--pi nonzero` and `observed_data.nc`. Across its five runs, US hurricane landfalls range from 0.61
  a year (`observed_data.nc` only) to 0.92 (`--pi nonzero` only), and none removes the shortfall. We
  don't know its cause.
- **Other results.** Together, the four changes reduce hurricane time at high latitudes, but it is
  still far above observed. The number of storms worldwide goes from 3.6 a year below observed to
  3.9 above. For 2000–2019, the mean |t| improves but the median gets worse. For 1981–2019, both
  improve.
- **Why we use all four.** They bring the inputs closer to the fit and lower the prediction
  error, even though US hurricane landfalls fall further below observed. We don't choose settings by
  which run has the most landfalls. The run with 0.92 a year uses `coefficient_meanstd.nc`, which
  doesn't match the fit. The four changes don't match the fit exactly either: our 0.5° mask probably
  differs from the fit's, and leaving out zero PI is only an approximation.
- **The CHAZ team's settings.** These results don't show which settings the team used. With
  `observed_data.nc` alone, our run makes about as many US hurricane landfalls as theirs, but has more
  storms worldwide and more hurricane time south of 30°S. Another run, with the ERA5-built
  normalization, also makes about as many (0.601; [tracks.ipynb](tracks.ipynb), section 5). That
  normalization includes the cells where PI is 0, and we don't use it.

### Cost and caveats

An ERA5 run of 1981–2019, with 10 sets of tracks and 40 intensity members per track, costs about $0.30–0.40
on Coiled.

Caveats:

- **The counts behind the test.** Lee et al.'s measures are published, but the 39 counts we apply
  them to are our choice, as Emanuel (2025) says of his own metrics.
- **The seeding count.** The seeding ratio aims at 98.1 storms a year, which is every storm in the
  tutorial's track file over 1981–2005. Of these, 87.1 a year reach 34 kt; IBTrACS has 89.2 a year reaching 34 kt ([genesis-index.ipynb](genesis-index.ipynb), section 4). Emanuel (2025) calibrates his model to 85 storms a year
  worldwide and compares only storms whose peak exceeds 40 kt.
- **Intensity outside the North Atlantic.** Observed winds outside the North Atlantic and eastern
  Pacific are mostly satellite estimates, from JTWC or the regional agencies. Emanuel (2025) limits his
  tests of lifetime-maximum intensity and 6-hour intensity change to the North Atlantic for that
  reason. The counts of time at strength elsewhere in intensity.ipynb's test, and the high-latitude
  ratios above, rest on those estimates.
- **Reproducing the tracks.** The random seed alone doesn't determine a run's tracks. Each worker
  sets the seed and then loads its inputs, and the loading can draw from the same random generator
  that makes the steering noise. Our Coiled runs have matching tracks, but a run on another machine
  can make different storms. This needs to change before the final runs.
- **The end of a track.** Positions past a track's end hold land-mask values left over from the
  tracking step, and the intensity model can read them. On the track itself, this can directly
  change the wind at the last point of some tracks with `--landchange step`, or at the last two with
  `next`. The model can also calculate winds past the end. CHAZ uses those when it decides
  whether to keep a whole member (it must reach 35 kt early on and never exceed 300 kt), so the
  effect may go beyond the last points. We found this in the code and haven't measured the effect on
  our results, so we need to check it before the final runs.

### Open items and questions

Open:

- **US hurricane landfalls.** By every reading of the wind near landfall, the run's US hurricane
  landfalls fall short of observed beyond sampling noise; by Lee et al.'s test the Atlantic
  coast's shortfall is in frequency ([landfall.ipynb](landfall.ipynb)). The shortfall is larger in
  1981–1999, the years when our run also makes fewer storms, so the storm count should be
  understood before any correction. We tested weighting
  storms by where they first make landfall and how strong they are there, on a refit-basin run. It
  does not consistently improve US hurricane landfalls, so we don't use it
  ([landfall-weights.ipynb](landfall-weights.ipynb)).
- **Refit-basin.** We don't use it. Test it again only with a test declared in advance and run on new
  evidence, such as the coastal winds of step 5, or after the CHAZ team answers our question about
  its stored errors ([intensity.ipynb](intensity.ipynb)).
- **Coastal winds in the maps.** CLIMADA builds each wind field from the track's intensity
  interpolated between records, the same reading as the first-crossing rule, so the maps' coastal
  winds may carry the landfall shortfall. At step 5, compare CLIMADA's coastal winds from our CHAZ
  run with CLIMADA run the same way on IBTrACS (Meiler et al.'s maps, also from CHAZ through CLIMADA,
  cannot test this). If they fall short, the fix depends on the cause: for the 12-hourly
  interpolation, hold the wind at its last offshore value until the crossing; for CHAZ's weakening
  over land, change how it handles land.
- **Storm counts.** Whether the late-1990s rise in ERA5's PI, which carries the step in TCGI, is a
  change in the tropical oceans or in ERA5, and how much the step moves the tests that fit on one
  half of 1981–2019 and score on the other.
- **Where storms form.** Once the intensity settings are chosen, test whether adjusting where CHAZ
  starts storms fixes the regional errors.
- **SSP3-7.0 winds.** Another source for the daily winds (section 4).
- **Unphysical values after the bias correction.** We clip a corrected field at its physical bound.
  The public TCGI code (`cal_TCGI_v2_part2.ipynb`, step 3) replaces negative shear, PI and CRH with
  ERA5's monthly minimum and positive SD with its monthly maximum. In UKESM, corrected shear is
  negative in cells holding 3.6–5.6% of TCGI-CRH ([cmip.ipynb](cmip.ipynb), section 1), so the
  choice can move the index; follow the public code.
- **Questions for the CHAZ team.** The ERA5 track files they shared are dated June 2024, which
  may not be when the tracks were made.
  - Whether all 40 files come from one run with the same settings (we use them together), when it was made, and whether
    Meiler et al.'s wind fields or John et al.'s (2026) tests used it.
  - Whether they expect CHAZ to make this few US hurricane landfalls, and whether and how they correct
    for that before estimating risk. Scaled to the observed North Atlantic storm count, the shared
    set makes 0.46 of the observed number.
  - Which normalization file the shared ERA5 set used, and which they recommend for ERA5 runs today.
    The shipped coefficients go with the tutorial's `observed_data.nc`, but the tutorial notebooks
    use its `coefficient_meanstd.nc`. `CHAZvBeta` (part of the public code) reads a file of that name
    that `getMeanStd.py` builds from the forcing along the observed tracks.
  - Which tracks and forcing produced the tutorial's `coefficient_meanstd.nc`. Its mean translation
    speed is close to the speed `getMeanStd.py` recomputes. But its PI-minus-wind predictor (mean
    30 kt, standard deviation 70 kt) matches neither `observed_data.nc` (85 and 44) nor the
    ERA5-built normalization (76 and 44). The script reads five basin track files; the tutorial has
    three, without `bt_atl.nc` and `bt_sh.nc`.
  - How the fit averaged PI within 500 km, and whether their runs do the same. The public code
    includes missing cells as zeros. Leaving out the zeros is much closer to the stored values, but
    not where every cell is 0.
  - Which PI field, units, mask and averaging produced `PIWspd` in the shared ERA5 files, and
    whether the intensity model read those values. We checked one file, for 2017 only
    (this check isn't in a notebook). Its values
    are labelled m/s but match ours in knots. Near land they are generally higher than our average
    within 500 km of the storm, which is what our intensity model reads. Our PI fields and the
    tutorial's are 0 in cells their ocean mask excludes, and our average includes those zeros.
    Leaving them out brings the near-land averages much closer, but not to an exact match.
  - Whether that set's tracks are meant to continue past the end of the year and, if so, which
    year's forcing steers them and which year's supplies the intensity predictors. In the file we
    checked, some tracks continue into January, up to a month past the end of the year. Our code and
    the tutorial notebooks stop tracks when the year ends; the track loops in `CHAZvBeta` don't. Its
    predictor code reads the forcing of the year the storm formed.
  - What else produced the shared ERA5 set: the code version, the TCGI (coefficients, CRH or SD,
    shear level), the intensity coefficients, the stored errors the intensity model draws from, the
    land term, the steering covariance and the seeding ratio. With `observed_data.nc` our run brings more storms to 34 kt and keeps
    more hurricane time at high latitudes than that set.
  - Whether Lee et al. (2016)'s Table 2 near-land row is misprinted. A 1982–1998 refit on the
    tutorial's tracks reproduces `result_l.nc`, which matches the row's first six coefficients but
    not its last four.
  - Which shear level the TCGI coefficients were fit with: Camargo et al. (2025, supplement) give
    850–250 hPa, and Fosu et al. (2024) print 200–850 hPa for the same coefficients, as do Dirkes et
    al. (2023) for their reanalysis fits. We can reproduce the tutorial's 2017 TCGI only with 250
    hPa.
  - Which land term they use in production runs. Lee et al. (2016) fit on a 0.5° land mask averaged
    over 300 km; the public code overwrites its 300 km mean, over a 2° mask, with the 2° cell the
    storm is in. Also, whether the land change should end 6 hours after the 12-hour step, as it does
    in the public code, or at the end of the step, as it did in the fit.
  - How the per-track frequency parameter of John et al. (2026) is computed, and whether we can
    use it. It adjusts tracks to observed landfall statistics; we count landfalls on land and in
    four US coastal regions, not on gates ([landfall.ipynb](landfall.ipynb)).
  - How each climate model's normalization is built (Fosu et al. describe each model's tropical
    mean; the public code uses the observed tracks), and whether the genesis bias correction uses
    the ensemble-mean climatology, as Camargo et al. (2025) do, or the downscaled member's.
  - Whether the TCGI coefficients were fit with the 273.3 offset. The tutorial's TCGI uses it. Fosu et
    al. (2024) cite Dirkes et al. (2023) for the ERA5 index, but Dirkes et al. fit on 1980–2016 and
    the coefficients are for 1981–2010, and neither paper says how the saturated water vapour path
    was computed. And whether keeping the coefficients after the March 2026 change of the offset to
    273.15 in Yi Xia's code was intended. The offset moves the global TCGI by about 5%, which the
    seeding ratio absorbs.
  - Whether the 0.78 survival rate is meant to go with counting every storm in the track file, when
    the coefficients were fit to storms reaching tropical-storm strength.

## References

### CHAZ

- Lee, C.-Y., Tippett, M. K., Sobel, A. H., and Camargo, S. J. (2018). An environmentally forced
  tropical cyclone hazard model. _Journal of Advances in Modeling Earth Systems_, 10.
  [doi:10.1002/2017MS001186](https://doi.org/10.1002/2017MS001186)
- Lee, C.-Y., Tippett, M. K., Camargo, S. J., and Sobel, A. H. (2015). Probabilistic multiple
  linear regression modeling for tropical cyclone intensity. _Monthly Weather Review_, 143.
  [doi:10.1175/MWR-D-14-00171.1](https://doi.org/10.1175/MWR-D-14-00171.1)
- Lee, C.-Y., Tippett, M. K., Sobel, A. H., and Camargo, S. J. (2016). Autoregressive modeling for
  tropical cyclone intensity climatology. _Journal of Climate_, 29, 7815–7830.
  [doi:10.1175/JCLI-D-15-0909.1](https://doi.org/10.1175/JCLI-D-15-0909.1)
- Emanuel, K., Ravela, S., Vivant, E., and Risi, C. (2006). A statistical deterministic approach to
  hurricane risk assessment. _Bulletin of the American Meteorological Society_, 87.
  [doi:10.1175/BAMS-87-3-299](https://doi.org/10.1175/BAMS-87-3-299)
- Lee, C.-Y., Camargo, S. J., Sobel, A. H., and Tippett, M. K. (2020). Statistical–dynamical
  downscaling projections of tropical cyclone activity in a warming climate: two diverging genesis
  scenarios. _Journal of Climate_, 33, 4815–4834.
  [doi:10.1175/JCLI-D-19-0452.1](https://doi.org/10.1175/JCLI-D-19-0452.1)

Applications of CHAZ, read for how its output is corrected and evaluated:

- Sobel, A. H., et al. (2019). Tropical cyclone hazard to Mumbai in the recent historical climate.
  _Monthly Weather Review_, 147.
  [doi:10.1175/MWR-D-18-0419.1](https://doi.org/10.1175/MWR-D-18-0419.1)
- Lee, C.-Y., Sobel, A. H., Camargo, S. J., Tippett, M. K., and Yang, Q. (2022). New York State
  hurricane hazard: history and future projections. _Journal of Applied Meteorology and
  Climatology_, 61. [doi:10.1175/JAMC-D-21-0173.1](https://doi.org/10.1175/JAMC-D-21-0173.1)
- Lee, C.-Y., Sobel, A. H., Tippett, M. K., et al. (2023). Climate change signal in Atlantic
  tropical cyclones today and near future. _Earth's Future_, 11, e2023EF003539.
  [doi:10.1029/2023EF003539](https://doi.org/10.1029/2023EF003539)
- John, E. B., et al. (2026). Characterizing uncertainty in synthetic tropical cyclone hazard
  models for U.S. energy infrastructure resilience. _Environmental Research: Climate_, 5, 035015.
  [doi:10.1088/2752-5295/ae7202](https://doi.org/10.1088/2752-5295/ae7202)

### Genesis index and climate models

- Tippett, M. K., Camargo, S. J., and Sobel, A. H. (2011). A Poisson regression index for tropical
  cyclone genesis and the role of large-scale vorticity in genesis. _Journal of Climate_, 24,
  2335–2357. [doi:10.1175/2010JCLI3811.1](https://doi.org/10.1175/2010JCLI3811.1)
- Camargo, S. J., Tippett, M. K., Sobel, A. H., Vecchi, G. A., and Zhao, M. (2014). Testing the
  performance of tropical cyclone genesis indices in future climates using the HiRAM model.
  _Journal of Climate_, 27, 9171–9196.
  [doi:10.1175/JCLI-D-13-00505.1](https://doi.org/10.1175/JCLI-D-13-00505.1)
- Fosu, B., et al. (2024). Assessing future tropical cyclone risk using downscaled CMIP6
  projections. _Journal of Catastrophe Risk and Resilience_, 2.
  [doi:10.63024/dpva-2pa1](https://doi.org/10.63024/dpva-2pa1)
- Camargo, S. J., et al. (2025). Tropical cyclones and associated environmental fields in CMIP6
  models. _Journal of Climate_.
  [doi:10.1175/JCLI-D-24-0629.1](https://doi.org/10.1175/JCLI-D-24-0629.1)
- Dirkes, C. A., Wing, A. A., Camargo, S. J., and Kim, D. (2023). Process-oriented diagnosis of
  tropical cyclones in reanalyses using a moist static energy variance budget. _Journal of
  Climate_, 36, 5293–5317. [doi:10.1175/JCLI-D-22-0384.1](https://doi.org/10.1175/JCLI-D-22-0384.1)
- Xia, Y., et al. (2026). Dependence of global tropical cyclones on the tropical Pacific mean state
  in the HighResMIP models. _Journal of Climate_, 39, 1099–1118.
  [doi:10.1175/JCLI-D-25-0317.1](https://doi.org/10.1175/JCLI-D-25-0317.1)
- Gilford, D. M. (2021). pyPI (v1.3): tropical cyclone potential intensity calculations in Python.
  _Geoscientific Model Development_, 14.
  [doi:10.5194/gmd-14-2351-2021](https://doi.org/10.5194/gmd-14-2351-2021)
- Eyring, V., et al. (2016). Overview of the Coupled Model Intercomparison Project Phase 6 (CMIP6)
  experimental design and organization. _Geoscientific Model Development_, 9, 1937–1958.
  [doi:10.5194/gmd-9-1937-2016](https://doi.org/10.5194/gmd-9-1937-2016)

### Hazard maps and risk

- Emanuel, K. (2025). A framework for testing tropical cyclone hazard models. _Environmental
  Research: Climate_, 4, 025011.
  [doi:10.1088/2752-5295/add9ba](https://doi.org/10.1088/2752-5295/add9ba)
- Meiler, S., et al. (2026). Global coastal wind hazard maps from the CHAZ tropical cyclone model.
  _Scientific Data_. [doi:10.1038/s41597-025-06452-0](https://doi.org/10.1038/s41597-025-06452-0)
- Meiler, S., et al. (2025). Navigating and attributing uncertainty in future tropical cyclone risk
  estimates. _Science Advances_, 11, eadn4607.
  [doi:10.1126/sciadv.adn4607](https://doi.org/10.1126/sciadv.adn4607)
- Aznar-Siguan, G., and Bresch, D. N. (2019). CLIMADA v1: a global weather and climate risk
  assessment platform. _Geoscientific Model Development_, 12, 3085–3097.
  [doi:10.5194/gmd-12-3085-2019](https://doi.org/10.5194/gmd-12-3085-2019)

### Data

- Hersbach, H., et al. (2020). The ERA5 global reanalysis. _Quarterly Journal of the Royal
  Meteorological Society_, 146, 1999–2049. [doi:10.1002/qj.3803](https://doi.org/10.1002/qj.3803)
- Knapp, K. R., Kruk, M. C., Levinson, D. H., Diamond, H. J., and Neumann, C. J. (2010). The
  International Best Track Archive for Climate Stewardship (IBTrACS). _Bulletin of the American
  Meteorological Society_, 91, 363–376.
  [doi:10.1175/2009BAMS2755.1](https://doi.org/10.1175/2009BAMS2755.1)

## Datasets

| Dataset | Used for | Source |
| --- | --- | --- |
| ERA5 | forcing, TCGI, PI | Copernicus Climate Data Store: [hourly on pressure levels](https://doi.org/10.24381/cds.bd0915c6), [monthly on pressure levels](https://doi.org/10.24381/cds.6860a573), [monthly on single levels](https://doi.org/10.24381/cds.f17050d7) |
| IBTrACS v04r01 | the regional genesis calibration and validation: main tracks at the 6-hourly synoptic times, with the US agencies' 1-minute maximum wind (`USA_WIND`), or where that is missing, the WMO agency's wind converted to a 1-minute wind as CLIMADA converts it. `USA_WIND` outside the North Atlantic and eastern Pacific comes mostly from JTWC, which often stops following a storm around extratropical transition. Some Southern Hemisphere storms have no `USA_WIND`. HURDAT's landfall records (`USA_RECORD` 'L') are the observed reference in landfall.ipynb | [NOAA NCEI](https://doi.org/10.25921/82ty-9e16) |
| CHAZ code | the model we port | [github.com/cl3225/CHAZ](https://github.com/cl3225/CHAZ) |
| TCGI code | how the saturation column water vapour is computed | [github.com/yixia23/TCGI](https://github.com/yixia23/TCGI) |
| CHAZ tutorial data | reference forcing and TCGI for 2017, the land masks, the intensity coefficients, and the observed tracks with their environment | [Zenodo 11631930](https://doi.org/10.5281/zenodo.11631930) (CC BY 4.0) |
| CMIP6 | climate-model forcing: daily 250 and 850 hPa winds, monthly winds, temperature, humidity, column water vapour, sea-level pressure and surface temperature; historical and SSP5-8.5 so far | [CMIP6 on AWS](https://registry.opendata.aws/cmip6/) (`s3://cmip6-pds`) |
| RAFT synthetic tracks | reproducing John et al.'s scores in north-atlantic.ipynb | [Zenodo 18879988](https://doi.org/10.5281/zenodo.18879988) |
| CHAZ wind hazard maps | comparison target | [Dryad](https://doi.org/10.5061/dryad.qfttdz0vz); code: [Zenodo 16058513](https://doi.org/10.5281/zenodo.16058513) |

Our inputs and outputs are in `s3://carbonplan-ocr/input/hurricane/chaz/`, which can be
read without AWS credentials (set `FSSPEC_S3_ANON=true`). `manifest.json` there lists each file's
source and checksum.

## Code and checks

| Module (`ocr.risks.hurricane`) | Step |
| --- | --- |
| `forcing` | ERA5 forcing for CHAZ |
| `tcgi` | genesis index and seeding ratio |
| `calibrate` | optional regional genesis calibration |
| `chaz` | the CHAZ port and its options, run on Coiled |
| `refit` | intensity regressions refit on the environment of a forcing data set (ERA5 so far) |
| `fit_checks` | what the shipped intensity coefficients were fit on (fit-match.ipynb) |
| `cmip`, `meanstd` | CMIP6 forcing, bias correction, intensity normalization |
| `landfall`, `intensity`, `tracks` | checks against IBTrACS in tracks.ipynb and landfall.ipynb: landfall, intensity changes over water, steering noise |
| `validate` | each run against IBTrACS around the globe, by year and realization (intensity.ipynb) |
| `skill` | the measures of Lee et al. (2018) and the skill tests of Emanuel (2025) |
| `report` | the North Atlantic metrics John et al. (2026) apply to CHAZ, for IBTrACS, RAFT and the CHAZ runs (north-atlantic.ipynb) |
| `reweight` | intensity members weighted by their first landfall (landfall-weights.ipynb) |
| `runaways` | intensity members whose wind grows without bound |
| `store`, `batch` | S3 cache with its manifest, Coiled jobs |

| Notebook | Checks |
| --- | --- |
| [forcing.ipynb](forcing.ipynb) | our ERA5 forcing against the tutorial's |
| [genesis-index.ipynb](genesis-index.ipynb) | our TCGI against the tutorial's, and the seeding ratio |
| [tracks.ipynb](tracks.ipynb) | our ERA5 CHAZ run against IBTrACS and the CHAZ team's tracks |
| [landfall.ipynb](landfall.ipynb) | five ways of counting US landfalls, against HURDAT's landfall records |
| [intensity.ipynb](intensity.ipynb) | the land and intensity options against IBTrACS around the globe, with the measures of Lee et al. (2018) |
| [fit-match.ipynb](fit-match.ipynb) | what the shipped intensity coefficients were fit on, and runs with inputs closer to it |
| [north-atlantic.ipynb](north-atlantic.ipynb) | Emanuel's tests on John et al.'s North Atlantic metrics, and a reproduction of their RAFT scores |
| [landfall-weights.ipynb](landfall-weights.ipynb) | weighting intensity members by first landfall, tested on held-out years |
| [cmip.ipynb](cmip.ipynb) | CHAZ on one CMIP6 model, UKESM1-0-LL |

# visitcheck

**Are the phenology dates in your records late?** A stage recorded on a
field visit is written down on the first visit that sees it. It began
earlier, at some point after the previous visit. `visitcheck` tells you,
from the records you already have, whether that matters for your data, and
if it does, how to train a model so that it does not inherit the delay.

It works for any archive that keeps the visits on which the stage was not
yet seen, with gaps of different widths: crop scouting, USA-NPN, NEON,
breeding trials. Reports made at one fixed interval, such as the weekly
USDA NASS Crop Progress, have a single gap width, so the check cannot be
run on them; training on the gap still applies.

## Install

```bash
pip install visitcheck                # the check
pip install "visitcheck[model]"       # plus a quick model, if you have none (scikit-learn)
pip install "visitcheck[xgboost]"     # plus training on the gap with XGBoost
```

## Use it

You need, for each plant or field, the visits and whether the stage was
seen on each, plus any model's predicted date for the same records.

```python
import pandas as pd
from visitcheck import brackets, check

visits = pd.read_csv('visits.csv')   # columns: plant, year, stage, doy, seen (0/1)
b = brackets(visits, unit='plant', season='year', stage='stage',
             day='doy', seen='seen')
b['pred'] = my_predictions          # your model's predicted onset, same rows
print(check(b, 'pred', by='stage', groups='plant'))
```

Scouting records that only name the stage a field is in can be expanded
first with `from_stage_labels(visits, unit, season, day, label, order)`.

### USA-NPN and NEON files

A status and intensity file from the USA-NPN Phenology Observation Portal,
NEON plots included, is read as it is downloaded. No columns need naming:

```python
from visitcheck import brackets, from_npn

visits = from_npn(pd.read_csv('status_intensity_observation_data.csv'))
b = brackets(visits, 'plant', 'year', 'stage', 'doy', 'seen')
```

or from the command line:

```bash
visitcheck brackets status_intensity_observation_data.csv --npn -o brackets.csv
```

Reports of "uncertain" are left out, the season is the calendar year, and
the site of each plant is kept, so that `groups='site'` can be used in the
check.

No model yet? Give the inputs and the season column, and a quick one is
fitted for you, each season predicted from the others:

```bash
visitcheck brackets visits.csv --unit plant --season year --stage stage \
    --day doy --seen seen -o brackets.csv
# add your input columns to brackets.csv, then:
visitcheck check brackets.csv --features gdd_mar chill_jan latitude \
    --season year --by stage
```

## What the result means

For each stage the visit check fits one straight line: the model's error against
the recorded date, against the gap between the two visits.

| Slope | What it means | What to do |
|---|---|---|
| near 0 | a wider gap does not make the recorded date later: no lateness that grows with the gap, as when visits are timed to the stage | keep the recorded dates; do not train on the gap |
| near -0.5 | each extra day of gap makes the date about half a day later: visits followed a fixed schedule | train on the gap between visits |
| in between | a mix of the two | simulate both cases on your records before deciding |
| clearly above 0 | neither kind of visit does this; gaps of different kinds are pooled, for example some spanning a dormant season | split them and check again |

The output gives the slope, a 95% interval (resampling whole plants or
fields when `groups` is set), the number of records with both visits, and
the reading in words.

## Leave out gaps of another kind

A gap that spans a dormant season, or a lapse in monitoring, is not like
the others: the stage could not have begun anywhere in it with equal
chance. Pooled with ordinary gaps, such gaps flatten the line or even turn
it upward. Give the check an upper limit, `check(..., max_gap=30)` or
`--max-gap 30`, and look at the wide gaps apart.

## When the dates are late: train on the gap

The model still answers with one date. Only what it is taught changes:
"the stage began between day 80 and day 110" instead of "on day 110".

```python
from visitcheck import apply_floor, midpoint
from visitcheck.fit import fit_interval, predict_interval

y_mid = midpoint(b.lo, b.hi)                  # enough for even, two-sided gaps
lo = apply_floor(b.lo, b.hi, sowing_doy)      # records with one end need a floor
model, base = fit_interval(X, lo, b.hi)       # uneven or one-sided gaps
pred = predict_interval(model, base, X_new)
```

A record whose first visit already found the stage says only "before this
day". Give it a floor from outside the visits, a day before which the stage
cannot have begun: the sowing date for emergence, the start of the season a
stage is defined in. Without one, a model trained on such records can move
the onset far too early.

## Limits

- -0.5 is the value when the onset is equally likely anywhere in the gap.
  Real onsets need not be, so the two reference values are best found by
  simulating both kinds of visit on your own records.
- If your model's inputs can predict where wide gaps fall (some sites,
  some seasons), part of the delay is learned and the slope moves toward
  zero. The same simulation measures how much.
- The check sees lateness that grows with the gap. A delay that is the
  same behind every gap, a scout who always comes a week after the stage
  begins, leaves the line flat. In our simulations a delay of up to four
  days still left the recorded date the better label.
- The check reads the visits, not the model. A good model is not needed,
  only one that does not see the gap.

## Licence

MIT. If you use it, please cite the paper it comes from (in preparation).

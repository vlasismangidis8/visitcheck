"""From field visits to brackets.

A visit record says, for one plant or field on one day, whether a stage
was seen. The stage began after the last visit that did not see it and no
later than the first visit that did, so each record is a bracket (lo, hi]:

  interval  both ends known
  left      seen at the first visit: began before hi, lower end unknown
  right     never seen: began after lo, if at all
  none      no visits

`hi` is the date the stage is usually recorded as.
"""
import numpy as np
import pandas as pd

INF = np.inf


def _one(days, seen):
    yes = days[seen]
    if len(yes):
        hi = float(yes.min())
        before = days[~seen & (days < hi)]
        if len(before):
            return float(before.max()), hi, 'interval'
        return -INF, hi, 'left'
    if len(days):
        return float(days.max()), INF, 'right'
    return -INF, INF, 'none'


def brackets(visits, unit, season, stage, day, seen):
    """Build one bracket per unit, season and stage.

    visits  a table with one row per visit and stage
    unit    column naming the plant or field
    season  column naming the season or year
    stage   column naming the stage or phenophase
    day     column with the visit day (day of year, or day of season)
    seen    column, true where the stage was seen on that visit

    Returns unit, season, stage, lo, hi, censor and gap (hi - lo, for
    interval rows only).
    """
    v = visits[[unit, season, stage, day, seen]].copy()
    v[seen] = v[seen].astype(bool)
    out = []
    for key, g in v.groupby([unit, season, stage], sort=False):
        lo, hi, kind = _one(g[day].to_numpy(float), g[seen].to_numpy(bool))
        out.append((*key, lo, hi, kind))
    b = pd.DataFrame(out, columns=[unit, season, stage, 'lo', 'hi', 'censor'])
    b['gap'] = np.where(b.censor == 'interval', b.hi - b.lo, np.nan)
    return b


_NPN = {'plant': ('individual_id',),
        'stage': ('phenophase_description', 'phenophase_name', 'phenophase_id'),
        'date': ('observation_date',),
        'doy': ('day_of_year',),
        'seen': ('phenophase_status',)}


def from_npn(table, stage=None):
    """Visits from a status table of the USA National Phenology Network.

    Takes the status and intensity table as the Phenology Observation
    Portal or the data service of the USA-NPN gives it, NEON plots
    included, with its column names in upper or lower case (Individual_ID,
    Phenophase_Description, Observation_Date, Day_of_Year,
    Phenophase_Status, and Site_ID if present). Returns one row per report
    with the columns plant, year, stage, doy and seen (and site), ready
    for `brackets`:

        b = brackets(from_npn(table), 'plant', 'year', 'stage', 'doy', 'seen')

    Reports of "uncertain" (status -1) are left out. The season is the
    calendar year of the report. `stage` names another column to use for
    the phenophase.
    """
    cols = {str(c).lower(): c for c in table.columns}

    def pick(names, what, needed=True):
        for n in names:
            if n in cols:
                return cols[n]
        if needed:
            raise KeyError(f'no {what} column: expected one of {list(names)}')
        return None

    plant = pick(_NPN['plant'], 'plant')
    seen = pick(_NPN['seen'], 'status')
    stage = stage if stage is not None else pick(_NPN['stage'], 'phenophase')
    date = pick(_NPN['date'], 'date', needed=False)
    doy = pick(_NPN['doy'], 'day of year', needed=False)
    year = pick(('year', 'observation_year'), 'year', needed=False)
    if date is None and (doy is None or year is None):
        raise KeyError('no date column: expected observation_date, or '
                       'day_of_year together with year')
    when = pd.to_datetime(table[date], errors='coerce') if date is not None else None
    status = pd.to_numeric(table[seen], errors='coerce')
    out = pd.DataFrame({
        'plant': table[plant].to_numpy(),
        'year': (when.dt.year if when is not None
                 else pd.to_numeric(table[year], errors='coerce')).to_numpy(),
        'stage': table[stage].to_numpy(),
        'doy': (pd.to_numeric(table[doy], errors='coerce') if doy is not None
                else when.dt.dayofyear).to_numpy(),
        'seen': (status == 1).to_numpy()})
    site = pick(('site_id',), 'site', needed=False)
    if site is not None:
        out.insert(1, 'site', table[site].to_numpy())
    keep = status.isin([0, 1]).to_numpy() & out.year.notna().to_numpy() \
        & out.doy.notna().to_numpy()
    out = out[keep].reset_index(drop=True)
    out['year'] = out.year.astype(int)
    return out


def from_stage_labels(visits, unit, season, day, label, order):
    """Expand visits that record only the stage seen into yes/no per stage.

    Crop scouts usually write down the stage a field is in, not a yes or
    no for every stage. Given the stages in developmental `order`, a visit
    that saw stage k counts as having seen k and every earlier stage, and
    as not having seen any later one.
    """
    rank = {s: i for i, s in enumerate(order)}
    v = visits[[unit, season, day, label]].dropna(subset=[label]).copy()
    v = v[v[label].isin(rank)]
    v['_rank'] = v[label].map(rank)
    rows = []
    for s, i in rank.items():
        w = v[[unit, season, day, '_rank']].copy()
        w['stage'] = s
        w['seen'] = w['_rank'] >= i
        rows.append(w.drop(columns='_rank'))
    return pd.concat(rows, ignore_index=True)


def apply_floor(lo, hi, floor):
    """Give records with no lower end a floor: the earliest possible day.

    A floor comes from outside the visit record, for example the sowing
    date for crop emergence. Without one, a model trained on "before this
    day" can move the onset far too early. The floor is kept below hi.
    """
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    floor = np.broadcast_to(np.asarray(floor, float), lo.shape)
    open_ = ~np.isfinite(lo) & np.isfinite(floor)
    return np.where(open_, np.minimum(floor, hi - 1.0), lo)


def midpoint(lo, hi, recorded=None):
    """The middle of each bracket; the recorded date where there is none."""
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    two = np.isfinite(lo) & np.isfinite(hi)
    rec = hi if recorded is None else np.asarray(recorded, float)
    return np.where(two, (lo + hi) / 2.0, rec)

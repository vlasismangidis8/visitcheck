"""visitcheck: are phenology dates recorded on field visits late?

    from visitcheck import brackets, check
    b = brackets(visits, unit='plant', season='year', stage='phenophase',
                 day='doy', seen='seen')
    check(b.assign(pred=my_predictions), 'pred', by='phenophase')
"""
from .brackets import apply_floor, brackets, from_npn, from_stage_labels, midpoint
from .check import check, gap_slope, reading

__all__ = ['brackets', 'from_npn', 'from_stage_labels', 'apply_floor', 'midpoint',
           'check', 'gap_slope', 'reading']
__version__ = '0.1.0'

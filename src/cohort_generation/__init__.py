"""
A subpackage with the functions required to generate the cases and control
cohorts
"""

from .cases import genby_record_presence
from .controls import fixed_date, get_random_date_from_cases, get_random_visit

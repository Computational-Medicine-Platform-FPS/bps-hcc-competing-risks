"""
A registry of featurization functions that can be applied.
"""

from featurization.count import count_event

featurizers = {
    "count_event": count_event,
}

# %%

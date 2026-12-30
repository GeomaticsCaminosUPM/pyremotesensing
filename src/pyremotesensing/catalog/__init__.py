"""STAC catalogues.

Modules:
    client: open a catalogue with retries and signing.
    search: scenes by area, dates and cloud cover.
"""

from .client import EARTH_SEARCH_URL, PLANETARY_COMPUTER_URL, open_catalog, sign_href, sign_item
from .search import best_per_tile, search_items, seasonal_ranges

__all__ = [
    "EARTH_SEARCH_URL",
    "PLANETARY_COMPUTER_URL",
    "best_per_tile",
    "open_catalog",
    "search_items",
    "seasonal_ranges",
    "sign_href",
    "sign_item",
]

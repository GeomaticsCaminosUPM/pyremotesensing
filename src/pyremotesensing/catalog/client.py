"""STAC catalogue connection and asset signing.

The Planetary Computer signs asset addresses with short lived tokens. A subscription key is
optional and raises the rate limit. It is read from ``PC_SDK_SUBSCRIPTION_KEY``.
"""

from __future__ import annotations

import os

import planetary_computer
import pystac
import pystac_client
from pystac_client.stac_api_io import StacApiIO
from urllib3 import Retry

PLANETARY_COMPUTER_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
EARTH_SEARCH_URL = "https://earth-search.aws.element84.com/v1"
KEY_VARIABLE = "PC_SDK_SUBSCRIPTION_KEY"


def open_catalog(url: str = PLANETARY_COMPUTER_URL, retries: int = 5) -> pystac_client.Client:
    """Open a STAC API.

    Args:
        url: Address of the API.
        retries: Retries of a failed request, with growing pauses.

    Returns:
        The client. Items of the Planetary Computer come with signed assets.
    """
    retry = Retry(
        total=retries, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=None
    )
    modifier = None
    if url == PLANETARY_COMPUTER_URL:
        key = os.environ.get(KEY_VARIABLE)
        if key:
            planetary_computer.set_subscription_key(key)
        modifier = planetary_computer.sign_inplace
    return pystac_client.Client.open(url, modifier=modifier, stac_io=StacApiIO(max_retries=retry))


def sign_item(item: pystac.Item) -> pystac.Item:
    """Signed copy of an item. Addresses of other providers are unchanged.

    Args:
        item: STAC item.

    Returns:
        The item.
    """
    return planetary_computer.sign(item)


def sign_href(href: str) -> str:
    """Signed address of one asset.

    Args:
        href: Asset address.

    Returns:
        The address.
    """
    return planetary_computer.sign(href)

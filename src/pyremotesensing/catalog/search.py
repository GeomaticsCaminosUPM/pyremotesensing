"""Scene search by area, dates and cloud cover."""

from __future__ import annotations

import calendar
from collections.abc import Sequence
from datetime import datetime, timezone

import pystac
import pystac_client
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry


def seasonal_ranges(start_year: int, end_year: int, months: tuple[int, int] = (1, 12)) -> list[str]:
    """The same months of every year as date ranges.

    Args:
        start_year: First year.
        end_year: Last year.
        months: First and last month. A first month after the last one crosses the new year.

    Returns:
        STAC ``datetime`` strings.
    """
    first, last = months
    ranges = []
    for year in range(start_year, end_year + 1):
        end = year + (1 if first > last else 0)
        day = calendar.monthrange(end, last)[1]
        ranges.append(f"{year}-{first:02d}-01/{end}-{last:02d}-{day}")
    return ranges


def search_items(
    catalog: pystac_client.Client,
    collection: str,
    area: BaseGeometry | Sequence[float],
    dates: str | Sequence[str],
    max_cloud_cover: float | None = None,
    required_assets: Sequence[str] = (),
    excluded_platforms: Sequence[str] = (),
) -> list[pystac.Item]:
    """Scenes of a collection that touch an area.

    Args:
        catalog: STAC client.
        collection: Collection id.
        area: Geometry or (west, south, east, north), in EPSG:4326.
        dates: One STAC date range, or several.
        max_cloud_cover: Upper limit of ``eo:cloud_cover`` in percent.
        required_assets: Scenes without one of these are dropped.
        excluded_platforms: Platform names to drop, such as ``landsat-7``.

    Returns:
        Items sorted by date.
    """
    where = {"intersects": mapping(area)} if isinstance(area, BaseGeometry) else {"bbox": list(area)}
    query = {} if max_cloud_cover is None else {"query": {"eo:cloud_cover": {"lt": max_cloud_cover}}}
    items = []
    for date_range in [dates] if isinstance(dates, str) else dates:
        search = catalog.search(collections=[collection], datetime=date_range, **where, **query)
        for item in search.items():
            if str(item.properties.get("platform", "")).lower() in excluded_platforms:
                continue
            if all(a in item.assets for a in required_assets):
                items.append(item)
    oldest = datetime.min.replace(tzinfo=timezone.utc)
    items.sort(key=lambda i: i.datetime or oldest)
    return items


def _tile_of(item: pystac.Item) -> str:
    """Tile of a Sentinel-2 or Landsat item, else the item id."""
    properties = item.properties
    if "s2:mgrs_tile" in properties:
        return properties["s2:mgrs_tile"]
    if "landsat:wrs_path" in properties:
        return f"{properties['landsat:wrs_path']}/{properties['landsat:wrs_row']}"
    return item.id


def best_per_tile(items: Sequence[pystac.Item], per_tile: int = 1, limit: int | None = None) -> list[pystac.Item]:
    """The least cloudy scenes of every tile.

    Args:
        items: Scenes.
        per_tile: Scenes kept of each tile.
        limit: Upper number of scenes, none by default. A limit can leave tiles out.

    Returns:
        First the best scene of every tile, then the second ones, each sorted by cloud cover.
    """
    def cloud(item: pystac.Item) -> float:
        return item.properties.get("eo:cloud_cover", 100.0)

    tiles: dict[str, list[pystac.Item]] = {}
    for item in items:
        tiles.setdefault(_tile_of(item), []).append(item)
    for scenes in tiles.values():
        scenes.sort(key=cloud)
    out: list[pystac.Item] = []
    for rank in range(per_tile):
        out += sorted((s[rank] for s in tiles.values() if len(s) > rank), key=cloud)
    return out[:limit]

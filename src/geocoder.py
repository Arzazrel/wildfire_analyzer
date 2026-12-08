"""
Location resolution.

Two ways to define the Area Of Interest:
1. by place name      -> geocoded via OpenStreetMap Nominatim;
2. by raw coordinates -> parsed directly, no network needed.

Name geocoding is made robust with: an explicit timeout, one retry, an
optional country bias (Italy by default for this civil-protection use case),
and return of the canonical display name so the UI can confirm what was
actually matched.
"""

import time

from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError


_GEOCODER = Nominatim(user_agent="wildfire_analysis")


def location_to_coordinates(location_name, country_codes="it", retries=2):
    """
    Resolve a place name into (lat, lon, canonical_name).

    Args:
        location_name : str
        country_codes : str | None
                        ISO country bias (e.g. "it"). Set None to search worldwide.
        retries : int
                  Extra attempts on transient Nominatim timeouts.

    Returns:
        (float, float, str) : latitude, longitude, canonical display name.

    Raises:
        ValueError if the location cannot be resolved.
    """
    last_err = None
    for attempt in range(retries + 1):
        try:
            location = _GEOCODER.geocode(
                location_name,
                country_codes=country_codes,
                timeout=10,
                addressdetails=False,
            )
            if location is None and country_codes is not None:
                # Retry once without the country bias before giving up.
                location = _GEOCODER.geocode(location_name, timeout=10)

            if location is None:
                raise ValueError(
                    f"Location not found: '{location_name}'"
                )

            return location.latitude, location.longitude, location.address

        except (GeocoderTimedOut, GeocoderServiceError) as e:
            last_err = e
            time.sleep(2)

    raise ValueError(
        f"Geocoding service unavailable for '{location_name}': {last_err}"
    )


def parse_coordinates(text):
    """
    Parse a free-form 'lat, lon' (or 'lat lon') string into floats.
    Accepts commas or whitespace as separator. Validates ranges.

    Returns:
        (float, float) : latitude, longitude.

    Raises:
        ValueError on malformed input or out-of-range values.
    """
    
    cleaned = text.replace(",", " ").split()
    if len(cleaned) != 2:
        raise ValueError(
            "Expected two numbers: 'lat, lon' (e.g. '42.89, 11.62')."
        )

    try:
        lat = float(cleaned[0])
        lon = float(cleaned[1])
    except ValueError:
        raise ValueError("Coordinates must be numeric.")

    if not (-90.0 <= lat <= 90.0):
        raise ValueError("Latitude must be in [-90, 90].")
    if not (-180.0 <= lon <= 180.0):
        raise ValueError("Longitude must be in [-180, 180].")

    return lat, lon

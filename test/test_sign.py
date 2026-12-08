# test_sign.py

import requests

import planetary_computer

SEARCH_URL = (
    "https://planetarycomputer.microsoft.com/api/stac/v1/search"
)

payload = {
    "collections": ["sentinel-2-l2a"],
    "bbox": [11.5, 42.8, 11.7, 43.0],
    "limit": 1
}

r = requests.post(
    SEARCH_URL,
    json=payload
)

item = r.json()["features"][0]

href = item["assets"]["B04"]["href"]

print("ORIGINAL:")
print(href)

print()

signed = planetary_computer.sign(href)

print("SIGNED:")
print(signed)

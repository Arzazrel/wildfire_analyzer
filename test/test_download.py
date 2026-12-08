# test_download.py

import requests

SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"

payload = {
    "collections": ["sentinel-2-l2a"],
    "bbox": [11.5, 42.8, 11.7, 43.0],
    "limit": 1
}

r = requests.post(SEARCH_URL, json=payload)

item = r.json()["features"][0]

print("Scene:")
print(item["id"])

print()

print("B04 asset href:")
print(item["assets"]["B04"]["href"])

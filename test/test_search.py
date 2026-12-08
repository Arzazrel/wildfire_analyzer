# test_search.py

import requests

url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"

payload = {
    "collections": ["sentinel-2-l2a"],
    "bbox": [11.5, 42.8, 11.7, 43.0],
    "limit": 1
}

print("Sending request...")

r = requests.post(
    url,
    json=payload,
    timeout=60
)

print("Status:", r.status_code)

data = r.json()

print("Features:", len(data["features"]))

if data["features"]:
    print("First item:")
    print(data["features"][0]["id"])

from pystac_client import Client

print("Opening catalog...")

catalog = Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

print("Searching Sentinel-2...")

search = catalog.search(
    collections=["sentinel-2-l2a"],
    bbox=[11.5, 42.8, 11.7, 43.0],
    limit=5
)

items = list(search.items())

print("Found:", len(items))

for item in items:
    print(item.id)

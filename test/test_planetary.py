from pystac_client import Client
import planetary_computer

print("Opening catalog...")

catalog = Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

print("Searching Sentinel-2...")

search = catalog.search(
    collections=["sentinel-2-l2a"],
    bbox=[11.5, 42.8, 11.7, 43.0],
    limit=1
)

items = list(search.items())

print("Found items:", len(items))

if len(items) > 0:
    item = planetary_computer.sign(items[0])

    print("Item date:", item.datetime)

    print("Available assets:")
    print(item.assets.keys())

import pystac_client

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

collections = catalog.get_collections()

for c in collections:
    if "worldcover" in c.id.lower():
        print(c.id)

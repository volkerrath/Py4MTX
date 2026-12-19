"""
Fetch the BRGM harmonised 1:50,000 geological map (SCAN_H_GEOL50) for
the Annecy area as a georeferenced GeoTIFF via WMS.

Author:    Claude (Anthropic)
Generated: 2026-12-19
Note:      AI-generated code, not tested against the live service.
           Review before production use.
"""
from osgeo import gdal

gdal.UseExceptions()

SRC = (
    "WMS:https://geoservices.brgm.fr/geologie?"
    "SERVICE=WMS&VERSION=1.1.1&REQUEST=GetMap"
    "&LAYERS=SCAN_H_GEOL50&SRS=EPSG:4326&FORMAT=image/png"
    "&BBOX=6.00,45.75,6.35,46.00"   # lon_min, lat_min, lon_max, lat_max
)

gdal.Translate("annecy_geol50.tif", SRC, format="GTiff",
               #width=2100, height=1500)

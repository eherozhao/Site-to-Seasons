"""Where each city's addresses, parcels and LiDAR come from.

``CITIES`` is the per-city source table: the geocoder, the parcel layer, the
LiDAR, the CRS, the time zone, the planting style and the address format.
s2s.lookup reads it; nothing else here touches the network on import.

=========  ====================================  ===================================  =====================================  ===========
city       geocoder                              parcels                              LiDAR                                  CRS
=========  ====================================  ===================================  =====================================  ===========
seattle    King County address locator           King County parcels (PIN)            USGS 3DEP EPT WA_KingCo_1_2021         EPSG:2926
austin     City of Austin COA_Locator            TCAD parcels via City of Austin      USGS 3DEP EPT TX_Central_B1_2017       EPSG:2277
vancouver  BC Address Geocoder (DataBC)          City of Vancouver property parcels   LidarBC point cloud tiles (LAZ)        EPSG:26910
=========  ====================================  ===================================  =====================================  ===========

Vancouver's own 2022 LiDAR (opendata.vancouver.ca ``lidar-2022``) is listed
in the open-data portal, but its download host (webtransfer.vancouver.ca)
answers every scripted request with a browser challenge (HTTP 403), so the
province's LidarBC tiles of the same area (2025, 8 points/m², Open
Government Licence - British Columbia) are used instead. LidarBC tiles are
in NAD83(CSRS) / UTM 10N; the parcels come as WGS84 lon/lat. Both are taken
as EPSG:26910 without a datum shift, which moves them against each other by
about a metre at most: two pixels, well inside the 30 m and 300 m buffers.

Licences are in data/README.md and in each entry's ``licence``.
"""

from __future__ import annotations

from dataclasses import dataclass

from s2s import calendar


@dataclass(frozen=True)
class Service:
    name: str
    url: str
    licence: str
    note: str = ""


@dataclass(frozen=True)
class CitySource:
    key: str
    name: str
    region: str  # state or province
    country: str
    crs: str
    timezone: str
    style: str  # plants/styles/<style>.yaml
    geocoder: Service
    parcels: Service
    lidar: Service
    lidar_kind: str  # "ept" (Entwine, read by range requests) or "lidarbc" (whole LAZ tiles, cached)
    vertical_datum: str
    pin_field: str  # parcel property that becomes the site PIN
    pin_label: str
    address_example: str
    min_score: float  # the geocoder's 0-100 score to accept

    @property
    def sources(self) -> dict[str, str]:
        return {"locator": self.geocoder.url, "parcels": self.parcels.url, "lidar": self.lidar.url}

    @property
    def lidar_source(self) -> str:
        return f"{self.lidar.name}"

    @property
    def licences(self) -> dict[str, str]:
        return {"locator": self.geocoder.licence, "parcels": self.parcels.licence, "lidar": self.lidar.licence}


USGS_EPT = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{}/ept.json"

SEATTLE = CitySource(
    key="seattle",
    name="Seattle",
    region="WA",
    country="US",
    crs="EPSG:2926",
    timezone="America/Los_Angeles",
    style="pnw_woodland",
    geocoder=Service(
        "King County address locator (KingCo_ParcelAddress_locator)",
        "https://gismaps.kingcounty.gov/arcgis/rest/services/Address/KingCo_ParcelAddress_locator/GeocodeServer"
        "/findAddressCandidates",
        "King County GIS open data; attribution: King County GIS Center",
    ),
    parcels=Service(
        "King County parcels (KingCo_Parcels layer 0)",
        "https://gismaps.kingcounty.gov/arcgis/rest/services/Property/KingCo_Parcels/MapServer/0/query",
        "King County GIS open data; attribution: King County GIS Center and King County Assessor's Office",
    ),
    lidar=Service(
        "USGS 3DEP WA_KingCo_1_2021 (King County 2021 LiDAR)",
        USGS_EPT.format("WA_KingCo_1_2021"),
        "Public domain (USGS 3D Elevation Program)",
    ),
    lidar_kind="ept",
    vertical_datum="NAVD88",
    pin_field="PIN",
    pin_label="King County PIN",
    address_example="219 2nd Ave S, Seattle",
    min_score=95.0,
)

AUSTIN = CitySource(
    key="austin",
    name="Austin",
    region="TX",
    country="US",
    crs="EPSG:2277",
    timezone="America/Chicago",
    style="hill_country",
    geocoder=Service(
        "City of Austin address locator (Geocode/COA_Locator)",
        "https://maps.austintexas.gov/arcgis/rest/services/Geocode/COA_Locator/GeocodeServer/findAddressCandidates",
        "City of Austin public GIS service; no licence stated, used for lookup only (no data redistributed)",
    ),
    parcels=Service(
        "Travis Central Appraisal District parcels (EXTERNAL_tcad_parcel, published by the City of Austin)",
        "https://services.arcgis.com/0L95CJ0VTaxqcmED/ArcGIS/rest/services/EXTERNAL_tcad_parcel/FeatureServer/0/query",
        "TCAD parcel data published by City of Austin Communications and Technology Management; "
        "for informational purposes, no warranty; attribution: Travis Central Appraisal District",
    ),
    lidar=Service(
        "USGS 3DEP TX_Central_B1_2017 (Texas Central LiDAR 2017)",
        USGS_EPT.format("USGS_LPC_TX_Central_B1_2017_LAS_2019"),
        "Public domain (USGS 3D Elevation Program)",
    ),
    lidar_kind="ept",
    vertical_datum="NAVD88",
    pin_field="PID_10",
    pin_label="TCAD parcel ID (PID_10)",
    address_example="1600 E 6th St, Austin",
    min_score=95.0,
)

VANCOUVER = CitySource(
    key="vancouver",
    name="Vancouver",
    region="BC",
    country="CA",
    crs="EPSG:26910",
    timezone="America/Los_Angeles",
    style="pnw_woodland",
    geocoder=Service(
        "BC Address Geocoder (DataBC)",
        "https://geocoder.api.gov.bc.ca/addresses.json",
        "Open Government Licence - British Columbia; attribution: Province of British Columbia (DataBC)",
    ),
    parcels=Service(
        "City of Vancouver open data, property-parcel-polygons",
        "https://opendata.vancouver.ca/api/explore/v2.1/catalog/datasets/property-parcel-polygons/records",
        "Open Government Licence - Vancouver; attribution: City of Vancouver",
    ),
    lidar=Service(
        "LidarBC point cloud tiles (Province of British Columbia, 2025 acquisition where available)",
        "https://services6.arcgis.com/ubm4tcTYICKBpist/arcgis/rest/services/LiDAR_BC_S3_Public/FeatureServer/4/query",
        "Open Government Licence - British Columbia; attribution: Province of British Columbia (LidarBC)",
        note="City of Vancouver lidar-2022 (Open Government Licence - Vancouver) could not be downloaded: "
             "webtransfer.vancouver.ca returns HTTP 403 (browser challenge) to scripted requests",
    ),
    lidar_kind="lidarbc",
    vertical_datum="CGVD2013",
    pin_field="site_id",
    pin_label="City of Vancouver site_id",
    address_example="2290 W 4th Ave, Vancouver",
    min_score=90.0,
)

CITIES: dict[str, CitySource] = {c.key: c for c in (SEATTLE, AUSTIN, VANCOUVER)}
DEFAULT_CITY = "seattle"
assert all(c.timezone in calendar.TIMEZONES for c in CITIES.values())


class UnknownCity(ValueError):
    """A city tag that is not in CITIES."""


def city(tag: str | None) -> CitySource:
    """The source table entry for a city tag ("seattle", "Austin", ...)."""
    key = (tag or DEFAULT_CITY).strip().lower()
    if key not in CITIES:
        raise UnknownCity(f"unknown city {tag!r}; one of {sorted(CITIES)}")
    return CITIES[key]


def site_key(city_key: str, pin: str) -> str:
    """The cache directory name under data/raw/sites/: the PIN for Seattle
    (as the address lookup cached it), ``<city>-<PIN>`` elsewhere, so parcel numbers
    from different registries never collide."""
    return pin if city_key == SEATTLE.key else f"{city_key}-{pin}"

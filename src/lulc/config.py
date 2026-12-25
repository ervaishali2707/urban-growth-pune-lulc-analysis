"""Configuration, class definitions and output paths."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------
# Land-cover legend (shared by the classifier, maps, charts, dashboard, report)
# --------------------------------------------------------------------------
CLASS_IDS = [0, 1, 2, 3, 4]
CLASS_NAMES = {
    0: "Built-up area",
    1: "Vegetation / Forest",
    2: "Agricultural land",
    3: "Water bodies",
    4: "Barren land",
}
CLASS_SHORT = {0: "Built-up", 1: "Vegetation", 2: "Agriculture", 3: "Water", 4: "Barren land"}
CLASS_COLORS = {
    0: "#e31a1c",  # red
    1: "#1a9641",  # green
    2: "#ffe119",  # yellow
    3: "#1f78b4",  # blue
    4: "#8b5a2b",  # brown
}
NODATA_CLASS = 255
NODATA_FLOAT = -9999.0

# Spectral bands used (sensor-neutral names; the same six bands exist on Landsat 8/9 OLI and Sentinel-2 MSI)
#   name   Landsat 8/9 OLI      Sentinel-2 MSI
#   BLUE   band 2               B2
#   GREEN  band 3               B3
#   RED    band 4               B4
#   NIR    band 5               B8
#   SWIR1  band 6               B11
#   SWIR2  band 7               B12
BAND_ORDER = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]
BAND_LABELS = {
    "BLUE": "Blue", "GREEN": "Green", "RED": "Red",
    "NIR": "NIR", "SWIR1": "SWIR-1", "SWIR2": "SWIR-2",
}
STAC_ASSETS = {"BLUE": "blue", "GREEN": "green", "RED": "red", "NIR": "nir", "SWIR1": "swir16", "SWIR2": "swir22"}
LANDSAT_ASSETS = {"BLUE": "blue", "GREEN": "green", "RED": "red", "NIR": "nir08", "SWIR1": "swir16", "SWIR2": "swir22"}
FEATURE_ORDER = BAND_ORDER + ["NDVI", "NDWI", "NDBI"]

# Esri / Impact Observatory 10 m annual LULC legend -> project classes (None = unusable)
ESRI_TO_CLASS = {
    1: 3,    # Water             -> Water bodies
    2: 1,    # Trees             -> Vegetation / Forest
    4: 3,    # Flooded vegetation-> Water bodies (same treatment as WorldCover herbaceous wetland)
    5: 2,    # Crops             -> Agricultural land
    7: 0,    # Built area        -> Built-up area
    8: 4,    # Bare ground       -> Barren land
    11: 1,   # Rangeland         -> Vegetation / Forest (grass / scrub)
}

# ESA WorldCover legend -> project classes
WORLDCOVER_TO_CLASS = {
    10: 1,   # Tree cover        -> Vegetation / Forest
    20: 1,   # Shrubland         -> Vegetation / Forest
    30: 1,   # Grassland         -> Vegetation / Forest
    40: 2,   # Cropland          -> Agricultural land
    50: 0,   # Built-up          -> Built-up area
    60: 4,   # Bare / sparse veg -> Barren land
    80: 3,   # Permanent water   -> Water bodies
    90: 3,   # Herbaceous wetland-> Water bodies
}
WORLDCOVER_NAMES = {
    10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
    60: "Bare / sparse vegetation", 70: "Snow and ice", 80: "Permanent water bodies",
    90: "Herbaceous wetland", 95: "Mangroves", 100: "Moss and lichen",
}


def sensor_info(cfg: dict) -> dict:
    """Human-readable description of the sensor/backend used (drives titles, captions and report text)."""
    backend = cfg["satellite"]["backend"].lower()
    res = int(round(float(cfg["satellite"]["resolution"])))
    if backend == "landsat":
        return {"short": "Landsat 8/9", "long": "Landsat 8 / 9 OLI Collection 2 Level-2 surface reflectance",
                "product": "Landsat Collection 2 Level-2 (LaSRC surface reflectance)", "res": res,
                "bands": "Blue (OLI 2), Green (OLI 3), Red (OLI 4), NIR (OLI 5), SWIR-1 (OLI 6), SWIR-2 (OLI 7)",
                "mask": "QA_PIXEL", "source": "Microsoft Planetary Computer (USGS Landsat Collection 2 Level-2)"}
    return {"short": "Sentinel-2", "long": "Sentinel-2 MSI Level-2A surface reflectance",
            "product": "Sentinel-2 L2A (Sen2Cor)", "res": res,
            "bands": "Blue (B2), Green (B3), Red (B4), NIR (B8), SWIR-1 (B11), SWIR-2 (B12)",
            "mask": "SCL", "source": "Earth Search (Element 84) / Google Earth Engine"}


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["years"] = sorted(int(y) for y in cfg["periods"])
    cfg["periods"] = {int(k): v for k, v in cfg["periods"].items()}
    return cfg


class Paths:
    """All input/output locations in one place."""

    def __init__(self, root: Path = ROOT):
        self.root = root
        try:
            self.slug = str(load_config()["project"].get("slug", "study"))
        except Exception:
            self.slug = "study"
        self.data = root / "data"
        self.cache = self.data / "cache"
        self.boundary_dir = self.data / "boundary"
        self.reference_dir = self.data / "reference"
        self.logs = root / "logs"
        self.out = root / "outputs"
        self.satellite = self.out / "satellite_images"
        self.preprocessed = self.out / "preprocessed"
        self.indices = self.out / "indices"
        self.classified = self.out / "classified_maps"
        self.change = self.out / "change_detection"
        self.stats = self.out / "statistics"
        self.accuracy = self.out / "accuracy"
        self.reports = self.out / "reports"
        self.figures = self.out / "figures"
        self.models = self.out / "models"
        self.training = self.out / "training_data"
        self.web = self.out / "web_overlays"
        self.intermediate = self.out / "intermediate"
        self.status_file = self.out / "pipeline_status.json"
        self.meta_file = self.out / "run_metadata.json"
        self.boundary_geojson = self.boundary_dir / f"{self.slug}_study_area.geojson"
        self.grid_json = self.cache / "grid.json"

    def make_all(self) -> None:
        for p in [self.data, self.cache, self.boundary_dir, self.reference_dir, self.logs, self.out,
                  self.satellite, self.preprocessed, self.indices, self.classified, self.change,
                  self.stats, self.accuracy, self.reports, self.figures, self.models,
                  self.training, self.web, self.intermediate]:
            p.mkdir(parents=True, exist_ok=True)

    # file helpers --------------------------------------------------------
    def composite(self, y): return self.satellite / f"{self.slug}_{y}.tif"
    def preproc(self, y): return self.preprocessed / f"preprocessed_{y}.tif"
    def index(self, name, y): return self.indices / f"{name.lower()}_{y}.tif"
    def lulc_tif(self, y): return self.classified / f"lulc_{y}.tif"
    def lulc_png(self, y): return self.classified / f"lulc_{y}.png"
    def obs_count(self, y): return self.intermediate / f"valid_observations_{y}.tif"

    @property
    def report_pdf(self) -> Path:
        return self.reports / f"{self.slug.capitalize()}_LULC_Change_Detection_Report.pdf"

import type {
  FillLayerSpecification,
  GeoJSONSourceSpecification,
  LineLayerSpecification,
  RasterLayerSpecification,
  RasterSourceSpecification,
} from "maplibre-gl";

import type { FootprintGeometry, Position } from "../api";

export const MAP_IDS = {
  osmSource: "osm-source",
  osmLayer: "osm-layer",
  satelliteSource: "satellite-source",
  satelliteLayer: "satellite-layer",
  imagerySource: "imagery-source",
  imageryLayer: "imagery-layer",
  classSource: "class-source",
  classLayer: "class-layer",
  confidenceSource: "confidence-source",
  confidenceLayer: "confidence-layer",
  footprintSource: "candidate-footprint-source",
  footprintFillLayer: "candidate-footprint-fill",
  footprintCasingLayer: "candidate-footprint-casing",
  footprintLineLayer: "candidate-footprint-line",
} as const;

export function osmRasterSource(): RasterSourceSpecification {
  return {
    type: "raster",
    tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
    tileSize: 256,
    attribution: "© OpenStreetMap contributors",
  };
}

export function satelliteRasterSource(tileUrl: string): RasterSourceSpecification {
  return { type: "raster", tiles: [tileUrl], tileSize: 256 };
}

export function imageryRasterSource(tileUrl: string): RasterSourceSpecification {
  return { type: "raster", tiles: [tileUrl], tileSize: 256 };
}

export function rasterLayer(
  id: string,
  source: string,
  opacity = 1,
  visible = true,
): RasterLayerSpecification {
  return {
    id,
    type: "raster",
    source,
    layout: { visibility: visible ? "visible" : "none" },
    paint: { "raster-opacity": opacity },
  };
}

export function classTileUrl(
  run: string,
  visibleClassNames: readonly string[],
  allClassNames: readonly string[],
): string {
  const base = `/api/runs/${encodeURIComponent(run)}/tiles/class/{z}/{x}/{y}.png`;
  const allVisible =
    visibleClassNames.length === allClassNames.length &&
    allClassNames.every((name) => visibleClassNames.includes(name));
  if (allVisible || visibleClassNames.length === 0) return base;
  return `${base}?classes=${visibleClassNames.map(encodeURIComponent).join(",")}`;
}

export function confidenceTileUrl(run: string): string {
  return `/api/runs/${encodeURIComponent(run)}/tiles/confidence/{z}/{x}/{y}.png`;
}

export function rasterTileSource(tileUrl: string): RasterSourceSpecification {
  return { type: "raster", tiles: [tileUrl], tileSize: 256 };
}

export function footprintSource(geometry: FootprintGeometry): GeoJSONSourceSpecification {
  return {
    type: "geojson",
    data: {
      type: "Feature",
      geometry,
      properties: {},
    },
  };
}

export function footprintLayers(accentColor: string): {
  fill: FillLayerSpecification;
  casing: LineLayerSpecification;
  line: LineLayerSpecification;
} {
  return {
    fill: {
      id: MAP_IDS.footprintFillLayer,
      type: "fill",
      source: MAP_IDS.footprintSource,
      paint: { "fill-color": accentColor, "fill-opacity": 0.08 },
    },
    casing: {
      id: MAP_IDS.footprintCasingLayer,
      type: "line",
      source: MAP_IDS.footprintSource,
      paint: { "line-color": "#ffffff", "line-width": 5, "line-opacity": 0.95 },
    },
    line: {
      id: MAP_IDS.footprintLineLayer,
      type: "line",
      source: MAP_IDS.footprintSource,
      paint: { "line-color": accentColor, "line-width": 3 },
    },
  };
}

function exteriorRing(geometry: FootprintGeometry): Position[] {
  return geometry.type === "Polygon"
    ? geometry.coordinates[0] ?? []
    : geometry.coordinates[0]?.[0] ?? [];
}

export function footprintCentroid(geometry: FootprintGeometry): [number, number] | null {
  const ring = exteriorRing(geometry);
  if (ring.length === 0) return null;
  const isClosed =
    ring.length > 1 &&
    ring[0][0] === ring[ring.length - 1][0] &&
    ring[0][1] === ring[ring.length - 1][1];
  const coordinates = isClosed ? ring.slice(0, -1) : ring;
  if (coordinates.length === 0) return null;
  const [longitude, latitude] = coordinates.reduce(
    ([longitudeSum, latitudeSum], position) => [
      longitudeSum + position[0],
      latitudeSum + position[1],
    ],
    [0, 0],
  );
  return [longitude / coordinates.length, latitude / coordinates.length];
}

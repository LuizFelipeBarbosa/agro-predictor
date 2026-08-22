import { Map as MapLibreMap, type RasterTileSource } from "maplibre-gl";
import { useEffect, useMemo, useRef, useState } from "react";

import type { CandidateResponse, CatalogEntryResponse } from "../api";
import {
  MAP_IDS,
  classTileUrl,
  confidenceTileUrl,
  footprintCentroid,
  footprintLayers,
  footprintSource,
  imageryRasterSource,
  osmRasterSource,
  rasterLayer,
  rasterTileSource,
  satelliteRasterSource,
} from "./layers";

interface LabelMapProps {
  run: string;
  candidate: CandidateResponse | null;
  classes: CatalogEntryResponse[];
  visibleClassNames: string[];
  classLayerVisible: boolean;
  confidenceLayerVisible: boolean;
  opacity: number;
  imageryTilesUrl: string | null;
}

type BaseLayer = "street" | "satellite";

export default function LabelMap({
  run,
  candidate,
  classes,
  visibleClassNames,
  classLayerVisible,
  confidenceLayerVisible,
  opacity,
  imageryTilesUrl,
}: LabelMapProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const [mapReady, setMapReady] = useState(false);
  const [baseLayer, setBaseLayer] = useState<BaseLayer>("street");
  const satelliteUrl = (import.meta.env.VITE_SATELLITE_XYZ_URL as string | undefined)?.trim();
  const allClassNames = useMemo(() => classes.map((entry) => entry.name), [classes]);
  const classUrl = classTileUrl(run, visibleClassNames, allClassNames);

  useEffect(() => {
    if (!containerRef.current) return;
    const map = new MapLibreMap({
      container: containerRef.current,
      style: { version: 8, sources: {}, layers: [] },
      center: [-54, -15],
      zoom: 4,
    });
    mapRef.current = map;

    const handleLoad = () => {
      map.addSource(MAP_IDS.osmSource, osmRasterSource());
      map.addLayer(rasterLayer(MAP_IDS.osmLayer, MAP_IDS.osmSource));
      if (satelliteUrl) {
        map.addSource(MAP_IDS.satelliteSource, satelliteRasterSource(satelliteUrl));
        map.addLayer(
          rasterLayer(MAP_IDS.satelliteLayer, MAP_IDS.satelliteSource, 1, false),
        );
      }
      setMapReady(true);
    };
    map.on("load", handleLoad);

    return () => {
      map.off("load", handleLoad);
      map.remove();
      mapRef.current = null;
    };
  }, [satelliteUrl]);

  useEffect(() => {
    const map = mapRef.current;
    if (!mapReady || !map) return;
    map.setLayoutProperty(
      MAP_IDS.osmLayer,
      "visibility",
      baseLayer === "street" ? "visible" : "none",
    );
    if (satelliteUrl && map.getLayer(MAP_IDS.satelliteLayer)) {
      map.setLayoutProperty(
        MAP_IDS.satelliteLayer,
        "visibility",
        baseLayer === "satellite" ? "visible" : "none",
      );
    }
  }, [baseLayer, mapReady, satelliteUrl]);

  useEffect(() => {
    const map = mapRef.current;
    if (!mapReady || !map) return;
    if (!imageryTilesUrl) {
      if (map.getLayer(MAP_IDS.imageryLayer)) map.removeLayer(MAP_IDS.imageryLayer);
      if (map.getSource(MAP_IDS.imagerySource)) map.removeSource(MAP_IDS.imagerySource);
      return;
    }

    const source = map.getSource(MAP_IDS.imagerySource) as RasterTileSource | undefined;
    if (source) {
      source.setTiles([imageryTilesUrl]);
    } else {
      map.addSource(MAP_IDS.imagerySource, imageryRasterSource(imageryTilesUrl));
    }
    if (!map.getLayer(MAP_IDS.imageryLayer)) {
      const layer = rasterLayer(MAP_IDS.imageryLayer, MAP_IDS.imagerySource);
      if (map.getLayer(MAP_IDS.classLayer)) {
        map.addLayer(layer, MAP_IDS.classLayer);
      } else {
        map.addLayer(layer);
      }
    }
  }, [imageryTilesUrl, mapReady]);

  useEffect(() => {
    const map = mapRef.current;
    if (!mapReady || !map || !run) return;
    const source = map.getSource(MAP_IDS.classSource) as RasterTileSource | undefined;
    if (source) {
      source.setTiles([classUrl]);
    } else {
      map.addSource(MAP_IDS.classSource, rasterTileSource(classUrl));
      map.addLayer(
        rasterLayer(MAP_IDS.classLayer, MAP_IDS.classSource, opacity, classLayerVisible),
      );
    }
    map.setPaintProperty(MAP_IDS.classLayer, "raster-opacity", opacity);
    map.setLayoutProperty(
      MAP_IDS.classLayer,
      "visibility",
      classLayerVisible && visibleClassNames.length > 0 ? "visible" : "none",
    );
  }, [classLayerVisible, classUrl, mapReady, opacity, run, visibleClassNames.length]);

  useEffect(() => {
    const map = mapRef.current;
    if (!mapReady || !map || !run) return;
    const tileUrl = confidenceTileUrl(run);
    const source = map.getSource(MAP_IDS.confidenceSource) as RasterTileSource | undefined;
    if (source) {
      source.setTiles([tileUrl]);
    } else {
      map.addSource(MAP_IDS.confidenceSource, rasterTileSource(tileUrl));
      map.addLayer(
        rasterLayer(
          MAP_IDS.confidenceLayer,
          MAP_IDS.confidenceSource,
          opacity,
          confidenceLayerVisible,
        ),
      );
    }
    map.setPaintProperty(MAP_IDS.confidenceLayer, "raster-opacity", opacity);
    map.setLayoutProperty(
      MAP_IDS.confidenceLayer,
      "visibility",
      confidenceLayerVisible ? "visible" : "none",
    );
  }, [confidenceLayerVisible, mapReady, opacity, run]);

  useEffect(() => {
    const map = mapRef.current;
    if (!mapReady || !map) return;
    for (const layerId of [
      MAP_IDS.footprintLineLayer,
      MAP_IDS.footprintCasingLayer,
      MAP_IDS.footprintFillLayer,
    ]) {
      if (map.getLayer(layerId)) map.removeLayer(layerId);
    }
    if (map.getSource(MAP_IDS.footprintSource)) map.removeSource(MAP_IDS.footprintSource);
    if (!candidate) return;

    const accent =
      classes.find((entry) => entry.name === candidate.predicted_label)?.color ?? "#9ca3af";
    map.addSource(MAP_IDS.footprintSource, footprintSource(candidate.footprint));
    const layers = footprintLayers(accent);
    map.addLayer(layers.fill);
    map.addLayer(layers.casing);
    map.addLayer(layers.line);
    map.flyTo({
      center: footprintCentroid(candidate.footprint) ?? [candidate.longitude, candidate.latitude],
      zoom: 14,
    });
  }, [candidate?.id, classes, mapReady]);

  return (
    <div className="label-map-shell">
      <div ref={containerRef} className="label-map" aria-label="Candidate map" />
      {satelliteUrl ? (
        <div className="base-switcher" role="group" aria-label="Base layer">
          <button
            type="button"
            className={baseLayer === "street" ? "active" : ""}
            onClick={() => setBaseLayer("street")}
          >
            Street
          </button>
          <button
            type="button"
            className={baseLayer === "satellite" ? "active" : ""}
            onClick={() => setBaseLayer("satellite")}
          >
            Satellite
          </button>
        </div>
      ) : null}
    </div>
  );
}

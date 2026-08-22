type Listener = () => void;

class RasterSourceStub {
  tiles: string[];

  constructor(tiles: string[] = []) {
    this.tiles = tiles;
  }

  setTiles(tiles: string[]) {
    this.tiles = tiles;
  }
}

export class Map {
  private readonly container: HTMLElement;
  private readonly listeners = new globalThis.Map<string, Set<Listener>>();
  private readonly sources = new globalThis.Map<string, unknown>();
  private readonly layers = new globalThis.Map<string, unknown>();

  constructor(options: { container: HTMLElement | string }) {
    this.container =
      typeof options.container === "string"
        ? document.getElementById(options.container) ?? document.createElement("div")
        : options.container;
    queueMicrotask(() => this.emit("load"));
  }

  on(event: string, listener: Listener) {
    const listeners = this.listeners.get(event) ?? new Set<Listener>();
    listeners.add(listener);
    this.listeners.set(event, listeners);
    return this;
  }

  off(event: string, listener: Listener) {
    this.listeners.get(event)?.delete(listener);
    return this;
  }

  private emit(event: string) {
    this.listeners.get(event)?.forEach((listener) => listener());
  }

  addSource(id: string, source: { tiles?: string[] }) {
    this.sources.set(id, source.tiles ? new RasterSourceStub(source.tiles) : source);
  }

  removeSource(id: string) {
    this.sources.delete(id);
  }

  getSource(id: string) {
    return this.sources.get(id);
  }

  addLayer(layer: { id: string }) {
    this.layers.set(layer.id, layer);
  }

  removeLayer(id: string) {
    this.layers.delete(id);
  }

  getLayer(id: string) {
    return this.layers.get(id);
  }

  setLayoutProperty() {}
  setPaintProperty() {}
  flyTo() {}
  remove() {}

  getContainer() {
    return this.container;
  }
}

export class NavigationControl {}

export type RasterTileSource = RasterSourceStub;

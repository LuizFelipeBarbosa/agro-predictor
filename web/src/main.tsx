import { createRoot } from "react-dom/client";
import "maplibre-gl/dist/maplibre-gl.css";

import App from "./App";
import { StateProvider } from "./state";
import "./styles.css";

const root = document.getElementById("root");
if (!root) throw new Error("Missing #root element");

createRoot(root).render(
  <StateProvider>
    <App />
  </StateProvider>,
);

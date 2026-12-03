// Turns raw Overpass elements into a routable undirected multigraph, roughly
// mirroring what osmnx did: split ways at intersections, keep the geometry of
// each segment, compute segment lengths and keep the largest connected
// component so the route-inspection solver always gets a connected graph.

import { haversine, pointInPolygon } from "./geo";

// Builds { nodes, edges } from Overpass elements.
//   nodes: Map<nodeId, [lat, lon]>
//   edges: Array<{ u, v, length, geometry: [[lat, lon], ...] }>  (u -> v order)
// If `boundaryRing` (GeoJSON [lon, lat] polygon ring) is given, the graph is
// clipped to it the same way osmnx did (truncate_by_edge=False): raw OSM nodes
// outside the polygon are dropped *before* ways are split into street
// segments, so a street crossing the polygon keeps its inside part even when
// the junctions at either end lie outside. (Clipping after splitting would
// throw such streets away entirely, which empties small polygons.)
export function buildGraph(elements, boundaryRing) {
  const coords = new Map(); // nodeId -> [lat, lon]
  const ways = [];

  for (const el of elements) {
    if (el.type === "node") {
      coords.set(el.id, [el.lat, el.lon]);
    } else if (el.type === "way" && Array.isArray(el.nodes)) {
      ways.push(el);
    }
  }

  const insideCache = new Map();
  const isInside = (nodeId) => {
    if (!boundaryRing) return true;
    if (!insideCache.has(nodeId)) {
      insideCache.set(nodeId, pointInPolygon(coords.get(nodeId), boundaryRing));
    }
    return insideCache.get(nodeId);
  };

  // Split every way into runs of consecutive nodes lying inside the polygon.
  // Each run behaves like its own way: its ends become graph vertices.
  const runs = [];
  for (const way of ways) {
    let run = [];
    for (const nodeId of way.nodes) {
      if (!coords.has(nodeId)) continue;
      if (isInside(nodeId)) {
        run.push(nodeId);
      } else {
        if (run.length >= 2) runs.push(run);
        run = [];
      }
    }
    if (run.length >= 2) runs.push(run);
  }

  // Count how often each node is referenced so we can find intersections.
  const useCount = new Map();
  for (const run of runs) {
    for (const nodeId of run) {
      useCount.set(nodeId, (useCount.get(nodeId) || 0) + 1);
    }
  }

  const isVertex = (nodeId, run, index) => {
    if (index === 0 || index === run.length - 1) return true; // run endpoint
    return (useCount.get(nodeId) || 0) > 1; // shared junction
  };

  const nodes = new Map();
  const edges = [];

  const addVertex = (nodeId) => {
    if (!nodes.has(nodeId)) nodes.set(nodeId, coords.get(nodeId));
  };

  for (const run of runs) {
    let startId = run[0];
    let geometry = [coords.get(startId)];

    for (let i = 1; i < run.length; i += 1) {
      const nodeId = run[i];
      const point = coords.get(nodeId);
      geometry.push(point);

      if (isVertex(nodeId, run, i)) {
        if (nodeId !== startId && geometry.length >= 2) {
          let length = 0;
          for (let j = 1; j < geometry.length; j += 1) {
            length += haversine(geometry[j - 1], geometry[j]);
          }

          if (length > 0) {
            addVertex(startId);
            addVertex(nodeId);
            edges.push({ u: startId, v: nodeId, length, geometry });
          }
        }

        startId = nodeId;
        geometry = [point];
      }
    }
  }

  return largestComponent(nodes, edges);
}

// Keeps only the largest connected component (route inspection needs a
// connected graph, just like networkx/osmnx required).
function largestComponent(nodes, edges) {
  const adj = new Map();
  for (const id of nodes.keys()) adj.set(id, []);
  edges.forEach((edge, index) => {
    adj.get(edge.u).push({ to: edge.v, index });
    adj.get(edge.v).push({ to: edge.u, index });
  });

  const componentOf = new Map();
  let bestComponent = -1;
  let bestSize = 0;
  let componentId = 0;

  for (const start of nodes.keys()) {
    if (componentOf.has(start)) continue;

    const stack = [start];
    const members = [];
    componentOf.set(start, componentId);

    while (stack.length) {
      const node = stack.pop();
      members.push(node);
      for (const { to } of adj.get(node)) {
        if (!componentOf.has(to)) {
          componentOf.set(to, componentId);
          stack.push(to);
        }
      }
    }

    if (members.length > bestSize) {
      bestSize = members.length;
      bestComponent = componentId;
    }
    componentId += 1;
  }

  const keptNodes = new Map();
  for (const [id, point] of nodes) {
    if (componentOf.get(id) === bestComponent) keptNodes.set(id, point);
  }

  const keptEdges = edges.filter(
    (edge) => componentOf.get(edge.u) === bestComponent
  );

  return { nodes: keptNodes, edges: keptEdges };
}

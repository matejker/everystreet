// Downloads the runnable street network for a polygon straight from the
// Overpass API. This replaces what osmnx did server-side in the old lambda.

// Same highway/access filter the old osmnx-based backend used, expressed as
// Overpass QL tag filters (osmnx built the very same query under the hood).
const WAY_FILTER =
  '["highway"]' +
  '["area"!~"yes"]' +
  '["highway"!~"bus_guideway|bus_stop|construction|cycleway|elevator|footway|' +
  "motorway|motorway_junction|motorway_link|escalator|proposed|construction|platform|raceway|rest_area|" +
  'path|service"]' +
  '["access"!~"customers|no|private"]' +
  '["public_transport"!~"platform"]' +
  '["fee"!~"yes"]' +
  '["foot"!~"no"]' +
  '["service"!~"drive-through|driveway|parking_aisle"]' +
  '["toll"!~"yes"]';

const ENDPOINTS = [
  "https://overpass-api.de/api/interpreter",
  "https://overpass.kumi.systems/api/interpreter",
];

// Builds the Overpass "poly" clause: a space separated "lat lon lat lon ..."
// string. Input ring is GeoJSON order ([lon, lat]).
function polyClause(lonLatRing) {
  return lonLatRing.map(([lon, lat]) => `${lat} ${lon}`).join(" ");
}

function buildQuery(lonLatRing) {
  const poly = polyClause(lonLatRing);
  return (
    "[out:json][timeout:180];" +
    `way${WAY_FILTER}(poly:"${poly}");` +
    "(._;>;);" +
    "out body;"
  );
}

// Status codes Overpass uses when it is busy / rate limiting; worth retrying.
const RETRYABLE_STATUS = new Set([429, 502, 503, 504]);
const MAX_ATTEMPTS = 3;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

class OverpassError extends Error {
  constructor(message, retryable) {
    super(message);
    this.retryable = retryable;
  }
}

async function post(endpoint, query) {
  const res = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: `data=${encodeURIComponent(query)}`,
  });

  if (!res.ok) {
    throw new OverpassError(
      `Overpass request failed (${res.status})`,
      RETRYABLE_STATUS.has(res.status)
    );
  }

  // A broken mirror can answer 200 with an HTML/XML error page instead of
  // JSON, so don't trust res.json() blindly.
  const text = await res.text();
  let data;
  try {
    data = JSON.parse(text);
  } catch (err) {
    throw new OverpassError("Overpass returned an invalid response", false);
  }

  // Query timeouts / memory errors come back as 200 with a "remark".
  if (data.remark && /error/i.test(data.remark)) {
    throw new OverpassError(`Overpass error: ${data.remark}`, true);
  }

  return data;
}

// Fetches raw OSM elements for the polygon, trying endpoints in order and
// retrying with backoff while the servers report they are busy.
export async function fetchOsm(lonLatRing) {
  const query = buildQuery(lonLatRing);

  let lastError;
  for (let attempt = 0; attempt < MAX_ATTEMPTS; attempt += 1) {
    let anyRetryable = false;

    for (const endpoint of ENDPOINTS) {
      try {
        const data = await post(endpoint, query);
        return data.elements || [];
      } catch (err) {
        // Network errors (no `retryable` flag) are worth another go too.
        if (err.retryable !== false) anyRetryable = true;
        if (!lastError || err.retryable !== false) lastError = err;
      }
    }

    if (!anyRetryable) break;
    if (attempt < MAX_ATTEMPTS - 1) await sleep(2000 * 2 ** attempt);
  }

  throw new Error(
    "Could not download the street network from OpenStreetMap " +
      `(${lastError ? lastError.message : "no endpoint reachable"}). ` +
      "The Overpass servers may be busy, please try again in a minute."
  );
}

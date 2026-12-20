// The risk engine: local server on a laptop, API Gateway on AWS (set VITE_API_URL).
export const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:8787").replace(/\/$/, "");

async function call(path, options) {
  const res = await fetch(API_URL + path, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error || `Request failed (${res.status})`);
  return body;
}

export const getStations = (q = "") => call(`/stations?q=${encodeURIComponent(q)}`);

export const getModels = () => call("/models");

export const parseTicket = (payload) =>
  call("/tickets/parse", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(payload),
  });

export const getReplayScenarios = () => call("/replay/scenarios");

export const startReplay = (scenarioId) =>
  call("/replay/start", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ scenarioId }),
  });

export const stepReplay = (sessionId) =>
  call("/replay/step", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ sessionId }),
  });

export const planJourneys = (payload) =>
  call("/plan", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(payload),
  });

export const rescueJourney = (payload) =>
  call("/rescue", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(payload),
  });

export const getConnections = (station = "CNB") => call(`/connections?station=${station}`);

export const getRoute = (trainA, station = "") =>
  call(`/route?trainA=${encodeURIComponent(trainA)}${station ? `&station=${encodeURIComponent(station)}` : ""}`);

export const assess = (journey) =>
  call("/assess", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(journey),
  });

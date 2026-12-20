import { useEffect, useRef } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import {
  ResponsiveContainer,
  ComposedChart,
  Bar,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts";

const colorFor = (b) =>
  b === "dense_fog" || b === "fog" ? "#f43f5e" : b === "mist" || b === "haze" ? "#f59e0b" : "#10b981";

export function LeafletCorridorMap({ points, title = "Interactive Fog Corridor Map" }) {
  const hostRef = useRef(null);
  const mapRef = useRef(null);

  useEffect(() => {
    if (!hostRef.current || !points || points.length < 2) return;
    if (mapRef.current) {
      mapRef.current.remove();
      mapRef.current = null;
    }

    const map = L.map(hostRef.current, { scrollWheelZoom: false });
    mapRef.current = map;

    L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", {
      attribution: "&copy; OpenStreetMap &copy; CARTO",
      maxZoom: 18,
    }).addTo(map);

    const latlngs = points.map((p) => [p.lat, p.lon]);
    for (let i = 0; i < points.length - 1; i++) {
      L.polyline([latlngs[i], latlngs[i + 1]], {
        color: colorFor(points[i + 1].bucket),
        weight: 4,
        opacity: 0.9,
      }).addTo(map);
    }

    points.forEach((p) => {
      const c = colorFor(p.bucket);
      if (p.bucket === "dense_fog" || p.bucket === "fog") {
        L.circle([p.lat, p.lon], {
          radius: p.bucket === "dense_fog" ? 18000 : 11000,
          color: "#f43f5e",
          fillColor: "#f43f5e",
          fillOpacity: 0.2,
          weight: 1,
        }).addTo(map);
      }
      const m = L.circleMarker([p.lat, p.lon], {
        radius: 6,
        color: "#0f172a",
        weight: 2,
        fillColor: c,
        fillOpacity: 1,
      }).addTo(map);
      m.bindPopup(
        `<div style="font-size:12px"><b>${p.code} · ${p.name || p.code}</b>` +
          (p.eta ? `<br/>ETA: ${p.eta}` : "") +
          (p.vis != null ? `<br/>Visibility: ${p.vis} m` : "") +
          (p.delay != null ? `<br/>Delay: ${p.delay >= 0 ? `+${p.delay}` : p.delay} min` : "") +
          `</div>`
      );
    });

    map.fitBounds(L.latLngBounds(latlngs), { padding: [24, 24], maxZoom: 9 });
    return () => {
      if (mapRef.current) {
        mapRef.current.remove();
        mapRef.current = null;
      }
    };
  }, [points]);

  if (!points || points.length < 2) return null;
  return (
    <div className="mb-3 overflow-hidden rounded-xl border border-slate-700 bg-slate-900">
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-[11px] text-slate-300">
        <span className="font-semibold">{title}</span>
        <span className="flex items-center gap-3">
          <span><span className="inline-block h-2 w-2 rounded-full bg-emerald-500" /> Clear</span>
          <span><span className="inline-block h-2 w-2 rounded-full bg-amber-500" /> Mist/Haze</span>
          <span><span className="inline-block h-2 w-2 rounded-full bg-rose-500" /> Fog (&lt;1 km)</span>
        </span>
      </div>
      <div ref={hostRef} className="h-56 w-full" />
    </div>
  );
}

export function RouteAnalyticsChart({ segments }) {
  if (!segments || segments.length === 0) return null;
  const data = segments.map((s) => ({
    stop: s.to,
    delay: s.cumDelayMin,
    predSpeed: s.predSpeedKmh ?? null,
    schedSpeed: s.schedSpeedKmh ?? null,
  }));
  return (
    <div className="mb-3 rounded-xl border border-slate-200 bg-slate-50 p-3">
      <div className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
        Delay Propagation (min) &amp; Speed Profile (km/h)
      </div>
      <div className="h-44 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data} margin={{ top: 5, right: 10, left: -15, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey="stop" tick={{ fontSize: 10 }} />
            <YAxis yAxisId="left" tick={{ fontSize: 10 }} />
            <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 10 }} />
            <Tooltip contentStyle={{ fontSize: "11px" }} />
            <Legend wrapperStyle={{ fontSize: "11px" }} />
            <Bar yAxisId="left" dataKey="delay" name="Cum. Delay (min)" fill="#0284c7" radius={[3, 3, 0, 0]} />
            <Line yAxisId="right" type="monotone" dataKey="predSpeed" name="Pred. Speed (km/h)" stroke="#f43f5e" strokeWidth={2} dot={{ r: 2.5 }} />
            <Line yAxisId="right" type="monotone" dataKey="schedSpeed" name="Sched. Speed (km/h)" stroke="#10b981" strokeDasharray="4 4" strokeWidth={1.5} dot={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

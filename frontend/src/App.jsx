import { useEffect, useMemo, useState } from "react";
import { assess, getConnections, getModels, getRoute, getStations, planJourneys, rescueJourney, API_URL } from "./api.js";
import { STATUS, T } from "./text.js";
import { LeafletCorridorMap, RouteAnalyticsChart } from "./components/RouteVisuals.jsx";
import { ReplayView, TicketPanel } from "./components/TicketAndReplay.jsx";

const LABEL_STYLE = {
  OBSERVED: "bg-sky-100 text-sky-800",
  FORECAST: "bg-violet-100 text-violet-800",
  ESTIMATE: "bg-amber-100 text-amber-800",
  SIMULATED: "bg-rose-100 text-rose-800",
};

function Label({ kind }) {
  if (!kind) return null;
  return (
    <span className={`ml-2 rounded px-1.5 py-0.5 align-middle text-[10px] font-semibold tracking-wide ${LABEL_STYLE[kind] || "bg-slate-100 text-slate-700"}`}>
      {kind}
    </span>
  );
}

function tomorrow() {
  const d = new Date(Date.now() + 86400000);
  return d.toISOString().slice(0, 10);
}

function trainText(number, name) {
  return name ? `${number} ${name}` : number;
}

function Field({ label, hint, children }) {
  return (
    <label className="block">
      <span className="text-sm font-medium text-slate-700">{label}</span>
      <div className="mt-1">{children}</div>
      {hint && <span className="mt-1 block text-xs text-slate-500">{hint}</span>}
    </label>
  );
}

const inputClass =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2.5 text-slate-900 shadow-sm focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-200";

function Bar({ label, failed, days }) {
  const pct = days ? Math.round((100 * failed) / days) : 0;
  return (
    <div>
      <div className="flex justify-between text-sm">
        <span className="font-medium text-slate-700">{label}</span>
        <span className="tabular-nums text-slate-600">{days ? `${pct}%` : "–"}</span>
      </div>
      <div className="mt-1 h-2.5 overflow-hidden rounded-full bg-slate-200">
        <div className="h-full rounded-full bg-slate-700" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function Result({ r, lang, t }) {
  const s = STATUS[r.status] || STATUS.NOT_ENOUGH_DATA;
  const h = r.history;
  const fog = r.fogTonight || {};
  const margin = r.margin?.minutes;
  return (
    <section className="mt-6 space-y-4" aria-live="polite">
      <div className={`rounded-2xl border p-5 ${s.soft}`}>
        <div className="flex items-center gap-3">
          <span className={`inline-block h-3.5 w-3.5 rounded-full ${s.tone}`} />
          <h2 className="text-2xl font-bold">{s[lang]}</h2>
        </div>
        <p className="mt-2 leading-relaxed">{r.explanation?.[lang]}</p>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="text-xs uppercase tracking-wide text-slate-500">
            {t.risk}
            <Label kind={h?.label} />
          </div>
          <div className="mt-1 text-3xl font-bold tabular-nums">{r.riskPct == null ? t.riskNone : `${r.riskPct}%`}</div>
          {h && <div className="text-sm text-slate-600">{t.failedOf(h.failed, h.days)}</div>}
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="text-xs uppercase tracking-wide text-slate-500">
            {t.spare}
            <Label kind={r.margin?.label} />
          </div>
          <div className="mt-1 text-3xl font-bold tabular-nums">
            {margin == null ? "–" : margin >= 0 ? `${margin} ${t.minutes}` : `${-margin} ${t.minutes} ${t.short}`}
          </div>
          {r.margin?.basis && <div className="text-sm text-slate-600">{lang === "hi" ? r.margin.basisHi : r.margin.basis}</div>}
          {r.margin?.p85Minutes != null && (
            <div className="mt-1 text-xs text-slate-500">
              {t.worstCase}: {r.margin.p85Minutes >= 0 ? `${r.margin.p85Minutes} ${t.minutes}` : `${-r.margin.p85Minutes} ${t.minutes} ${t.short}`}
            </div>
          )}
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="text-xs uppercase tracking-wide text-slate-500">
            {t.fog}
            <Label kind={fog.label} />
          </div>
          <div className="mt-1 text-xl font-bold">
            {fog.fogLikely === true ? t.fogYes : fog.fogLikely === false ? t.fogNo : t.fogUnknown}
          </div>
          <div className="text-sm text-slate-600">
            {fog.minVisibilityM != null ? `${lang === "hi" ? "न्यूनतम दृश्यता" : "lowest visibility"} ${fog.minVisibilityM} m` : fog.reason}
          </div>
        </div>
      </div>

      {r.routePrediction?.segments?.length > 0 && <RouteTimeline rp={r.routePrediction} t={t} />}

      {h && (
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <h3 className="font-semibold">
            {t.history}
            <Label kind={h.label} />
          </h3>
          <p className="text-xs text-slate-500">
            {h.period} · {h.transferMinAssumed} min platform change assumed
          </p>
          <div className="mt-3 space-y-3">
            <Bar label={`${t.fogDays} (${t.failedOf(h.fogFailed ?? 0, h.fogDays ?? 0)})`} failed={h.fogFailed} days={h.fogDays} />
            <Bar label={`${t.clearDays} (${t.failedOf(h.clearFailed ?? 0, h.clearDays ?? 0)})`} failed={h.clearFailed} days={h.clearDays} />
          </div>
        </div>
      )}

      <div className="rounded-xl border border-slate-200 bg-white p-4">
        <h3 className="font-semibold">
          {t.trains}
          <Label kind={r.trains.a.label} />
        </h3>
        <ul className="mt-2 space-y-1.5 text-sm">
          <li>
            <span className="font-medium">A · {trainText(r.trains.a.number, r.trains.a.name)}</span> {t.arrives}{" "}
            <span className="tabular-nums">{r.trains.a.schedArr}</span>
            <span className="text-slate-500"> · {t.usuallyLate(r.trains.a.expectedDelayMin)}</span>
          </li>
          <li>
            <span className="font-medium">B · {trainText(r.trains.b.number, r.trains.b.name)}</span> {t.departs}{" "}
            <span className="tabular-nums">{r.trains.b.schedDep}</span>
            <span className="text-slate-500"> · {t.usuallyLate(r.trains.b.typicalDelayMin)}</span>
          </li>
        </ul>
      </div>

      {(r.status === "HIGH_RISK" || r.status === "LIKELY_MISS" || r.alternatives?.length > 0) && (
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <h3 className="font-semibold">
            {t.backups}
            {r.destination && <span className="font-normal text-slate-500"> ({r.destination})</span>}
          </h3>
          {r.alternatives?.length ? (
            <ul className="mt-2 divide-y divide-slate-100 text-sm">
              {r.alternatives.map((a) => (
                <li key={a.train} className="flex flex-wrap items-baseline justify-between gap-2 py-2">
                  <span className="font-medium">
                    {trainText(a.train, a.name)}
                    <Label kind={a.label} />
                  </span>
                  <span className="tabular-nums text-slate-700">
                    {t.departs} {a.departs} · {t.wait(a.waitMin)}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="mt-2 text-sm text-slate-600">{t.noBackups}</p>
          )}
          <p className="mt-2 text-xs text-slate-500">{t.seats}</p>
        </div>
      )}
    </section>
  );
}

function CorridorMap({ segments, t }) {
  const pts = [];
  segments.forEach((seg, i) => {
    if (i === 0 && seg.fromLat != null && seg.fromLon != null) {
      pts.push({ code: seg.from, name: seg.fromName, lat: seg.fromLat, lon: seg.fromLon, vis: null, bucket: "clear", eta: "", delay: null });
    }
    if (seg.toLat != null && seg.toLon != null) {
      pts.push({ code: seg.to, name: seg.toName, lat: seg.toLat, lon: seg.toLon, vis: seg.visibilityM, bucket: seg.visBucket, eta: seg.projectedEta, delay: seg.cumDelayMin });
    }
  });
  return (
    <>
      <LeafletCorridorMap points={pts} title={t.corridorMapTitle} />
      <RouteAnalyticsChart segments={segments} />
    </>
  );
}

function ModelsView({ modelData, t }) {
  if (!modelData) {
    return <div className="mt-6 rounded-2xl border border-slate-200 bg-white p-6 text-sm text-slate-600">Loading model benchmarks...</div>;
  }
  const rollout = modelData.routeRollout;
  const ens = modelData.stackedEnsemble || [];
  return (
    <section className="mt-6 space-y-5">
      {rollout?.routeRolloutCNB && (
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="text-base font-bold text-slate-900">Multi-Stop Route Weather Rollout (Dec 2026 Out-of-Time · {rollout.routeRolloutCNB.journeysEvaluated} journeys)</h2>
          <p className="mt-1 text-xs text-slate-500">Segment-level MAE: {rollout.segmentLevel?.gbdtMaeMin} min (vs {rollout.segmentLevel?.priorOnlyMaeMin} min prior-only) · P85 coverage: {rollout.segmentLevel?.p85CoveragePct}%</p>
          <div className="mt-3 grid gap-2 sm:grid-cols-2 text-sm tabular-nums">
            {Object.entries(rollout.routeRolloutCNB.maeMin || {}).map(([name, val]) => (
              <div key={name} className="flex items-center justify-between rounded-lg border border-slate-100 bg-slate-50 px-3 py-2">
                <span className="font-medium text-slate-700">{name}</span>
                <span className="font-bold text-slate-900">{val} min MAE</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {ens.length > 0 && (
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="text-base font-bold text-slate-900">Stacked Ensemble v1 (LightGBM + XGBoost + PyTorch Causal GRU · Jan–Feb 2026 Test)</h2>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-1.5 pr-3">Model</th>
                  <th className="py-1.5 pr-3">MAE</th>
                  <th className="py-1.5 pr-3">RMSE</th>
                  <th className="py-1.5 pr-3">R²</th>
                  <th className="py-1.5 pr-3">±15 min</th>
                  <th className="py-1.5">High-Fog MAE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {ens.map((row) => (
                  <tr key={row.model}>
                    <td className="py-2 pr-3 font-semibold text-slate-800">{row.model}</td>
                    <td className="py-2 pr-3">{row.MAE_all}m</td>
                    <td className="py-2 pr-3">{row.RMSE_all}m</td>
                    <td className="py-2 pr-3">{row.R2_all}</td>
                    <td className="py-2 pr-3">{row.within_15min_pct}%</td>
                    <td className="py-2">{row.MAE_high_fog}m</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2">
        {[
          { src: "/eval/shap_bar_top15.png", title: "Top 15 Delay Drivers (mean |SHAP|)" },
          { src: "/eval/shap_beeswarm_top15.png", title: "SHAP Directional Feature Impact" },
          { src: "/eval/ensemble_actual_vs_predicted.png", title: "Stacked Ensemble: Actual vs Predicted" },
        ].map((fig) => (
          <figure key={fig.src} className="rounded-2xl border border-slate-200 bg-white p-3 shadow-sm">
            <figcaption className="mb-2 text-xs font-semibold text-slate-700">{fig.title}</figcaption>
            <img src={fig.src} alt={fig.title} className="w-full h-auto rounded border border-slate-100" />
          </figure>
        ))}
      </div>
    </section>
  );
}

function RouteTimeline({ rp, t }) {
  const visBadge = (vb) => {
    if (vb === "dense_fog" || vb === "fog") return "bg-rose-100 text-rose-800";
    if (vb === "mist" || vb === "haze") return "bg-amber-100 text-amber-800";
    return "bg-emerald-100 text-emerald-800";
  };
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="font-semibold">
          {t.routeTitle}
          <Label kind={rp.label} />
        </h3>
        <span className="text-xs text-slate-600 tabular-nums">
          {rp.fromStation} → {rp.toStation} ({rp.stopsAhead}) · {rp.startDelayMin}m → {rp.predictedDelayP50Min}m (P85 {rp.predictedDelayP85Min}m)
        </span>
      </div>
      <p className="mt-1 text-xs text-slate-500">
        {t.routeDesc} ·{" "}
        <span className="font-medium text-emerald-700">{t.recovered}: {rp.recoveredMin}m</span> ·{" "}
        <span className="font-medium text-rose-700">{t.weatherLoss}: {rp.weatherLossMin}m</span>
      </p>
      <div className="mt-3">
        <CorridorMap segments={rp.segments} t={t} />
      </div>
      <div className="mt-2 overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-slate-200 text-slate-500">
              <th className="py-1.5 pr-3">{t.colStretch}</th>
              <th className="py-1.5 pr-3">{t.colEta}</th>
              <th className="py-1.5 pr-3">{t.colWeather}</th>
              <th className="py-1.5 pr-3">{t.colSpeed}</th>
              <th className="py-1.5 text-right">{t.colDelta}</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {rp.segments.map((seg, i) => (
              <tr key={i} className="tabular-nums">
                <td className="py-2 pr-3 font-medium text-slate-800">
                  {seg.from} → {seg.to}
                  <span className="ml-1 text-[11px] font-normal text-slate-400">({seg.distKm} km)</span>
                </td>
                <td className="py-2 pr-3 text-slate-600">
                  {seg.schedArr} → <span className="font-medium text-slate-900">{seg.projectedEta}</span>
                </td>
                <td className="py-2 pr-3">
                  <span className={`inline-block rounded px-1.5 py-0.5 text-[10px] font-semibold ${visBadge(seg.visBucket)}`}>
                    @{seg.weatherHour} · {seg.visibilityM != null ? `${seg.visibilityM}m` : seg.visBucket}
                  </span>
                </td>
                <td className="py-2 pr-3 text-slate-600">
                  {seg.schedSpeedKmh ?? "–"} → <span className="font-medium text-slate-900">{seg.predSpeedKmh ?? "–"}</span> km/h
                </td>
                <td className="py-2 text-right">
                  <span className={seg.deltaMin < 0 ? "font-semibold text-emerald-700" : seg.deltaMin > 2 ? "font-semibold text-rose-700" : "text-slate-600"}>
                    {seg.deltaMin > 0 ? `+${seg.deltaMin}` : seg.deltaMin}m
                  </span>
                  <span className="ml-1 text-slate-400">/ {seg.cumDelayMin}m</span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function HowItWorks({ t }) {
  return (
    <details className="mt-6 rounded-xl border border-slate-200 bg-white p-4 text-sm text-slate-700">
      <summary className="cursor-pointer font-semibold text-slate-900">{t.how}</summary>
      <ul className="mt-3 list-disc space-y-2 pl-5">
        <li>
          <b>Chance of missing</b> = share of last winter's days on which Train B had actually left before Train A
          actually arrived plus a 15-minute platform change. If fog is forecast for your night we use only fog days;
          if not, only clear days. No guesswork model: these are counted records.
        </li>
        <li>
          <b>Status</b>: under 10% Comfortable, 10–30% Tight, 30–60% High risk, over 60% Likely to miss. If you enter
          Train A's live delay and the time left goes below zero, the answer is Likely to miss whatever the history says.
        </li>
        <li>
          <b>Fog</b> means visibility under 1 km between 20:00 the evening before and 10:00 on the journey date.
          Last winter's fog nights come from airport visibility records (NOAA); tonight's from the Open-Meteo forecast.
        </li>
        <li>
          <b>Labels</b>: <Label kind="OBSERVED" /> counted from real records · <Label kind="FORECAST" /> weather
          forecast · <Label kind="ESTIMATE" /> our calculation from typical values · <Label kind="SIMULATED" /> test data, not real.
        </li>
        <li>
          Train records: Indian Railways running data (pjay-in/indian-railways-delays, CC-BY-4.0). Built on AWS Lambda,
          API Gateway, DynamoDB and Amplify.
        </li>
      </ul>
    </details>
  );
}

function PlanResult({ plan, lang, t }) {
  const delayBadge = (m) => {
    if (m <= 10) return "bg-emerald-100 text-emerald-800";
    if (m <= 30) return "bg-amber-100 text-amber-800";
    return "bg-rose-100 text-rose-800";
  };
  const noTrains = !plan.direct?.length && !plan.connections?.length;
  return (
    <section className="mt-6 space-y-5" aria-live="polite">
      {noTrains && (
        <div className="rounded-xl border border-slate-200 bg-white p-5 text-sm text-slate-600">{t.noRoutes}</div>
      )}

      {plan.direct?.length > 0 && (
        <div className="space-y-3">
          <h2 className="text-lg font-bold text-slate-900">
            {t.directTrains} ({plan.direct.length})
          </h2>
          {plan.direct.map((d) => {
            const rp = d.routePrediction;
            return (
              <div key={d.train} className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <div className="text-base font-bold text-slate-900">
                      {trainText(d.train, d.name)}
                      <Label kind={rp?.label || "ESTIMATE"} />
                    </div>
                    <div className="mt-1 text-sm text-slate-600 tabular-nums">
                      {plan.source} {d.schedDep} → {plan.destination} {d.schedArr} · {d.distKm} km · {d.stopsCount} stops
                    </div>
                  </div>
                  <div className="text-right">
                    <span className={`inline-block rounded-full px-2.5 py-1 text-xs font-bold tabular-nums ${delayBadge(d.arrDelayP50Min)}`}>
                      {d.arrDelayP50Min <= 0 ? t.onTime : `+${d.arrDelayP50Min}m ${t.expectedDelay}`}
                    </span>
                    <div className="mt-1 text-xs text-slate-500 tabular-nums">
                      {t.predArrival}: <span className="font-semibold text-slate-800">{d.predArr}</span> · P85 +{d.arrDelayP85Min}m
                    </div>
                  </div>
                </div>
                {rp && (
                  <div className="mt-2 flex flex-wrap items-center gap-3 text-xs text-slate-600">
                    <span>{t.fogStops(rp.foggyStops)}</span>
                    {rp.minVisibilityM != null && <span>· min vis {rp.minVisibilityM}m</span>}
                    <span className="text-emerald-700">· {t.recovered}: {rp.recoveredMin}m</span>
                    <span className="text-rose-700">· {t.weatherLoss}: {rp.weatherLossMin}m</span>
                  </div>
                )}
                {rp?.segments?.length > 0 && (
                  <details className="mt-3 border-t border-slate-100 pt-2">
                    <summary className="cursor-pointer text-xs font-semibold text-sky-700">{t.viewTimeline}</summary>
                    <div className="mt-2">
                      <RouteTimeline rp={rp} t={t} />
                    </div>
                  </details>
                )}
              </div>
            );
          })}
        </div>
      )}

      {plan.connections?.length > 0 && (
        <div className="space-y-3">
          <h2 className="text-lg font-bold text-slate-900">
            {t.viaCnb} ({plan.connections.length})
          </h2>
          {plan.connections.map((c, idx) => {
            const st = STATUS[c.status] || STATUS.NOT_ENOUGH_DATA;
            return (
              <div key={`${c.trainA}-${c.trainB}-${idx}`} className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className={`inline-block h-2.5 w-2.5 rounded-full ${st.tone}`} />
                      <span className="font-bold text-slate-900">{st[lang]}</span>
                      {c.riskPct != null && <span className="text-xs text-slate-500">({c.riskPct}% winter miss rate)</span>}
                    </div>
                    <div className="mt-1 text-sm text-slate-800">
                      A: {trainText(c.trainA, c.nameA)} ({plan.source} {c.depSrc} → {c.junction} {c.schedArrHub}, +{c.delayAHubP50}m)
                    </div>
                    <div className="text-sm text-slate-800">
                      B: {trainText(c.trainB, c.nameB)} ({c.junctionName || c.junction} {c.schedDepHub} → {plan.destination} {c.schedArrDst}, +{c.arrDelayDstP50}m)
                    </div>
                  </div>
                  <div className="text-right text-xs tabular-nums">
                    <div className="text-sm font-bold text-slate-900">
                      {c.marginMin >= 0 ? `${c.marginMin}m spare` : `${-c.marginMin}m short`}
                    </div>
                    <div className="text-slate-500">P85: {c.marginP85Min}m · {t.predArrival}: {c.predArrDst}</div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}

function RescueResult({ r, t }) {
  const stay = r.stayOnBoard || {};
  return (
    <section className="mt-6 space-y-4" aria-live="polite">
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">{t.stayVsSwitch}</div>
        <div className="mt-1 flex flex-wrap items-baseline justify-between gap-2">
          <div className="text-base font-bold text-slate-900">
            {trainText(r.trainA, r.nameA)} ({r.currentStation} → {r.destination})
          </div>
          <div className="text-sm tabular-nums text-slate-700">
            {t.predArrival}: <span className="font-bold text-slate-900">{stay.predArrDst}</span>{" "}
            <span className="text-xs text-slate-500">(sched {stay.schedArrDst}, +{stay.arrDelayP50Min}m, P85 +{stay.arrDelayP85Min}m)</span>
          </div>
        </div>
      </div>

      <h2 className="text-lg font-bold text-slate-900">
        {t.switchOptions} ({r.switches?.length || 0})
      </h2>

      {!r.switches?.length ? (
        <div className="rounded-xl border border-slate-200 bg-white p-4 text-sm text-slate-600">{t.noSwitches}</div>
      ) : (
        <div className="space-y-3">
          {r.switches.map((s, idx) => (
            <div key={`${s.switchStation}-${s.trainB}-${idx}`} className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <div className="text-sm font-bold text-slate-900">
                    Switch at {s.switchStationName} ({s.switchStation}) → {trainText(s.trainB, s.nameB)}
                  </div>
                  <div className="mt-1 text-xs text-slate-600 tabular-nums">
                    Train A ETA {s.trainAEtaAtSwitch} · Train B departs {s.trainBDepAtSwitch} · {s.effectiveMarginMin}m margin
                  </div>
                </div>
                <div className="text-right tabular-nums">
                  <span className={`inline-block rounded-full px-2.5 py-1 text-xs font-bold ${s.beatsCurrentTrain ? "bg-emerald-100 text-emerald-800" : "bg-amber-100 text-amber-800"}`}>
                    {t.savedMin(s.minutesSaved)}
                  </span>
                  <div className="mt-1 text-xs text-slate-600">
                    {t.predArrival}: <span className="font-semibold text-slate-900">{s.trainBPredArrDst}</span> (+{s.trainBDelayDstP50}m)
                  </div>
                </div>
              </div>
              {s.routeB?.segments?.length > 0 && (
                <details className="mt-3 border-t border-slate-100 pt-2">
                  <summary className="cursor-pointer text-xs font-semibold text-sky-700">{t.viewTimeline}</summary>
                  <div className="mt-2">
                    <RouteTimeline rp={s.routeB} t={t} />
                  </div>
                </details>
              )}
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

export default function App() {
  const [lang, setLang] = useState("en");
  const t = T[lang];
  const [mode, setMode] = useState("plan");
  const [stations, setStations] = useState([]);
  const [planForm, setPlanForm] = useState({ source: "BPL", destination: "NDLS", date: tomorrow() });
  const [planResult, setPlanResult] = useState(null);
  const [rescueForm, setRescueForm] = useState({ trainA: "12565", currentStation: "", destination: "NDLS", currentDelayMin: 180, date: tomorrow() });
  const [rescueStops, setRescueStops] = useState([]);
  const [rescueResult, setRescueResult] = useState(null);
  const [modelData, setModelData] = useState(null);
  const [list, setList] = useState({ connections: [], dataSource: null });
  const [listError, setListError] = useState("");
  const [routeStops, setRouteStops] = useState([]);
  const [form, setForm] = useState({ trainA: "", trainB: "", date: tomorrow(), transferMin: 15, currentStation: "", currentDelayA: "" });
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    getStations().then((d) => setStations(d.stations || [])).catch(() => {});
    getModels().then(setModelData).catch(() => {});
    getConnections()
      .then(setList)
      .catch((e) => setListError(`Can't reach the risk engine at ${API_URL} (${e.message}).`));
  }, []);

  useEffect(() => {
    if (!form.trainA) {
      setRouteStops([]);
      return;
    }
    getRoute(form.trainA, "CNB")
      .then((d) => setRouteStops(d.stops || []))
      .catch(() => setRouteStops([]));
  }, [form.trainA]);

  useEffect(() => {
    if (!rescueForm.trainA || rescueForm.trainA.length < 4) {
      setRescueStops([]);
      return;
    }
    getRoute(rescueForm.trainA)
      .then((d) => setRescueStops(d.stops || []))
      .catch(() => setRescueStops([]));
  }, [rescueForm.trainA]);

  const searchStations = (val) => {
    const q = val.trim().split(" ")[0];
    if (q.length >= 2) {
      getStations(q).then((d) => {
        if (d.stations?.length) setStations((prev) => {
          const m = new Map(prev.map((x) => [x.station, x]));
          d.stations.forEach((x) => m.set(x.station, x));
          return [...m.values()];
        });
      }).catch(() => {});
    }
  };

  const trainsA = useMemo(() => {
    const seen = new Map();
    list.connections.forEach((c) => seen.set(c.trainA, { number: c.trainA, name: c.nameA, time: c.arrA }));
    return [...seen.values()].sort((x, y) => (x.time || "").localeCompare(y.time || ""));
  }, [list]);
  const trainsB = useMemo(
    () => list.connections.filter((c) => c.trainA === form.trainA).sort((x, y) => (x.depB || "").localeCompare(y.depB || "")),
    [list, form.trainA]
  );

  const set = (k) => (e) => setForm((f) => ({ ...f, [k]: e.target.value, ...(k === "trainA" ? { trainB: "", currentStation: "" } : {}) }));
  const setPlan = (k) => (e) => {
    const v = e.target.value.toUpperCase();
    setPlanForm((f) => ({ ...f, [k]: v }));
    searchStations(v);
  };

  async function submitPlan(e) {
    e.preventDefault();
    setError("");
    setPlanResult(null);
    setLoading(true);
    try {
      setPlanResult(await planJourneys({
        source: planForm.source.split(" ")[0],
        destination: planForm.destination.split(" ")[0],
        date: planForm.date,
      }));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function submitRescue(e) {
    e.preventDefault();
    setError("");
    setRescueResult(null);
    setLoading(true);
    try {
      const body = {
        trainA: rescueForm.trainA.trim(),
        destination: rescueForm.destination.split(" ")[0].toUpperCase(),
        date: rescueForm.date,
        currentDelayMin: Number(rescueForm.currentDelayMin || 0),
      };
      if (rescueForm.currentStation) body.currentStation = rescueForm.currentStation;
      setRescueResult(await rescueJourney(body));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function submit(e) {
    e.preventDefault();
    setError("");
    setResult(null);
    setLoading(true);
    try {
      const body = { ...form, station: "CNB", transferMin: Number(form.transferMin) };
      if (form.currentDelayA === "") delete body.currentDelayA;
      if (form.currentStation === "") delete body.currentStation;
      setResult(await assess(body));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const useLists = trainsA.length > 0;
  const isSample = (rescueResult?.dataSource || planResult?.dataSource || result?.dataSource || list.dataSource) === "sample";

  return (
    <div className="min-h-screen bg-gradient-to-b from-sky-100 via-slate-50 to-slate-50 text-slate-900">
      <div className="mx-auto max-w-3xl px-4 py-8 sm:py-12">
        <header className="flex items-start justify-between gap-4">
          <div>
            <p className="text-sm font-semibold tracking-wide text-sky-700">WinterShield AI</p>
            <h1 className="mt-1 text-2xl font-bold leading-tight sm:text-3xl">
              {mode === "plan" ? t.planTitle : mode === "rescue" ? t.rescueTitle : mode === "replay" ? t.replayTitle : mode === "models" ? t.modelsTitle : t.title}
            </h1>
            <p className="mt-2 text-slate-600">
              {mode === "plan" ? t.planSubtitle : mode === "rescue" ? t.rescueSubtitle : mode === "replay" ? t.replaySubtitle : mode === "models" ? t.modelsSubtitle : t.subtitle}
            </p>
          </div>
          <div className="flex shrink-0 overflow-hidden rounded-lg border border-slate-300 bg-white text-sm" role="group" aria-label="Language">
            {["en", "hi"].map((l) => (
              <button
                key={l}
                type="button"
                onClick={() => setLang(l)}
                className={`px-3 py-1.5 ${lang === l ? "bg-slate-900 text-white" : "text-slate-700 hover:bg-slate-100"}`}
              >
                {l === "en" ? "English" : "हिंदी"}
              </button>
            ))}
          </div>
        </header>

        <div className="mt-5 flex flex-wrap gap-2">
          {[
            ["plan", t.tabPlan],
            ["rescue", t.tabRescue],
            ["assess", t.tabAssess],
            ["replay", t.tabReplay],
            ["models", t.tabModels],
          ].map(([m, label]) => (
            <button
              key={m}
              type="button"
              onClick={() => { setMode(m); setError(""); }}
              className={`rounded-lg px-3.5 py-2 text-sm font-semibold ${mode === m ? "bg-sky-700 text-white" : "border border-slate-300 bg-white text-slate-700"}`}
            >
              {label}
            </button>
          ))}
        </div>

        {isSample && (
          <p className="mt-5 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-800">{t.sample}</p>
        )}
        {listError && (
          <p className="mt-5 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900">{listError}</p>
        )}

        <datalist id="station-list">
          {stations.map((s) => (
            <option key={s.station} value={s.station}>{s.station} · {s.name}</option>
          ))}
        </datalist>

        {mode === "plan" ? (
          <>
            <TicketPanel
              onApplyPlan={({ source, destination, date }) => {
                setPlanForm((f) => ({
                  ...f,
                  source: source || f.source,
                  destination: destination || f.destination,
                  date: date || f.date,
                }));
              }}
              onApplyRescue={({ trainA, currentStation, destination, date }) => {
                setRescueForm((f) => ({
                  ...f,
                  trainA: trainA || f.trainA,
                  currentStation: currentStation || "",
                  destination: destination || f.destination,
                  date: date || f.date,
                }));
                setMode("rescue");
              }}
            />
            <form onSubmit={submitPlan} className="mt-4 space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="grid gap-4 sm:grid-cols-3">
                <Field label={t.sourceLabel}>
                  <input required list="station-list" placeholder={t.stationPlaceholder} value={planForm.source} onChange={setPlan("source")} className={inputClass} />
                </Field>
                <Field label={t.destLabel}>
                  <input required list="station-list" placeholder={t.stationPlaceholder} value={planForm.destination} onChange={setPlan("destination")} className={inputClass} />
                </Field>
                <Field label={t.date}>
                  <input required type="date" value={planForm.date} onChange={(e) => setPlanForm((f) => ({ ...f, date: e.target.value }))} className={inputClass} />
                </Field>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
                <span>{t.popular}</span>
                {[["BPL", "NDLS"], ["PRYJ", "CNB"], ["GKP", "NDLS"], ["PUNE", "CSMT"], ["HWH", "NDLS"]].map(([s, d]) => (
                  <button
                    key={`${s}-${d}`}
                    type="button"
                    onClick={() => setPlanForm((f) => ({ ...f, source: s, destination: d }))}
                    className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 font-medium text-slate-700 hover:bg-sky-50"
                  >
                    {s} → {d}
                  </button>
                ))}
              </div>
              <button
                type="submit"
                disabled={loading}
                className="w-full rounded-lg bg-slate-900 px-4 py-3 font-semibold text-white hover:bg-slate-800 disabled:opacity-60"
              >
                {loading ? t.searching : t.findTrains}
              </button>
              {error && <p className="text-sm text-rose-700">{error}</p>}
            </form>
            {planResult && <PlanResult plan={planResult} lang={lang} t={t} />}
          </>
        ) : mode === "rescue" ? (
          <>
            <form onSubmit={submitRescue} className="mt-6 space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="grid gap-4 sm:grid-cols-2">
                <Field label={t.yourTrain}>
                  <input required inputMode="numeric" placeholder="e.g. 12565" value={rescueForm.trainA} onChange={(e) => setRescueForm((f) => ({ ...f, trainA: e.target.value, currentStation: "" }))} className={inputClass} />
                </Field>
                <Field label={t.destLabel}>
                  <input required list="station-list" placeholder={t.stationPlaceholder} value={rescueForm.destination} onChange={(e) => { const v = e.target.value.toUpperCase(); setRescueForm((f) => ({ ...f, destination: v })); searchStations(v); }} className={inputClass} />
                </Field>
                <Field label={t.currentStation}>
                  <select value={rescueForm.currentStation} onChange={(e) => setRescueForm((f) => ({ ...f, currentStation: e.target.value }))} className={inputClass}>
                    <option value="">Origin (start of route)</option>
                    {rescueStops.map((s) => (
                      <option key={s.station} value={s.station}>
                        {s.station} · {s.name} ({s.schedDep || s.schedArr})
                      </option>
                    ))}
                  </select>
                </Field>
                <Field label={t.yourDelay}>
                  <input type="number" min="0" max="1440" value={rescueForm.currentDelayMin} onChange={(e) => setRescueForm((f) => ({ ...f, currentDelayMin: e.target.value }))} className={inputClass} />
                </Field>
              </div>
              <Field label={t.date}>
                <input required type="date" value={rescueForm.date} onChange={(e) => setRescueForm((f) => ({ ...f, date: e.target.value }))} className={inputClass} />
              </Field>
              <button
                type="submit"
                disabled={loading}
                className="w-full rounded-lg bg-slate-900 px-4 py-3 font-semibold text-white hover:bg-slate-800 disabled:opacity-60"
              >
                {loading ? t.searching : t.findRescue}
              </button>
              {error && <p className="text-sm text-rose-700">{error}</p>}
            </form>
            {rescueResult && <RescueResult r={rescueResult} t={t} />}
          </>
        ) : mode === "replay" ? (
          <ReplayView lang={lang} />
        ) : mode === "models" ? (
          <ModelsView modelData={modelData} t={t} />
        ) : (
          <>
            <form onSubmit={submit} className="mt-6 space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label={t.trainA}>
              {useLists ? (
                <select required value={form.trainA} onChange={set("trainA")} className={inputClass}>
                  <option value="">{t.choose}</option>
                  {trainsA.map((a) => (
                    <option key={a.number} value={a.number}>
                      {trainText(a.number, a.name)} · {t.arrives} {a.time}
                    </option>
                  ))}
                </select>
              ) : (
                <input required inputMode="numeric" placeholder="e.g. 12303" value={form.trainA} onChange={set("trainA")} className={inputClass} />
              )}
            </Field>
            <Field label={t.trainB}>
              {useLists ? (
                <select required value={form.trainB} onChange={set("trainB")} className={inputClass} disabled={!form.trainA}>
                  <option value="">{t.choose}</option>
                  {trainsB.map((c) => (
                    <option key={c.trainB} value={c.trainB}>
                      {trainText(c.trainB, c.nameB)} · {t.departs} {c.depB}
                    </option>
                  ))}
                </select>
              ) : (
                <input required inputMode="numeric" placeholder="e.g. 12301" value={form.trainB} onChange={set("trainB")} className={inputClass} />
              )}
            </Field>
            <Field label={t.date}>
              <input required type="date" value={form.date} onChange={set("date")} className={inputClass} />
            </Field>
            <Field label={t.transfer}>
              <input type="number" min="0" max="120" value={form.transferMin} onChange={set("transferMin")} className={inputClass} />
            </Field>
          </div>
          <div className="grid gap-4 sm:grid-cols-2">
            {routeStops.length > 0 && (
              <Field label={t.currentStation}>
                <select value={form.currentStation} onChange={set("currentStation")} className={inputClass}>
                  <option value="">{t.autoRoute}</option>
                  {routeStops.map((s) => (
                    <option key={s.station} value={s.station}>
                      {s.station} · {s.name} ({s.schedDep || s.schedArr})
                    </option>
                  ))}
                </select>
              </Field>
            )}
            <Field label={t.delay} hint={t.delayHint}>
              <input type="number" min="0" max="1440" placeholder="0" value={form.currentDelayA} onChange={set("currentDelayA")} className={inputClass} />
            </Field>
          </div>
          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-lg bg-slate-900 px-4 py-3 font-semibold text-white hover:bg-slate-800 disabled:opacity-60"
          >
            {loading ? t.checking : t.check}
          </button>
            {error && <p className="text-sm text-rose-700">{error}</p>}
            </form>
            {result && <Result r={result} lang={lang} t={t} />}
          </>
        )}
        <HowItWorks t={t} />
        <footer className="mt-8 text-center text-xs text-slate-500">
          AWS Winter Hacks 2026 · Team WinterShield · Data: Indian Railways running records, NOAA, Open-Meteo
        </footer>
      </div>
    </div>
  );
}

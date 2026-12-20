import { useEffect, useState } from "react";
import { parseTicket, getReplayScenarios, startReplay, stepReplay } from "../api.js";
import { LeafletCorridorMap } from "./RouteVisuals.jsx";
import { STATUS } from "../text.js";

export function TicketPanel({ onApplyPlan, onApplyRescue }) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [parsed, setParsed] = useState(null);

  async function handleFile(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setErr("");
    setBusy(true);
    try {
      const b64 = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ""));
        reader.onerror = () => reject(new Error("Could not read file"));
        reader.readAsDataURL(file);
      });
      const res = await parseTicket({ filename: file.name, contentBase64: b64 });
      setParsed(res);
      if (res.status !== "extraction_completed" && res.warnings?.length) setErr(res.warnings[0]);
    } catch (ex) {
      setErr(ex.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleParseText() {
    if (!text.trim()) return;
    setErr("");
    setBusy(true);
    try {
      const res = await parseTicket({ text });
      setParsed(res);
      if (res.status !== "extraction_completed" && res.warnings?.length) setErr(res.warnings[0]);
    } catch (ex) {
      setErr(ex.message);
    } finally {
      setBusy(false);
    }
  }

  const loadSample = () => {
    setText("PNR: 4215896321 Train No: 12565/BIHAR S KRANTI From: GORAKHPUR JN (GKP) To: NEW DELHI (NDLS) Date: 21-Dec-2026 Class: 3A Status: CNF");
  };

  return (
    <div className="mt-4 rounded-xl border border-slate-200 bg-white p-3.5 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold text-slate-700">
          Have an IRCTC PDF ticket or SMS? Auto-fill your route (PNR masked, zero PII stored)
        </span>
        <button
          type="button"
          onClick={() => setOpen((o) => !o)}
          className="rounded-md border border-sky-200 bg-sky-50 px-2.5 py-1 text-xs font-semibold text-sky-800 hover:bg-sky-100"
        >
          {open ? "Hide Ticket Reader" : "Upload PDF / Paste Ticket"}
        </button>
      </div>
      {open && (
        <div className="mt-3 space-y-3 border-t border-slate-100 pt-3">
          <div className="flex flex-wrap items-center gap-3">
            <input type="file" accept=".pdf,.png,.jpg,.jpeg,.txt" onChange={handleFile} className="text-xs text-slate-600" />
            <button type="button" onClick={loadSample} className="text-xs font-medium text-sky-700 underline">
              Insert sample IRCTC text
            </button>
          </div>
          <div className="flex gap-2">
            <input
              type="text"
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Or paste IRCTC SMS / confirmation text here..."
              className="flex-1 rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
            />
            <button
              type="button"
              disabled={busy}
              onClick={handleParseText}
              className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-60"
            >
              {busy ? "Parsing..." : "Extract"}
            </button>
          </div>
          {err && <p className="text-xs text-rose-700">{err}</p>}
          {parsed?.status === "extraction_completed" && (
            <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-xs text-emerald-950">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <b>{parsed.trainNumber || "–"} {parsed.trainName || ""}</b> · {parsed.source || "?"} → {parsed.destination || "?"} · {parsed.date || "no date"}
                  {parsed.pnrMasked && <span className="ml-2 text-emerald-700">PNR {parsed.pnrMasked}</span>}
                  {parsed.travelClass && <span className="ml-2">({parsed.travelClass} {parsed.bookingStatus || ""})</span>}
                </div>
                <div className="flex gap-2">
                  {parsed.source && parsed.destination && (
                    <button
                      type="button"
                      onClick={() => onApplyPlan({ source: parsed.source, destination: parsed.destination, date: parsed.date })}
                      className="rounded bg-emerald-700 px-2.5 py-1 font-semibold text-white hover:bg-emerald-800"
                    >
                      Use in Find Trains
                    </button>
                  )}
                  {parsed.trainNumber && parsed.destination && (
                    <button
                      type="button"
                      onClick={() => onApplyRescue({ trainA: parsed.trainNumber, currentStation: parsed.source || "", destination: parsed.destination, date: parsed.date })}
                      className="rounded bg-sky-700 px-2.5 py-1 font-semibold text-white hover:bg-sky-800"
                    >
                      Use in Rescue
                    </button>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function ReplayView({ lang }) {
  const [scenarios, setScenarios] = useState([]);
  const [selected, setSelected] = useState("");
  const [session, setSession] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  useEffect(() => {
    getReplayScenarios()
      .then((d) => {
        setScenarios(d.scenarios || []);
        if (d.scenarios?.[0]) setSelected(d.scenarios[0].id);
      })
      .catch((e) => setErr(e.message));
  }, []);

  async function handleStart() {
    setBusy(true);
    setErr("");
    try {
      setSession(await startReplay(selected));
    } catch (e) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleStep() {
    if (!session?.sessionId) return;
    setBusy(true);
    setErr("");
    try {
      setSession(await stepReplay(session.sessionId));
    } catch (e) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  }

  const a = session?.assessment;
  const stObj = a ? (STATUS[a.status] || STATUS.NOT_ENOUGH_DATA) : null;
  const mapPts = a?.stops?.map((s) => ({
    code: s.station,
    name: s.name,
    lat: s.lat,
    lon: s.lon,
    vis: s.visibilityM,
    bucket: s.visBucket,
    eta: s.schedArr,
    delay: s.delayMin,
  }));

  return (
    <section className="mt-6 space-y-4">
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center gap-3">
          <select value={selected} onChange={(e) => setSelected(e.target.value)} className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm">
            {scenarios.map((s) => (
              <option key={s.id} value={s.id}>{s.name}</option>
            ))}
          </select>
          <button
            type="button"
            disabled={busy || !selected}
            onClick={handleStart}
            className="rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800 disabled:opacity-60"
          >
            {session ? "Restart Replay" : "Start Fog Replay"}
          </button>
          {session && !session.finished && (
            <button
              type="button"
              disabled={busy}
              onClick={handleStep}
              className="rounded-lg bg-sky-700 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-800 disabled:opacity-60"
            >
              Advance Train A 1 Stop →
            </button>
          )}
        </div>
        {err && <p className="mt-2 text-sm text-rose-700">{err}</p>}
      </div>

      {a && (
        <div className="space-y-4">
          <div className={`rounded-2xl border p-4 ${stObj.soft}`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className={`inline-block h-3 w-3 rounded-full ${stObj.tone}`} />
                <span className="text-lg font-bold">{stObj[lang]}</span>
                <span className="rounded bg-white/80 px-2 py-0.5 text-xs font-semibold text-slate-700">
                  Step {session.step}/{session.totalSteps} · {a.modelUsed}
                </span>
              </div>
              <div className="text-sm font-bold tabular-nums">
                Margin: {a.marginMin >= 0 ? `${a.marginMin}m spare` : `${-a.marginMin}m short`} (P85 {a.marginP85Min}m)
              </div>
            </div>
            <p className="mt-1.5 text-xs">
              At <b>{a.currentStopName} ({a.currentStop})</b>: observed delay <b>+{a.observedDelayAtStop}m</b> → predicted CNB delay <b>+{a.predictedCnbDelayMin}m</b> (actual recorded at CNB: <b>+{a.actualFinalCnbDelayMin}m</b>).
              Train B {a.trainB} departs CNB {a.schedDepCnbB}.
            </p>
            {session.whatChanged && (
              <p className="mt-1 text-xs font-medium">
                Re-anchored at {session.whatChanged.station}: visibility {session.whatChanged.visibilityM}m · margin {session.whatChanged.prevMarginMin}m → {session.whatChanged.newMarginMin}m
              </p>
            )}
          </div>

          <LeafletCorridorMap points={mapPts} title="Historical Fog Replay Route (Actual Observed vs Forecasted)" />

          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-1.5 pr-3">Stop</th>
                  <th className="py-1.5 pr-3">Sched</th>
                  <th className="py-1.5 pr-3">Visibility</th>
                  <th className="py-1.5 pr-3">Delay</th>
                  <th className="py-1.5">State</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {a.stops.map((s) => (
                  <tr key={s.seq} className={s.station === a.currentStop ? "bg-sky-50 font-semibold" : ""}>
                    <td className="py-1.5 pr-3">{s.station} · {s.name}</td>
                    <td className="py-1.5 pr-3">{s.schedArr}</td>
                    <td className="py-1.5 pr-3">{s.visibilityM}m ({s.visBucket})</td>
                    <td className="py-1.5 pr-3">+{s.delayMin}m (P85 +{s.p85DelayMin}m)</td>
                    <td className="py-1.5">
                      <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${s.status === "ACTUAL" ? "bg-sky-100 text-sky-800" : "bg-violet-100 text-violet-800"}`}>
                        {s.label}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}

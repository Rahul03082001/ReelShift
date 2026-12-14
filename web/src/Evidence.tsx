import { useEffect, useState } from "react";
import { api } from "./api";

// Aggregate, labelled numbers from committed reports. The demo's own interactions are never
// presented as evidence, and MovieLens results are never mixed with fixture numbers.
export function Evidence() {
  const [ev, setEv] = useState<Record<string, any> | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    api.evidence().then(setEv, (e) => setErr(String(e.message ?? e)));
  }, []);
  if (err) return <div className="error" role="alert">{err}</div>;
  if (!ev) return <p>Loading evidence…</p>;
  const off = ev.offline;
  return (
    <div className="evidence">
      {off ? (
        <section>
          <h2>Offline evaluation</h2>
          <p className="label-strong">{off.label}</p>
          <table>
            <caption>
              {off.decisions} viewers, same decisions for every system (window C)
            </caption>
            <thead>
              <tr>
                <th>System</th>
                <th>nDCG@10</th>
                <th>Recall@100</th>
                <th>Hit@10</th>
                <th>Coverage@10</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(off.leaderboard).map(([m, v]: [string, any]) => (
                <tr key={m} className={m === off.selection ? "chosen" : ""}>
                  <td>{m}{m === off.selection ? " (chosen)" : ""}</td>
                  <td>{v["ndcg@10"].toFixed(4)}</td>
                  <td>{v["recall@100"].toFixed(4)}</td>
                  <td>{v["hit@10"].toFixed(3)}</td>
                  <td>{v["coverage@10"].toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <h3>Paired differences in nDCG@10 (95% bootstrap intervals)</h3>
          <ul>
            {off.paired.map((b: any) => (
              <li key={b.baseline + b.other}>
                {b.other} vs {b.baseline}: <strong>{b.abs_diff >= 0 ? "+" : ""}{b.abs_diff.toFixed(4)}</strong>{" "}
                [{b.ci95[0].toFixed(4)}, {b.ci95[1].toFixed(4)}]{" "}
                {b.ci95[0] > 0 ? "— better" : b.ci95[1] < 0 ? "— worse" : "— not distinguishable from zero"}
              </li>
            ))}
          </ul>
          <p className="note">Source: {off.source}</p>
        </section>
      ) : (
        <p>No MovieLens validation report found. Run <code>make validate DATA=ml-1m</code>.</p>
      )}
      {ev.locked_test && (
        <section data-testid="locked-test">
          <h2>Locked test</h2>
          <p className="label-strong">{ev.locked_test.label}</p>
          {ev.locked_test.opened ? (
            <>
              {ev.locked_test.forced_rerun && <p className="label-strong">Forced rerun: see the report.</p>}
              <p>
                {ev.locked_test.primary.other} vs {ev.locked_test.primary.baseline}, nDCG@10 on{" "}
                {ev.locked_test.decisions} viewers:{" "}
                <strong>
                  {ev.locked_test.primary.abs_diff >= 0 ? "+" : ""}
                  {ev.locked_test.primary.abs_diff.toFixed(4)}
                </strong>{" "}
                [{ev.locked_test.primary.ci95[0].toFixed(4)}, {ev.locked_test.primary.ci95[1].toFixed(4)}]
              </p>
              <table>
                <thead>
                  <tr>
                    <th>System</th>
                    <th>nDCG@10</th>
                    <th>Recall@100</th>
                    <th>Hit@10</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(ev.locked_test.leaderboard).map(([m, x]: [string, any]) => (
                    <tr key={m} className={m === ev.locked_test.champion ? "chosen" : ""}>
                      <td>{m}{m === ev.locked_test.champion ? " (frozen choice)" : ""}</td>
                      <td>{x["ndcg@10"].toFixed(4)}</td>
                      <td>{x["recall@100"].toFixed(4)}</td>
                      <td>{x["hit@10"].toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="note">Source: {ev.locked_test.source}</p>
            </>
          ) : (
            <p>The numbers above are validation only. The test runs once, on request.</p>
          )}
        </section>
      )}
      <section>
        <h2>Latency</h2>
        {ev.benchmark ? (
          Object.entries(ev.benchmark).map(([d, b]: [string, any]) => (
            <div key={d}>
              <p className="label-strong">{b.label}</p>
              <p>
                {b.machine.cpu}, {b.machine.cpu_count} cores · HTTP included: {String(b.http_included)} ·
                model {b.model_version?.release_id}
              </p>
              <table>
                <thead>
                  <tr>
                    <th>Concurrency</th>
                    <th>Requests</th>
                    <th>p50 ms</th>
                    <th>p95 ms</th>
                    <th>p99 ms</th>
                    <th>Failures</th>
                  </tr>
                </thead>
                <tbody>
                  {b.runs.map((r: any) => (
                    <tr key={r.concurrency}>
                      <td>{r.concurrency}</td>
                      <td>{r.requests}</td>
                      <td>{r.p50_ms}</td>
                      <td>{r.p95_ms}</td>
                      <td>{r.p99_ms}</td>
                      <td>{r.failures}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="note">Target: {b.target}</p>
            </div>
          ))
        ) : (
          <p>No benchmark yet. Run <code>make benchmark</code>.</p>
        )}
      </section>
    </div>
  );
}

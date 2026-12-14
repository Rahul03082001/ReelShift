import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, CatalogItem, Feed, FeedItem, Mode, Profiles, Session } from "./api";
import { Poster } from "./Poster";
import { Evidence } from "./Evidence";

type View = Mode | "evidence";
const VIEWS: { id: View; label: string }[] = [
  { id: "popular", label: "Popular" },
  { id: "for_you", label: "For you" },
  { id: "tonight", label: "Tonight" },
  { id: "evidence", label: "Evidence" },
];
const K = 10;

export default function App() {
  const [meta, setMeta] = useState<Profiles | null>(null);
  const [session, setSession] = useState<Session | null>(null);
  const [view, setView] = useState<View>("for_you");
  const [genre, setGenre] = useState("Comedy");
  const [strength, setStrength] = useState(0.5);
  const [feed, setFeed] = useState<Feed | null>(null);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState("");
  const [selected, setSelected] = useState<FeedItem | null>(null);
  const [seeds, setSeeds] = useState<CatalogItem[]>([]);
  const seq = useRef(0); // drop responses from superseded requests
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);

  const report = (e: unknown) => setError(e instanceof ApiError ? e.message : String(e));

  // ---------------------------------------------------------------- bootstrap
  useEffect(() => {
    (async () => {
      try {
        const m = await api.profiles();
        setMeta(m);
        if (!m.genres.includes("Comedy")) setGenre(m.genres[0]);
        setSeeds((await api.catalog(12)).items);
        try {
          setSession(await api.session());
        } catch (e) {
          if (e instanceof ApiError && e.status === 401) setSession(await api.createSession("blank"));
          else throw e;
        }
      } catch (e) {
        report(e);
      }
    })();
  }, []);

  // ---------------------------------------------------------------- feed
  const load = useCallback(async () => {
    if (!session || view === "evidence") return;
    const mine = ++seq.current;
    setLoading(true);
    setError(null);
    try {
      const f = await api.feed(view, K, view === "tonight" ? genre : undefined, strength);
      if (mine !== seq.current) return; // a newer request owns the screen
      if (f.state_version < session.state_version) return; // stale state
      setFeed(f);
      setNotice(`${VIEWS.find((v) => v.id === view)?.label} feed updated: ${f.items.length} titles`);
    } catch (e) {
      if (mine !== seq.current) return;
      if (e instanceof ApiError && e.status === 401) {
        setSession(null);
        setFeed(null);
      }
      report(e);
    } finally {
      if (mine === seq.current) setLoading(false);
    }
  }, [session, view, genre, strength]);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setSelected(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // ---------------------------------------------------------------- actions
  async function act(fn: () => Promise<Session>, done: string) {
    setBusy(true);
    setError(null);
    try {
      const s = await fn();
      setSession(s);
      setSelected(null);
      setNotice(done);
    } catch (e) {
      if (e instanceof ApiError && e.code === "stale_state") {
        setSession(await api.session());
      }
      report(e);
    } finally {
      setBusy(false);
    }
  }

  const feedback = (it: { item_id: number; title: string }, action: "like" | "hide") =>
    act(
      async () => (await api.feedback(it.item_id, action, session!.state_version)).session,
      `${action === "like" ? "Liked" : "Hid"} ${it.title}`,
    );

  const undo = () => {
    const ev = session?.last_event;
    if (!ev) return;
    return act(async () => (await api.undo(ev.event_id, session!.state_version)).session, "Undid last action");
  };

  const switchProfile = (id: string) =>
    act(async () => {
      try {
        await api.deleteSession();
      } catch {
        /* an expired session is fine to replace */
      }
      return api.createSession(id);
    }, `Now viewing as ${meta?.profiles.find((p) => p.id === id)?.name}`);

  const onTabKey = (e: React.KeyboardEvent, i: number) => {
    const n = VIEWS.length;
    const next = e.key === "ArrowRight" ? (i + 1) % n : e.key === "ArrowLeft" ? (i + n - 1) % n : -1;
    if (next >= 0) {
      e.preventDefault();
      setView(VIEWS[next].id);
      tabRefs.current[next]?.focus();
    }
  };

  // ---------------------------------------------------------------- render
  const lastLabel = session?.last_event
    ? `${session.last_event.action === "like" ? "like" : "hide"}: ${
        [...session.liked, ...session.hidden].find((x) => x.item_id === session.last_event!.item_id)?.title ?? ""
      }`
    : "";

  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <span className="logo" aria-hidden="true">◐</span>
          <div>
            <h1>ReelShift</h1>
            <p className="tag">A movie feed that listens</p>
          </div>
        </div>
        <div className="badges">
          {meta && (
            <span className={`badge ${meta.fixture ? "fixture" : "real"}`}>
              {meta.fixture ? "Fictional demo catalog" : `${meta.dataset} (local)`}
            </span>
          )}
          {feed && view !== "evidence" && (
            <span className="badge" data-testid="backend">
              {feed.backend}
              {feed.model_version ? ` · ${feed.model_version.release_id}` : ""}
            </span>
          )}
        </div>
      </header>

      <section className="viewer" aria-label="Viewer">
        <div className="profiles" role="group" aria-label="Choose a viewer">
          <span className="label">Viewer</span>
          {meta?.profiles.map((p) => (
            <button
              key={p.id}
              className={`chip ${session?.profile === p.id ? "on" : ""}`}
              aria-pressed={session?.profile === p.id}
              onClick={() => switchProfile(p.id)}
              disabled={busy}
              title={p.blurb}
            >
              {p.name}
            </button>
          ))}
        </div>
        <div className="state" aria-live="polite">
          {session && (
            <>
              <span data-testid="likes-count">{session.liked.length} liked</span>
              <span>{session.hidden.length} hidden</span>
              <button className="ghost" onClick={undo} disabled={!session.last_event || busy}>
                Undo{lastLabel ? ` ${lastLabel}` : ""}
              </button>
              <button className="ghost" onClick={() => switchProfile(session.profile)} disabled={busy}>
                Reset demo
              </button>
            </>
          )}
        </div>
      </section>

      <nav className="tabs" role="tablist" aria-label="Feed views">
        {VIEWS.map((v, i) => (
          <button
            key={v.id}
            ref={(el) => {
              tabRefs.current[i] = el;
            }}
            role="tab"
            id={`tab-${v.id}`}
            aria-selected={view === v.id}
            aria-controls="panel"
            tabIndex={view === v.id ? 0 : -1}
            className={view === v.id ? "on" : ""}
            onClick={() => setView(v.id)}
            onKeyDown={(e) => onTabKey(e, i)}
          >
            {v.label}
          </button>
        ))}
      </nav>

      {view === "tonight" && meta && (
        <section className="tonight" aria-label="Tonight controls">
          <label>
            Something
            <select value={genre} onChange={(e) => setGenre(e.target.value)} aria-label="Tonight genre">
              {meta.genres.map((g) => (
                <option key={g}>{g}</option>
              ))}
            </select>
            tonight
          </label>
          <label className="strength">
            Emphasis
            <input
              type="range"
              min={0}
              max={1}
              step={0.1}
              value={strength}
              aria-label="Tonight emphasis"
              onChange={(e) => setStrength(Number(e.target.value))}
            />
            <output>{strength.toFixed(1)}</output>
          </label>
          <button
            className="ghost"
            onClick={() => {
              setStrength(0.5);
              setView("for_you");
            }}
          >
            Clear tonight
          </button>
          <p className="hint">
            A temporary, reversible control: it reorders your usual candidates plus a {genre} list.
            Emphasis 0 gives back your usual feed exactly. Your profile does not change.
          </p>
        </section>
      )}

      <div aria-live="polite" className="sr-only">
        {notice}
      </div>
      {error && (
        <div className="error" role="alert">
          {error}{" "}
          <button className="ghost" onClick={() => (session ? load() : location.reload())}>
            Retry
          </button>
        </div>
      )}

      <main id="panel" role="tabpanel" aria-labelledby={`tab-${view}`}>
        {view === "evidence" ? (
          <Evidence />
        ) : (
          <>
            {feed?.fallback && (
              <div className="fallback" data-testid="fallback">
                <strong>Popularity fallback.</strong> {feed.fallback.message}
              </div>
            )}
            {session && session.liked.length < 3 && view !== "popular" && (
              <section className="onboard" aria-label="Seed picks">
                <h2>
                  {session.liked.length === 0
                    ? "New here? Like a few titles to personalize your feed"
                    : `Nice. Like ${3 - session.liked.length} more to sharpen it (${session.liked.length}/3)`}
                </h2>
                <div className="seeds">
                  {seeds
                    .filter(
                      (s) =>
                        !session.hidden.some((h) => h.item_id === s.item_id) &&
                        !session.liked.some((l) => l.item_id === s.item_id),
                    )
                    .map((s) => (
                      <button key={s.item_id} className="seed" onClick={() => feedback(s, "like")} disabled={busy}>
                        ♥ {s.title}
                      </button>
                    ))}
                </div>
              </section>
            )}
            {feed && view !== "popular" && feed.compare && (
              <p className="compare" data-testid="compare">
                {feed.compare.against === "popular"
                  ? `${feed.compare.overlap_at_k} of ${feed.items.length} also in Popular (same titles removed)`
                  : `${feed.compare.new_to_top_k} new to your top ${feed.k} for tonight · ${feed.compare.overlap_at_k} kept`}
              </p>
            )}
            {loading && !feed && <div className="grid">{Array.from({ length: 10 }, (_, i) => <div key={i} className="card skeleton" />)}</div>}
            {feed && feed.items.length === 0 && (
              <div className="empty">No unseen titles left. Undo a hide or reset the demo.</div>
            )}
            {feed && feed.items.length > 0 && (
              <ol className={`grid ${loading ? "dim" : ""}`} aria-label={`${view} feed`} aria-busy={loading}>
                {feed.items.map((it) => (
                  <Card
                    key={it.item_id}
                    it={it}
                    mode={feed.mode}
                    busy={busy}
                    onLike={() => feedback(it, "like")}
                    onHide={() => feedback(it, "hide")}
                    onDetails={() => setSelected(it)}
                  />
                ))}
              </ol>
            )}
            {feed && (
              <footer className="trace">
                <span>trace {feed.trace_id}</span>
                <span>state v{feed.state_version}</span>
                <span>server {feed.timings_ms.total?.toFixed(1)} ms</span>
                <span>
                  candidates:{" "}
                  {Object.entries(feed.candidates)
                    .map(([k, v]) => `${k} ${v}`)
                    .join(", ")}
                </span>
              </footer>
            )}
          </>
        )}
      </main>

      {selected && feed && <Details it={selected} feed={feed} onClose={() => setSelected(null)} />}
    </div>
  );
}

function Badge({ it, mode }: { it: FeedItem; mode: Mode }) {
  if (mode === "for_you" && it.compare && "popular_rank" in it.compare) {
    const r = it.compare.popular_rank;
    return <span className="move">{r ? `#${r} in Popular` : "Not in Popular top 10"}</span>;
  }
  if (mode === "tonight" && it.compare) {
    const u = it.compare.usual_rank;
    if (u == null) return <span className="move new">New to top 10</span>;
    if (u === it.rank) return <span className="move">Same as usual</span>;
    return <span className={`move ${u > it.rank ? "up" : "down"}`}>{u > it.rank ? "▲" : "▼"} from #{u}</span>;
  }
  return null;
}

function Card(props: {
  it: FeedItem;
  mode: Mode;
  busy: boolean;
  onLike: () => void;
  onHide: () => void;
  onDetails: () => void;
}) {
  const { it, mode, busy } = props;
  return (
    <li className="card" data-testid="card" data-item={it.item_id}>
      <div className="art">
        <Poster id={it.item_id} title={it.title} genres={it.genres} />
        <span className="rank">{it.rank}</span>
        <Badge it={it} mode={mode} />
      </div>
      <div className="body">
        <h3 className="title">{it.title}</h3>
        <p className="genres">{it.genres.join(" · ")}</p>
        <p className="why">{it.why}</p>
        <div className="actions">
          <button onClick={props.onLike} disabled={busy} aria-label={`Like ${it.title}`}>
            ♥ Like
          </button>
          <button onClick={props.onHide} disabled={busy} aria-label={`Hide ${it.title}`}>
            Hide
          </button>
          <button className="ghost" onClick={props.onDetails} aria-label={`Why ${it.title}`}>
            Why?
          </button>
        </div>
      </div>
    </li>
  );
}

function Details({ it, feed, onClose }: { it: FeedItem; feed: Feed; onClose: () => void }) {
  const ref = useRef<HTMLButtonElement>(null);
  useEffect(() => ref.current?.focus(), [it]);
  const src = Object.entries(it.sources).filter(([k, v]) => v != null && k !== "because_of");
  return (
    <aside className="details" role="dialog" aria-modal="false" aria-label={`Why ${it.title}`}>
      <button ref={ref} className="ghost close" onClick={onClose} aria-label="Close explanation">
        ✕
      </button>
      <h2>{it.title}</h2>
      <p className="why big">{it.why}</p>
      <dl>
        {src.map(([k, v]) => (
          <div key={k}>
            <dt>{k === "retrieval" ? "Where it came from" : k === "ranking" ? "How it was ordered" : k}</dt>
            <dd>{String(v)}</dd>
          </div>
        ))}
        {it.signals &&
          Object.entries(it.signals).map(([k, v]) => (
            <div key={k}>
              <dt>{k.replace(/_/g, " ")}</dt>
              <dd>{v}</dd>
            </div>
          ))}
      </dl>
      <p className="note">
        {feed.fallback
          ? "This list is the popularity fallback, so there is no personal explanation."
          : "“More like …” names the liked title whose removal lowers this title's two-tower score the most. The learned ranker's ordering is not attributed per title."}
      </p>
    </aside>
  );
}

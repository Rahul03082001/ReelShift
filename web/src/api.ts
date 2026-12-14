// Typed client for the ReelShift demo API. Same-origin only: the session is an HTTP-only
// cookie the page cannot read, so nothing here stores a token.

export type Mode = "popular" | "for_you" | "tonight";

export interface ItemRef {
  item_id: number;
  title: string;
}

export interface Session {
  profile: string;
  profile_name: string;
  state_version: number;
  liked: ItemRef[];
  hidden: ItemRef[];
  last_event: { event_id: string; action: "like" | "hide"; item_id: number } | null;
}

export interface FeedItem {
  item_id: number;
  title: string;
  year: number | null;
  genres: string[];
  rank: number;
  why: string;
  score?: number;
  sources: Record<string, string | number | null>;
  signals?: Record<string, number>;
  compare?: { popular_rank?: number | null; usual_rank?: number | null; in_usual_top_k?: boolean };
  genre_match?: boolean;
}

export interface Feed {
  mode: Mode;
  k: number;
  dataset: string;
  fixture: boolean;
  state_version: number;
  trace_id: string;
  backend: string;
  model_version: { release_id: string; pipeline: string } | null;
  fallback: { reason: string; message: string } | null;
  candidates: Record<string, number>;
  compare?: { against: string; overlap_at_k: number; new_to_top_k?: number };
  tonight?: { genre: string; strength: number };
  items: FeedItem[];
  short: boolean;
  timings_ms: Record<string, number>;
}

export interface Profiles {
  profiles: { id: string; name: string; blurb: string }[];
  genres: string[];
  dataset: string;
  fixture: boolean;
}

export interface CatalogItem {
  item_id: number;
  title: string;
  year: number | null;
  genres: string[];
}

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string) {
    super(message);
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response;
  try {
    r = await fetch(path, {
      credentials: "same-origin",
      headers: init?.body ? { "Content-Type": "application/json" } : undefined,
      ...init,
    });
  } catch {
    throw new ApiError(0, "network", "Cannot reach the ReelShift service. Is it running?");
  }
  const body = await r.json().catch(() => ({}));
  if (!r.ok) {
    const e = body?.error ?? {};
    throw new ApiError(r.status, e.code ?? "error", e.message ?? `Request failed (${r.status})`);
  }
  return body as T;
}

export const api = {
  profiles: () => call<Profiles>("/v1/profiles"),
  catalog: (limit = 24, genre?: string) =>
    call<{ items: CatalogItem[] }>(
      `/v1/catalog?limit=${limit}` + (genre ? `&genre=${encodeURIComponent(genre)}` : ""),
    ),
  session: () => call<Session>("/v1/sessions/current"),
  createSession: (profile: string) =>
    call<Session>("/v1/sessions", { method: "POST", body: JSON.stringify({ profile }) }),
  deleteSession: () => call<{ deleted: boolean }>("/v1/sessions/current", { method: "DELETE" }),
  feed: (mode: Mode, k: number, genre?: string, strength?: number) => {
    const q = new URLSearchParams({ mode, k: String(k) });
    if (mode === "tonight" && genre) {
      q.set("genre", genre);
      q.set("strength", String(strength ?? 0.5));
    }
    return call<Feed>(`/v1/feed?${q}`);
  },
  feedback: (item_id: number, action: "like" | "hide", expected_version: number) =>
    call<{ applied: boolean; session: Session }>("/v1/feedback", {
      method: "POST",
      body: JSON.stringify({
        event_id: crypto.randomUUID(),
        request_id: crypto.randomUUID(),
        item_id,
        action,
        expected_version,
      }),
    }),
  undo: (event_id: string, expected_version: number) =>
    call<{ applied: boolean; session: Session }>("/v1/undo", {
      method: "POST",
      body: JSON.stringify({ event_id, expected_version }),
    }),
  evidence: () => call<Record<string, any>>("/v1/evidence"),
  ready: () => call<Record<string, any>>("/health/ready"),
};

// Original generated artwork: a deterministic gradient and shapes from the item ID and its
// first genre. No third-party images or real posters.

const HUES: Record<string, number> = {
  Action: 8, Adventure: 28, Animation: 300, "Children's": 48, Comedy: 52, Crime: 350,
  Documentary: 190, Drama: 215, Fantasy: 275, "Film-Noir": 230, Horror: 0, Musical: 320,
  Mystery: 255, Romance: 335, "Sci-Fi": 185, Thriller: 205, War: 95, Western: 35,
};

function hash(n: number): number {
  let x = (n ^ 0x9e3779b9) >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) >>> 0;
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
}

export function Poster({ id, title, genres }: { id: number; title: string; genres: string[] }) {
  const h = hash(id);
  const hue = HUES[genres[0]] ?? h % 360;
  const hue2 = (hue + 30 + (h % 60)) % 360;
  const words = title.replace(/\(\d{4}\)\s*$/, "").replace(/^The /, "").split(/\s+/);
  const initials = words.slice(0, 2).map((w) => w[0]).join("").toUpperCase();
  const cx = 20 + (h % 60);
  const cy = 20 + ((h >>> 8) % 50);
  const r = 18 + ((h >>> 16) % 22);
  const gid = `g${id}`;
  return (
    <svg viewBox="0 0 100 140" preserveAspectRatio="xMidYMid slice" className="poster" role="img" aria-label={`Artwork for ${title}`}>
      <defs>
        <linearGradient id={gid} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor={`hsl(${hue} 55% 42%)`} />
          <stop offset="1" stopColor={`hsl(${hue2} 60% 18%)`} />
        </linearGradient>
      </defs>
      <rect width="100" height="140" fill={`url(#${gid})`} />
      <circle cx={cx} cy={cy} r={r} fill={`hsl(${hue2} 70% 70% / 0.25)`} />
      <rect x="0" y={95 - (h % 20)} width="100" height="3" fill="hsl(0 0% 100% / 0.25)" />
      <text x="50" y="80" textAnchor="middle" className="poster-initials">
        {initials}
      </text>
    </svg>
  );
}

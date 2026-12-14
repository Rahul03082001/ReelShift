# Demo script (60–90 seconds)

Two ways to run it. `make demo` performs the same six steps against the real API and checks
each one. It exits non-zero if any check fails. The UI walk-through below is the same story,
clicked by hand. No recording has been made.

```bash
make demo
```

```bash
make web-setup && make web && make serve
```

Open <http://127.0.0.1:8765>. The badge in the top right says **Fictional demo catalog** and
names the active backend and release.

| # | Do this in the UI | What to point out | Checked by `make demo` |
| --- | --- | --- | --- |
| 1 | Click **Blank start**, then **For you** | The orange banner: "Popularity fallback … not a personalized guess" | The feed is the labelled `no_likes` fallback |
| 2 | Like three science-fiction seed picks | The banner disappears; the backend reads "two-tower → learned ranker"; the line "N of 10 also in Popular" compares against Popular with the same titles removed; **Why?** shows "More like …" and the retrieval rank | Personalized after 3 likes; liked titles excluded from For you and Popular; every "More like X" names a real like |
| 3 | Open **Tonight**, choose **Comedy**, leave emphasis at 0.5 | Green "▲ from #24" badges: titles entering the top 10 and the signal ("Comedy match") | New titles enter the top 10; emphasis 0 returns the exact usual list |
| 4 | Hide the first card, then **Undo**, then **Clear tonight** | "1 hidden" → "0 hidden"; the original order returns | Hide removes the title; undo restores the exact order for the fixed model |
| 5 | Click **Juno**, then **Nova** | Different feeds; each profile's likes stay its own | Two sessions get different feeds; no cross-session effect |
| 6 | Open **Evidence** | The MovieLens validation table and latency on named hardware, labelled apart from this fictional demo; the locked-test status | The evidence comes from reports; no excluded title was ever served |

Script lines for step 6, from the reports: "On MovieLens 1M validation, the full learned ranker
beats item-CF by +0.034 nDCG@10 (95% CI +0.025 to +0.043). Against popularity it is within
noise (+0.005, CI −0.002 to +0.012). On the locked test, run once after freezing, the
served pipeline was again within noise of popularity (+0.004, CI −0.003 to +0.010) while
covering six times more of the catalog. Feed latency is 7.4 ms p95 at concurrency 4 on an Apple
M4, HTTP included. None of this was measured on this demo."

On MovieLens (`make serve DATA=ml-1m`), only **Blank start** exists. A visitor cannot pick a
MovieLens viewer.

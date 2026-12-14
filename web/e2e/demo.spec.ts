import { expect, Page, test } from "@playwright/test";

const order = (page: Page) =>
  page.locator('[data-testid="card"]').evaluateAll((els) => els.map((e) => e.getAttribute("data-item")));

async function likeSeeds(page: Page, n: number) {
  for (let i = 1; i <= n; i++) {
    await page.locator(".seeds button").first().click();
    await expect(page.getByTestId("likes-count")).toHaveText(`${i} liked`);
  }
}

// The demo script's viewer: three science-fiction likes (no comedies), picked from the
// seed list by genre so the test does not depend on the seed order or the trained model.
async function likeSciFiSeeds(page: Page, n: number) {
  const { items } = await (await page.request.get("/v1/catalog?limit=12")).json();
  const scifi = items.filter((s: any) => s.genres.includes("Sci-Fi") && !s.genres.includes("Comedy"));
  expect(scifi.length).toBeGreaterThanOrEqual(n);
  for (let i = 0; i < n; i++) {
    await page.getByRole("button", { name: `♥ ${scifi[i].title}` }).click();
    await expect(page.getByTestId("likes-count")).toHaveText(`${i + 1} liked`);
  }
}

test("blank start, three likes, compare, tonight, hide, undo, clear", async ({ page }) => {
  await page.goto("/");
  // 1. blank viewer: labelled popularity fallback
  await expect(page.getByTestId("fallback")).toContainText("Popularity fallback");
  await expect(page.getByTestId("backend")).toContainText("popularity (fallback)");
  await expect(page.getByText("Fictional demo catalog")).toBeVisible();

  // 2. three likes -> personalized, compared with Popular on the same exclusions
  await likeSciFiSeeds(page, 3);
  await expect(page.getByTestId("fallback")).toHaveCount(0);
  await expect(page.getByTestId("backend")).toContainText("learned ranker");
  await expect(page.getByTestId("compare")).toContainText("also in Popular");
  await expect(page.locator('[data-testid="card"]')).toHaveCount(10);
  const forYou = await order(page);

  // 3. temporary intent: a genre missing from the usual top 10 must bring new titles in.
  // Comedy, as in the demo script, unless this model already put a comedy there.
  const usualGenres = new Set(
    (await page.locator('[data-testid="card"] .genres').allTextContents()).flatMap((t) => t.split(" · ")),
  );
  await page.getByRole("tab", { name: "Tonight" }).click();
  const options = await page.getByLabel("Tonight genre").locator("option").allTextContents();
  const tonight = ["Comedy", ...options].find((g) => !usualGenres.has(g));
  expect(tonight, "some genre is absent from the usual top 10").toBeTruthy();
  await page.getByLabel("Tonight genre").selectOption(tonight!);
  await expect(page.getByTestId("compare")).not.toContainText(/^0 new/);
  await expect(page.getByTestId("compare")).toContainText("new to your top 10");
  await expect(page.locator(".move.new, .move.up").first()).toBeVisible();
  expect(await order(page)).not.toEqual(forYou);

  // emphasis 0 returns the exact original list
  await page.getByLabel("Tonight emphasis").fill("0");
  await expect.poll(() => order(page)).toEqual(forYou);

  // clear tonight -> back to the usual feed, same order
  await page.getByRole("button", { name: "Clear tonight" }).click();
  await expect(page.getByRole("tab", { name: "For you" })).toHaveAttribute("aria-selected", "true");
  await expect.poll(() => order(page)).toEqual(forYou);

  // 4. hide the top title, then undo restores the original order
  const first = page.locator('[data-testid="card"]').first();
  const title = (await first.locator(".title").textContent())!;
  await page.getByRole("button", { name: `Hide ${title}` }).click();
  await expect(page.locator(".title", { hasText: title })).toHaveCount(0);
  await expect(page.getByText("1 hidden")).toBeVisible();
  await page.getByRole("button", { name: /^Undo hide/ }).click();
  await expect(page.getByText("0 hidden")).toBeVisible();
  await expect.poll(() => order(page)).toEqual(forYou);
});

test("profile change and session isolation", async ({ page, browser }) => {
  await page.goto("/");
  await likeSeeds(page, 1);
  await page.getByRole("button", { name: "Juno" }).click();
  await expect(page.getByRole("button", { name: "Juno" })).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("likes-count")).toHaveText("8 liked");
  await expect(page.getByTestId("backend")).toContainText("learned ranker");
  const juno = await order(page);

  // a second visitor gets an independent blank session
  const other = await browser.newContext();
  const p2 = await other.newPage();
  await p2.goto("/");
  await expect(p2.getByTestId("likes-count")).toHaveText("0 liked");
  await expect(p2.getByTestId("fallback")).toBeVisible();
  expect(await order(p2)).not.toEqual(juno);
  await other.close();
  // the first visitor is unaffected
  await page.reload();
  await expect(page.getByTestId("likes-count")).toHaveText("8 liked");
});

test("keyboard controls", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("fallback")).toBeVisible();
  const forYouTab = page.getByRole("tab", { name: "For you" });
  await forYouTab.focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("tab", { name: "Tonight" })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByRole("tab", { name: "Tonight" })).toBeFocused();
  await page.keyboard.press("ArrowLeft");
  await expect(forYouTab).toHaveAttribute("aria-selected", "true");

  // like with the keyboard
  await page.locator(".seeds button").first().focus();
  await page.keyboard.press("Enter");
  await expect(page.getByTestId("likes-count")).toHaveText("1 liked");

  // open and close the explanation with the keyboard
  const why = page.getByRole("button", { name: /^Why / }).first();
  await why.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("dialog")).toBeVisible();
  await expect(page.getByRole("button", { name: "Close explanation" })).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
});

test("evidence view keeps sources apart", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("tab", { name: "Evidence" }).click();
  await expect(page.getByRole("heading", { name: "Latency" })).toBeVisible();
  const off = page.getByRole("heading", { name: "Offline evaluation" });
  if (await off.count()) {
    await expect(page.getByText(/MovieLens 1M, offline validation window C/)).toBeVisible();
    await expect(page.getByText(/Not measured on this demo/)).toBeVisible();
  }
});

test("mobile layout @mobile", async ({ page }) => {
  await page.goto("/");
  await likeSeeds(page, 3);
  const cards = page.locator('[data-testid="card"]');
  await expect(cards).toHaveCount(10);
  const [a, b, c] = await Promise.all([0, 1, 2].map((i) => cards.nth(i).boundingBox()));
  expect(Math.abs(a!.y - b!.y)).toBeLessThan(2); // two per row
  expect(c!.y).toBeGreaterThan(a!.y + a!.height - 1);
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  await page.getByRole("button", { name: /^Why / }).first().click();
  const sheet = await page.getByRole("dialog").boundingBox();
  const vp = page.viewportSize()!;
  expect(sheet!.y + sheet!.height).toBeLessThanOrEqual(vp.height + 1); // bottom sheet fits
  await page.getByRole("button", { name: "Close explanation" }).click();
  await page.getByRole("button", { name: /^Hide / }).first().click();
  await expect(page.getByText("1 hidden")).toBeVisible();
});

import { expect, test } from "@playwright/test";

// `make screenshot`: the README image. Fictional fixture data only.
test("README product screenshot @screenshot", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Nova", exact: true }).click();
  await expect(page.getByTestId("backend")).toContainText("learned ranker");
  await page.getByRole("tab", { name: "Tonight" }).click();
  await page.getByLabel("Tonight genre").selectOption("Comedy");
  await expect(page.getByTestId("compare")).toContainText("new to your top 10");
  await expect(page.locator('[data-testid="card"]')).toHaveCount(10);
  await page.screenshot({ path: "../docs/img/reelshift-feed.png" });
});

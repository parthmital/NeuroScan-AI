import { expect, test } from "@playwright/test";
import {
	expectAccessible,
	expectNoSidewaysScroll,
	signUp,
	uploadCase,
} from "./support";

for (const colorScheme of ["light", "dark"] as const) {
	test(`every screen passes axe and fits its width (${colorScheme})`, async ({
		page,
	}) => {
		await page.emulateMedia({ colorScheme });
		for (const path of ["/login", "/register", "/no-such-page"]) {
			await page.goto(path);
			await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
			await expectAccessible(page);
			await expectNoSidewaysScroll(page);
		}
		await signUp(page);
		await uploadCase(page, "Sam Okafor");
		await expect(
			page.getByRole("application", { name: /^Axial view/ }),
		).toBeVisible();
		await expectAccessible(page);
		await expectNoSidewaysScroll(page);
		for (const path of ["/", "/upload", "/scans", "/reports", "/settings"]) {
			await page.goto(path);
			await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
			await page.waitForLoadState("networkidle");
			await expectAccessible(page);
			await expectNoSidewaysScroll(page);
		}
	});
}

test("keyboard users can skip to content and use the theme picker", async ({
	page,
}) => {
	await signUp(page);
	await page.goto("/settings");
	await expect(page.getByRole("heading", { name: "Settings" })).toBeVisible();
	await page.keyboard.press("Tab");
	await expect(
		page.getByRole("link", { name: "Skip to Main Content" }),
	).toBeFocused();
	await page.keyboard.press("Enter");
	await expect(page.locator("#main-content")).toBeFocused();

	await page.getByRole("tab", { name: "Appearance" }).click();
	await page.getByRole("radio", { name: /^Light/ }).focus();
	await page.keyboard.press("ArrowRight");
	const dark = page.getByRole("radio", { name: /^Dark/ });
	await expect(dark).toBeFocused();
	await expect(dark).toBeChecked();
	await expect(page.locator("html")).toHaveClass(/dark/);
});

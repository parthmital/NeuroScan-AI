import { expect, test } from "@playwright/test";
import { CASE, mriFile, PASSWORD, signUp, uploadCase } from "./support";

test("a case goes from upload to a report, then is deleted", async ({
	page,
}) => {
	const cspErrors: string[] = [];
	page.on("console", (message) => {
		if (message.text().includes("Content Security Policy")) {
			cspErrors.push(message.text());
		}
	});
	await signUp(page);
	await uploadCase(page, "Sam Okafor");

	await expect(
		page.getByRole("application", { name: /^Axial view, slice 5 of 8/ }),
	).toBeVisible();
	await page.getByRole("tab", { name: "Report" }).click();
	await expect(page.getByRole("tabpanel").getByText("Glioma")).toBeVisible();

	const download = page.waitForEvent("download");
	await page.getByRole("button", { name: "Export CSV" }).first().click();
	expect((await download).suggestedFilename()).toMatch(/^scan-.*-report\.csv$/);

	await page.goto("/scans");
	await page.getByRole("button", { name: "Delete Sam Okafor" }).click();
	await page.getByRole("button", { name: "Delete Scan" }).click();
	await expect(page.getByText("No Scans Yet")).toBeVisible();
	expect(cspErrors).toEqual([]);
});

test("the slice viewer works from the keyboard", async ({ page }) => {
	await signUp(page);
	await uploadCase(page, "Sam Okafor");
	const axial = page.getByRole("application", { name: /^Axial view/ });
	await axial.focus();
	await page.keyboard.press("ArrowUp");
	await expect(axial).toHaveAccessibleName(/slice 6 of 8/);
	await page.keyboard.press("Home");
	await expect(axial).toHaveAccessibleName(/slice 1 of 8/);
});

test("scans open from the library by keyboard, without patient names in the tab title", async ({
	page,
}) => {
	await signUp(page);
	await uploadCase(page, "Sam Okafor");
	await page.goto("/scans");
	await page.getByRole("link", { name: "Sam Okafor" }).focus();
	await page.keyboard.press("Enter");
	await expect(page).toHaveURL(/\/scan\/scan-/);
	await expect(page).toHaveTitle("Scan Details | NeuroScan AI");
});

test("files the server would refuse are caught before upload", async ({
	page,
}) => {
	await signUp(page);
	await page.goto("/upload");
	await page
		.locator('input[type="file"]')
		.setInputFiles([...CASE, mriFile("copy_t2.nii"), mriFile("brain.nii")]);
	await expect(page.getByRole("alert")).toContainText("marked Unassigned");
	await expect(page.getByRole("alert")).toContainText("extra T2 file");
	const start = page.getByRole("button", { name: /Start Processing/ });
	await expect(start).toBeDisabled();
	await page.getByRole("button", { name: "Remove copy_t2.nii" }).click();
	await page.getByRole("button", { name: "Remove brain.nii" }).click();
	await expect(start).toBeEnabled();
});

test("a failed request offers a retry that recovers", async ({ page }) => {
	await signUp(page);
	await page.route("**/api/scans?*", (route) =>
		route.fulfill({ status: 400, json: { detail: "Temporary problem." } }),
	);
	await page.goto("/scans");
	await expect(page.getByRole("alert")).toContainText("Temporary problem.");
	await page.unroute("**/api/scans?*");
	await page.getByRole("button", { name: "Try Again" }).click();
	await expect(page.getByText("No Scans Yet")).toBeVisible();
});

test("sign-out ends the session, and a failed sign-out says so", async ({
	page,
}) => {
	const username = await signUp(page);
	const signOut = async () => {
		await page.getByRole("button", { name: "Account Menu" }).click();
		await page.getByRole("menuitem", { name: "Sign Out" }).click();
	};
	await page.route("**/api/auth/logout", (route) => route.abort());
	await signOut();
	await expect(page.getByText("Could not sign you out.")).toBeVisible();
	await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();

	await page.unroute("**/api/auth/logout");
	await signOut();
	await expect(page.getByRole("heading", { name: "Sign In" })).toBeVisible();
	await page.goto("/reports");
	await expect(page).toHaveURL(/\/login$/);

	await page.getByLabel("Username").fill(username);
	await page.getByLabel("Password").fill(PASSWORD);
	await page.getByRole("button", { name: "Sign In" }).click();
	await expect(page).toHaveURL(/\/reports$/);
});

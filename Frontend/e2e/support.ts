import AxeBuilder from "@axe-core/playwright";
import { expect, type Page } from "@playwright/test";

export const PASSWORD = "correct-horse-battery";
/** Matches the mask size the backend's fake engine writes. */
const DIMS = [16, 16, 8] as const;
const HEADER_BYTES = 352;

/** A small valid NIfTI-1 volume with float32 voxels. */
const nifti = () => {
	const voxels = DIMS[0] * DIMS[1] * DIMS[2];
	const buffer = Buffer.alloc(HEADER_BYTES + voxels * 4);
	buffer.writeInt32LE(348, 0);
	[3, ...DIMS, 1, 1, 1, 1].forEach((d, i) =>
		buffer.writeInt16LE(d, 40 + i * 2),
	);
	buffer.writeInt16LE(16, 70); // datatype: float32
	buffer.writeInt16LE(32, 72); // bits per voxel
	for (let i = 0; i < 4; i++) buffer.writeFloatLE(1, 76 + i * 4);
	buffer.writeFloatLE(HEADER_BYTES, 108); // where the voxels start
	buffer.writeFloatLE(1, 112); // intensity slope
	buffer.write("n+1\0", 344, "latin1");
	for (let i = 0; i < voxels; i++) {
		buffer.writeFloatLE(i, HEADER_BYTES + i * 4);
	}
	return buffer;
};

export const mriFile = (name: string) => ({
	name,
	mimeType: "application/octet-stream",
	buffer: nifti(),
});

export const CASE = ["flair", "t1", "t1ce", "t2"].map((m) =>
	mriFile(`case_${m}.nii`),
);

/** Registers a fresh account through the UI and lands on the dashboard. */
export const signUp = async (page: Page) => {
	const username = `u${crypto.randomUUID().slice(0, 12)}`;
	await page.goto("/register");
	await page.getByLabel("Full Name").fill("Alex Rivera");
	await page.getByLabel("Email Address").fill(`${username}@example.org`);
	await page.getByLabel("Username").fill(username);
	await page.getByLabel("Password").fill(PASSWORD);
	await page.getByRole("button", { name: "Create Account" }).click();
	await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
	return username;
};

/** Uploads one complete case and waits for its results. */
export const uploadCase = async (page: Page, patientName: string) => {
	await page.goto("/upload");
	await page.locator('input[type="file"]').setInputFiles(CASE);
	await page.getByLabel("Patient Name").fill(patientName);
	await page
		.getByRole("button", { name: "Start Processing (4 files)" })
		.click();
	await expect(page.getByRole("heading", { name: patientName })).toBeVisible();
	// Processing runs in the background, so a busy machine delays it.
	await expect(page.getByRole("button", { name: "Open PDF" })).toBeVisible({
		timeout: 30_000,
	});
};

export const expectAccessible = async (page: Page) => {
	// Entry animations blend colours; measure contrast once they finish.
	await page.evaluate(() =>
		Promise.all(
			document
				.getAnimations()
				.filter((a) => a.effect?.getTiming().iterations !== Infinity)
				.map((a) => a.finished.catch(() => undefined)),
		),
	);
	const { violations } = await new AxeBuilder({ page })
		.withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"])
		.analyze();
	// Soft, so one run reports every screen.
	expect
		.soft(
			violations.map(
				(v) => `${v.id}: ${v.nodes.map((n) => n.target).join(" | ")}`,
			),
			page.url(),
		)
		.toEqual([]);
};

export const expectNoSidewaysScroll = async (page: Page) =>
	expect(
		await page.evaluate(
			() =>
				document.documentElement.scrollWidth -
				document.documentElement.clientWidth,
		),
	).toBeLessThanOrEqual(0);

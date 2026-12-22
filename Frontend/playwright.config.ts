import { existsSync } from "node:fs";
import path from "node:path";
import { defineConfig, devices } from "@playwright/test";

// Own ports, so the tests never touch a running `npm run dev`.
const API_PORT = 8010;
const WEB_PORT = 8090;

const venvPython = path.resolve(
	import.meta.dirname,
	"../.venv",
	process.platform === "win32" ? "Scripts/python.exe" : "bin/python",
);
const python = existsSync(venvPython) ? `"${venvPython}"` : "python";

export default defineConfig({
	testDir: "e2e",
	fullyParallel: true,
	workers: 2,
	forbidOnly: Boolean(process.env.CI),
	reporter: "list",
	// The first page load compiles WebGL shaders in software on CI.
	timeout: 60_000,
	expect: { timeout: 15_000 },
	use: {
		baseURL: `http://localhost:${WEB_PORT}`,
		trace: "retain-on-failure",
		screenshot: "only-on-failure",
	},
	projects: [
		{ name: "desktop", use: { ...devices["Desktop Chrome"] } },
		{ name: "phone", use: { ...devices["Pixel 7"] } },
	],
	webServer: [
		{
			command: `${python} -m tests.e2e_server --port ${API_PORT}`,
			cwd: "../Backend",
			url: `http://127.0.0.1:${API_PORT}/api/ready`,
			timeout: 120_000,
		},
		{
			// The production build with its security headers, not the dev server.
			command: `npm run build && npm run preview -- --port ${WEB_PORT}`,
			env: { VITE_DEV_API_TARGET: `http://127.0.0.1:${API_PORT}` },
			url: `http://localhost:${WEB_PORT}`,
			timeout: 120_000,
		},
	],
});

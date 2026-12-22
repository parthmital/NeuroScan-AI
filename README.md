# NeuroScan AI

NeuroScan AI is a full-stack web application and research repository for brain tumour analysis from MRI scans. A user uploads MRI files in NIfTI format, and the backend runs three PyTorch models in sequence:

1. **Detection**: an EfficientNet-B0 decides whether a tumour is present.
2. **Classification**: a second EfficientNet-B0 labels the tumour as glioma, meningioma or pituitary.
3. **Segmentation**: a 3D SegResNet outlines the Whole Tumour (WT), Tumour Core (TC) and Enhancing Tumour (ET) when all four modalities (FLAIR, T1, T1CE, T2) are uploaded.

The React frontend shows the results in a multi-planar viewer: linked axial, coronal and sagittal views with the segmentation overlay, plus a 3D volume rendering. The repository also holds, under [`Materials/`](Materials/), the three Kaggle notebooks that trained the deployed models while benchmarking nine 2D backbones for detection, the same nine for classification, and three 3D segmentation networks with a region-adaptive hybrid CNN-transformer ensemble validated on an external cohort, their downloaded outputs, and the LaTeX sources of the two related papers.

No clinical validation is recorded in this repository. Treat every output as a research result, not a diagnosis.

## Screenshots

### Scan viewer

Linked axial, coronal and sagittal views with the WT/TC/ET segmentation overlay, a 3D rendering, display controls and measurements.

![Scan viewer](Materials/Screenshots/scan-viewer.png)

### Dashboard

Scan counts, recent scans and the tumour volume chart.

![Dashboard](Materials/Screenshots/dashboard.png)

### Upload scan

Drag-and-drop upload of FLAIR, T1, T1CE and T2 NIfTI volumes.

![Upload scan](Materials/Screenshots/upload-scan.png)

### Scan library

Search, edit and delete processed scans.

![Scan library](Materials/Screenshots/scan-library.png)

### Reports

PDF and CSV reports for completed scans, with "Export All as CSV".

![Reports](Materials/Screenshots/reports.png)

## Contents

- [Screenshots](#screenshots)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Configuration](#configuration)
- [Running the application](#running-the-application)
- [API reference](#api-reference)
- [Data storage](#data-storage)
- [Research notebooks and results](#research-notebooks-and-results)
- [Papers and presentation materials](#papers-and-presentation-materials)
- [Testing and code quality](#testing-and-code-quality)
- [Troubleshooting](#troubleshooting)
- [Known limitations](#known-limitations)
- [Security notes](#security-notes)
- [Project metrics](#project-metrics)
- [Contributing](#contributing)
- [Documentation](#documentation)

## Quick start

These steps start the backend on `127.0.0.1:8000` and the frontend on `localhost:8080` on one machine. Run every command from the repository root.

### Prerequisites

| Tool    | Version                                                        | Why                                                 |
| ------- | -------------------------------------------------------------- | --------------------------------------------------- |
| Python  | 3.11 (pinned in [`.python-version`](.python-version))          | Runs the FastAPI backend and PyTorch                |
| Node.js | 22 or newer; CI uses 24 ([`Frontend/.nvmrc`](Frontend/.nvmrc)) | Runs `npm run dev`, the Vite 8 dev server and build |
| npm     | Comes with Node.js                                             | Installs frontend packages from `package-lock.json` |
| Git     | Any recent version                                             | Clones the repository                               |

### Steps

1. **Model weights (automatic).** The root [`.gitignore`](.gitignore) excludes `*.pth`, so a fresh clone does **not** contain them. They are hosted as assets of the [`weights-v1` GitHub release](https://github.com/parthmital/NeuroScan-AI/releases/tag/weights-v1), and `npm run dev` downloads any missing file and checks its SHA-256 before saving it. No account is needed; if `GH_TOKEN`, `GITHUB_TOKEN` or a [GitHub CLI](https://cli.github.com/) login is available it is used for a higher API rate limit. The backend reads them from these paths by default (override with the variables in [Configuration](#configuration)):

   | File                                                                     | Release asset                       | Size    | Used for         |
   | ------------------------------------------------------------------------ | ----------------------------------- | ------- | ---------------- |
   | `Materials/Notebooks/binary-detection/weights/deploy/EfficientNetB0.pth` | `detection-EfficientNetB0.pth`      | 16.3 MB | Tumour detection |
   | `Materials/Notebooks/classification/weights/deploy/EfficientNetB0.pth`   | `classification-EfficientNetB0.pth` | 16.3 MB | Tumour type      |
   | `Materials/Notebooks/segmentation/weights/deploy/SegResNet.pth`          | `segmentation-SegResNet.pth`        | 79.7 MB | 3D segmentation  |

   To place them by hand, download the assets, rename them to the paths above and compare against the release's `SHA256SUMS`. They are the notebooks' exported checkpoints (segmentation is `weights/segresnet/segresnet_seed42.pth` unchanged). The backend loads them with `torch.load(weights_only=True)`, so a weights file cannot run code. Without them the app still starts: missing detection or classification weights disable uploads, and a missing segmentation file skips segmentation.

2. **Set up and start everything.**

   ```sh
   npm run dev
   ```

   The first run creates `.venv`, installs `Backend/requirements-dev.txt` into it (PyTorch makes this a large download), runs `npm ci` in `Frontend/`, and writes a development `.env` with freshly generated `JWT_SECRET` and `DATA_ENCRYPTION_KEY` values (the file is Git-ignored). On Windows it then opens a separate PowerShell window for the backend and one for the frontend, each showing that service's logs; on macOS and Linux both run in the same terminal with each log line prefixed `[backend]` or `[frontend]`. It opens `http://localhost:8080` once both services respond. Press `Ctrl+C` in the terminal where you ran `npm run dev`, or close it, to stop both services and close their windows.

3. **Use the app.** Register at `http://localhost:8080/register`, then upload the four modality files of one case on the Upload page. Processing runs in the background; the scan page updates itself until the results appear. In development mode the API documentation is at `http://127.0.0.1:8000/docs`.

If something fails, see [Troubleshooting](#troubleshooting).

## How it works

### Architecture

```mermaid
flowchart LR
    U[Browser] ---->|"same origin<br/>HttpOnly session cookie"| F["Vite dev server or<br/>reverse proxy :8080"]
    F ---->|"proxies<br/>/api requests"| B[FastAPI app<br/>neuroscan.api]
    B --> Q[PipelineRunner<br/>one background worker]
    Q --> P[BrainProcessor<br/>neuroscan.inference]
    P --> M1[EfficientNet-B0<br/>detection]
    P --> M2[EfficientNet-B0<br/>classification]
    P --> M3[SegResNet<br/>segmentation]
    B --> DB[(SQLite + Alembic migrations)]
    Q --> DB
    B --> FS[uploads/scan-id/<br/>flair.nii ... segmentation.nii]
```

Module boundaries, dependency rules, and design decisions are in [`ARCHITECTURE.md`](ARCHITECTURE.md).

At start-up the backend validates its configuration (it refuses to start with a missing or example secret), applies database migrations, loads the models, and re-queues any scan left unfinished by a previous run. If a model file is missing, the error is logged, `/api/ready` reports `models: false`, and uploads return `503`.

### What happens when a scan is uploaded

`POST /api/process-mri` ([`neuroscan/api/scans.py`](Backend/neuroscan/api/scans.py)):

1. Refuses the upload with `409` when the account already holds `MAX_SCANS_PER_USER` scans, before storing anything. Then assigns each file to a modality from its filename, case-insensitively, in this order: contains `FLAIR` -> flair; `T1CE` or `T1C` -> t1ce; `T2` -> t2; `T1` -> t1. A file that matches nothing, or a second file for the same modality, rejects the upload with `400`.
2. Streams each file to `uploads/scan-<32 hex>/<modality>.nii` (or `.nii.gz` when the content is gzip). The client's filename is never used as a path. Each file is capped at `MAX_UPLOAD_FILE_MB`, and its NIfTI header must describe a 3D or 4D volume with sides up to 1024 and at most 32 Mi voxels; a file shorter than its header declares, or anything else, is deleted and rejected.
3. Creates the `Scan` row with status `queued`, returns it with `202`, and hands the job to the single background worker. When `MAX_PENDING_JOBS` are already waiting, the upload is kept as `failed` with a "server is busy" message so it can be retried later, and the request returns `503`.

The worker ([`neuroscan/scans/pipeline.py`](Backend/neuroscan/scans/pipeline.py)) then updates `pipelineStep` and `progress` as it goes:

4. Picks one representative file (flair first, then t1ce, t2, t1), takes the **middle axial slice** (the first frame of a 4D series), rescales it to 0-255 and converts it to a 3-channel image.
5. **Detection:** crops the brain with an OpenCV threshold and contour, resizes to 224 x 224, applies ImageNet normalisation and runs the detection model. `sigmoid(output) > 0.5` means a tumour is present.
6. **Classification:** runs the classification model on the same slice and takes the softmax argmax over `glioma`, `meningioma`, `pituitary`. The class is reported only if detection found a tumour; otherwise the result says `No Tumour Detected` with confidence `1 - P(tumour)`.
7. **Segmentation** (only when all four modalities are present, on one voxel grid): crops the four volumes to the bounding box of the brain (any non-zero voxel), z-scores each over its non-zero voxels at native resolution, runs SegResNet as a Gaussian-weighted sliding window of 128 x 128 x 128 voxels with half overlap, thresholds each output channel at 0.5, removes an ET prediction smaller than 800 voxels, enforces ET inside TC inside WT, and saves `segmentation.nii` on the FLAIR grid (label 1 = WT, 2 = TC, 3 = ET). A segmentation failure, including sequences of different shapes, is logged and leaves the volumes at `0.0`.
8. Marks the scan `completed`. Any other failure marks it `failed` with a generic message; the details go only to the server log. Failed scans can be retried from the scan page.

The brain crop in step 5 is the same function the 2D notebooks train and evaluate with (`crop_to_brain`). The backend does not read the notebooks' `metadata.json`: it applies no temperature scaling and uses the fixed 0.5 detection threshold. Segmentation follows the notebook's preprocessing, sliding window, region hierarchy and validated ET size filter, but skips its 8-flip test-time augmentation, which would make CPU inference eight times slower; the notebook's reported scores include it.

The reported volumes (`wtVolume`, `tcVolume`, `etVolume`, `tumorVolume`) are voxel counts times the FLAIR voxel volume from the NIfTI header, in cubic centimetres. The model was trained on co-registered, skull-stripped 1 mm BraTS volumes, so inputs prepared differently give less reliable masks and volumes.

### Frontend pages

Routes are defined in [`Frontend/src/App.tsx`](Frontend/src/App.tsx). Everything except login and registration requires a session; signed-in pages are loaded on demand. The palette, type, components and viewer conventions are in [`DESIGN.md`](DESIGN.md).

| Route                 | Page                        | Purpose                                                                                                         |
| --------------------- | --------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `/login`, `/register` | `Login.tsx`, `Register.tsx` | Sign in (with a second step for the authenticator code when 2FA is on) or create an account                     |
| `/`                   | `Index.tsx`                 | Dashboard: stats cards, recent scans, tumour volume chart                                                       |
| `/upload`             | `Upload.tsx`                | Drag-and-drop NIfTI upload                                                                                      |
| `/scans`              | `ScanLibrary.tsx`           | List, search, edit and delete scans                                                                             |
| `/scan/:id`           | `ScanDetail.tsx`            | Live processing status, retry, multi-planar viewer (axial, coronal, sagittal, 3D) with overlay, PDF/CSV reports |
| `/reports`            | `Reports.tsx`               | Completed scans with PDF reports (open in a new tab), CSV downloads, and "Export All as CSV"                    |
| `/settings`           | `Settings.tsx`              | Profile, theme and overlay colours, password change, two-factor authentication                                  |

## Technology stack

### Backend

Pinned in [`Backend/requirements.txt`](Backend/requirements.txt) (runtime) and [`Backend/requirements-dev.txt`](Backend/requirements-dev.txt) (tooling).

| Package                                              | Version                    | Role in this project                                                                                      |
| ---------------------------------------------------- | -------------------------- | --------------------------------------------------------------------------------------------------------- |
| FastAPI, Starlette, Uvicorn                          | 0.167.0, 1.10.0, 0.56.0    | HTTP API, middleware, ASGI server                                                                         |
| SQLModel, SQLAlchemy                                 | 0.0.50, 2.0.59             | Tables (`User`, `Scan`) and sessions                                                                      |
| Alembic                                              | 1.20.1                     | Versioned schema migrations, applied at start-up                                                          |
| Pydantic, email-validator                            | 2.14.4, 2.4.0              | Request validation and settings                                                                           |
| PyJWT                                                | 2.15.1                     | HS256 session tokens (replaces `python-jose`, which pulled in a vulnerable `ecdsa`)                       |
| bcrypt                                               | 5.1.0                      | Password hashing (cost 12)                                                                                |
| PyOTP, qrcode, cryptography                          | 2.12.5, 8.2, 51.0.1        | TOTP two-factor auth, enrolment QR code, Fernet encryption of TOTP secrets                                |
| reportlab                                            | 5.1.3                      | PDF reports                                                                                               |
| PyTorch, torchvision                                 | 2.15.0, 0.29.2             | The three models                                                                                          |
| MONAI                                                | 1.6.2                      | SegResNet definition and sliding-window inference. The weights were trained with 1.6.1 and load unchanged |
| nibabel, NumPy, OpenCV, Pillow                       | see file                   | NIfTI I/O, arrays, cropping and image encoding                                                            |
| pytest, ruff, mypy, import-linter, bandit, pip-audit | see `requirements-dev.txt` | Tests, lint and format, strict types, architecture contracts, security checks                             |
| httpx2                                               | 2.18.1                     | HTTP client behind Starlette's `TestClient` in the tests                                                  |

### Frontend

Ranges from [`Frontend/package.json`](Frontend/package.json); exact versions are in `package-lock.json`.

| Package                                                 | Version range    | Role                                                      |
| ------------------------------------------------------- | ---------------- | --------------------------------------------------------- |
| React, React DOM                                        | ^19.3.1          | UI                                                        |
| TypeScript (strict mode)                                | ~6.0.3           | Type checking                                             |
| Vite with `@vitejs/plugin-react-swc`                    | ^8.4.2           | Dev server with `/api` proxy, production build            |
| vite-plugin-glsl                                        | ^1.6.4           | Loads the `.glsl` shaders that vtk.js imports             |
| React Router DOM                                        | ^7.18.7          | Client-side routing                                       |
| TanStack React Query                                    | ^5.108.7         | Scan queries, polling while processing, mutations         |
| Tailwind CSS 4, Radix UI primitives                     | see file         | Styling and accessible components in `src/components/ui/` |
| @kitware/vtk.js, nifti-reader-js                        | ^38.2.19, ^0.8.1 | Volume parsing and 3D rendering in the viewer             |
| Recharts, sonner, lucide-react                          | see file         | Chart, toasts, icons                                      |
| Vitest, Testing Library, jsdom, ESLint, Prettier, jscpd | see file         | Tests, lint, format, duplicate detection                  |
| Playwright, axe-core                                    | see file         | Browser journeys and accessibility checks                 |

### Research notebooks

The notebooks ran on Kaggle with 2x Tesla T4 GPUs, Python 3.13.15, PyTorch 2.11.0+cu128 and CUDA 12.8 (`metrics/run_summary.json`). The two 2D notebooks use torchvision 0.26.0, timm 1.0.29 (CoAtNet-0 only), imagehash, OpenCV, scikit-image, SciPy and scikit-learn; the segmentation notebook uses MONAI 1.6.1 (installed on Kaggle with einops), nibabel, SciPy and scikit-learn. The backend pins the same MONAI version to build SegResNet and run the sliding window. [`Materials/Notebooks/README.md`](Materials/Notebooks/README.md) has the details.

## Repository structure

```text
NeuroScan-AI/
|-- README.md
|-- AGENTS.md, ARCHITECTURE.md, DATABASE.md, DESIGN.md, SECURITY.md, RESEARCH.md
|-- .env.example
|-- .github/
|-- .pre-commit-config.yaml
|-- .gitattributes
|-- pyproject.toml
|-- package.json
|-- scripts/
|   |-- dev.mjs
|   `-- build-papers.mjs
|-- Backend/
|   |-- main.py
|   |-- neuroscan/
|   |   |-- app.py
|   |   |-- config.py
|   |   |-- api/
|   |   |-- scans/
|   |   |-- inference/
|   |   |-- security/
|   |   |-- migrations/
|   |   `-- cli.py
|   |-- tests/
|   |-- pyproject.toml
|   `-- requirements*.txt
|-- Materials/
|   |-- Notebooks/
|   |   |-- binary-detection.ipynb, classification.ipynb, segmentation.ipynb
|   |   `-- <task>/
|   |       `-- metrics/, plots/, logs/, predictions/, src/, weights/deploy/
|   |-- Research Papers/
|   |-- Screenshots/
|   |-- Presentation.pptx, Presentation.pdf
|   |-- Presentation Template.pptx, Presentation Template.md
|   |-- Approval.png
|   |-- Report.docx, Report.pdf
|   `-- Report Template.docx, Report Template.md
`-- Frontend/
    |-- vite.config.ts, playwright.config.ts
    |-- e2e/
    `-- src/
        |-- App.tsx
        |-- pages/
        |-- components/
        |-- hooks/
        |-- lib/
        `-- test/
```

Runtime data (`Backend/neuroscan.db`, `Backend/uploads/`, `.env`) is Git-ignored, and so are model weights (`*.pth`), Kaggle's duplicate notebook copies (`__notebook__.ipynb`), text logs (`*.log`), `*.npy` files, `Materials/Input/` and `Materials/tectonic.exe`.

## Configuration

The backend reads settings from the environment and from a `.env` file found by searching upward from `Backend/neuroscan/`, so a root `.env` is used. Invalid or insecure values stop start-up with a clear error. [`.env.example`](.env.example) documents every variable; the important ones:

| Variable                                                               | Required | Default                            | Purpose                                                                                                     |
| ---------------------------------------------------------------------- | -------- | ---------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `JWT_SECRET`                                                           | Yes      | none                               | Signs session tokens. At least 32 characters; the example value is refused. Rotating it signs everyone out. |
| `DATA_ENCRYPTION_KEY`                                                  | Yes      | none                               | Fernet key that encrypts TOTP secrets at rest. Rotating it invalidates 2FA enrolments.                      |
| `ENVIRONMENT`                                                          | No       | `production`                       | `development` enables `/docs`; `production` disables it and sends HSTS.                                     |
| `DATABASE_URL`                                                         | No       | `sqlite:///<Backend>/neuroscan.db` | SQLAlchemy URL                                                                                              |
| `UPLOAD_DIR`                                                           | No       | `<Backend>/uploads`                | Scan file storage; keep it outside any web-served folder                                                    |
| `DETECTION_WEIGHTS`, `CLASSIFICATION_WEIGHTS`, `SEGMENTATION_WEIGHTS`  | No       | paths in the Quick start           | Relative paths resolve against `Backend/`                                                                   |
| `CORS_ORIGINS`                                                         | No       | empty (no CORS)                    | Only for a frontend on a different origin. `*` is refused because requests carry cookies.                   |
| `COOKIE_SECURE`                                                        | No       | `true`                             | Browsers treat `localhost` as secure, so this works in development too                                      |
| `ACCESS_TOKEN_EXPIRE_MINUTES`                                          | No       | `30`                               | Session lifetime                                                                                            |
| `ALLOW_REGISTRATION`                                                   | No       | `true`                             | Set `false` once staff accounts exist                                                                       |
| `MAX_UPLOAD_FILE_MB`, `MAX_PENDING_JOBS`, `AUTH_RATE_LIMIT_PER_MINUTE` | No       | `300`, `8`, `10`                   | Upload, queue and brute-force limits                                                                        |
| `MAX_SCANS_PER_USER`                                                   | No       | `200`                              | Scans one account may hold; uploads return `409` at the limit until a scan is deleted                       |

The frontend calls `/api` on its own origin. `VITE_API_URL` (in `Frontend/.env`) overrides that base URL at build time, and `VITE_DEV_API_TARGET` changes where the dev server proxies `/api` (default `http://127.0.0.1:8000`).

## Running the application

### Option 1: `npm run dev`

See [Quick start](#quick-start). [`scripts/dev.mjs`](scripts/dev.mjs) uses only Node.js built-ins and:

- Stops with a clear message when port 8000 or 8080 is already in use.
- Creates `.venv` with Python 3.11 (or a newer Python 3 if 3.11 is missing) when it does not exist.
- Installs `Backend/requirements-dev.txt` (the runtime `requirements.txt` plus test, lint and `black[jupyter]` tooling) into `.venv` and runs `npm ci` in `Frontend/` and at the root (pinned Prettier) only when those files or the matching `package-lock.json` changed since the last install, tracked by SHA-256 stamps in `.venv/`, `Frontend/node_modules/` and `node_modules/`.
- Creates a development `.env` with random secrets if there is none, and downloads missing model weights from the `weights-v1` release, verifying their SHA-256 (it warns and continues if a download fails, and warns when existing weights differ from the released ones).
- Keeps the pip and npm download caches in `.cache/` (Git-ignored) unless `PIP_CACHE_DIR` or `npm_config_cache` is already set.
- Starts `uvicorn main:app --reload --host 127.0.0.1 --port 8000 --log-config log-config.dev.json` in `Backend/` (the log config gives the reloader the same readable format as the app) and `npm run dev` in `Frontend/`.
- On Windows, runs each service in its own PowerShell window that stays open after a crash so its log remains readable. `Ctrl+C`, `Ctrl+Break` or closing the launching terminal closes both windows and their process trees; closing both windows ends the launcher.
- On macOS and Linux, runs both in the launching terminal with prefixed logs. If either service exits, the other is stopped; `Ctrl+C` stops both process trees.

### Option 2: two terminals

Create a `.env` from `.env.example` first. Backend, from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
cd Backend
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Frontend, in a second terminal:

```powershell
cd Frontend
npm run dev
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`; the other commands are the same.

### Production deployment

- Build the frontend with `npm run build` and serve `Frontend/dist/` and the API **from one HTTPS origin** through a reverse proxy (for example `/` to the static files and `/api` to Uvicorn), so the `SameSite=Strict` session cookie stays first-party and no CORS is needed.
- Send the same security headers as `vite.config.ts` (`preview.headers`) from the proxy, including the Content-Security-Policy.
- Run Uvicorn behind the proxy with `--proxy-headers --forwarded-allow-ips=<proxy address>` so rate limiting sees real client addresses.
- Run **one** backend process. The pipeline queue and the per-IP rate limiter live in process memory, and SQLite suits a single writer. Scaling out needs a shared job queue and a server database first (see `ARCHITECTURE.md`).
- Probe `GET /api/health` (liveness) and `GET /api/ready` (database and models).

### Account recovery

There is no email service, so forgotten passwords and lost authenticators are handled by an operator on the server, from `Backend/` with the virtual environment active:

```powershell
python -m neuroscan.cli reset-password <username>   # prompts for the new password
python -m neuroscan.cli unlock <username>           # clears a login lockout
python -m neuroscan.cli disable-2fa <username>      # lost authenticator device
```

Each command signs the user out of all sessions.

## API reference

Routes live in [`Backend/neuroscan/api/`](Backend/neuroscan/api/) under `/api`. In development, generated documentation is at `/docs` and `/openapi.json`; both are off in production.

**Sessions.** Register, login, password change and 2FA changes set an `HttpOnly`, `SameSite=Strict`, `Secure` cookie named `neuroscan_session` (path `/api`). The token is an HS256 JWT with issuer, audience, expiry and a per-user version; logout, password change and 2FA changes bump the version, which revokes every earlier token. Tokens are never returned in a response body and never accepted in a URL.

**CSRF.** Every `POST`, `PUT` and `DELETE` must send `X-Requested-With: NeuroScan`, or the API returns `403`.

**Errors.** `401` when not signed in; scan routes return `404` both for missing scans and for other users' scans, so IDs cannot be probed. Validation errors return `422` without echoing submitted values. Unexpected errors return `500 {"detail": "Internal server error", "requestId": "..."}`; the same ID is in the `X-Request-ID` header and the server log.

**Logs.** In production the backend writes one JSON object per line. With `ENVIRONMENT=development` it writes aligned, coloured lines instead (time, level, source, message, fields, and the first 8 characters of the request ID); `NO_COLOR` turns colour off and `FORCE_COLOR` turns it on for piped output. Each request is logged once, by the app, with its status and duration.

| Method | Route                                           | Purpose                                                                                         |
| ------ | ----------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| POST   | `/api/auth/register`                            | Create an account (`201`); `403` when registration is disabled                                  |
| POST   | `/api/auth/login`                               | JSON `username`, `password`, optional `otp`                                                     |
| POST   | `/api/auth/logout`                              | End the session and revoke all tokens (`204`)                                                   |
| GET    | `/api/auth/me`                                  | Current user                                                                                    |
| PUT    | `/api/auth/me`                                  | Update `fullName`, `email`, `title`, `department`, `institution`                                |
| POST   | `/api/auth/password`                            | `currentPassword`, `newPassword`                                                                |
| POST   | `/api/auth/2fa/setup`                           | `password`; returns `secret`, `otpauthUri`, `qrSvg`                                             |
| POST   | `/api/auth/2fa/enable`                          | `code` from the authenticator app                                                               |
| POST   | `/api/auth/2fa/disable`                         | `password` and `code`                                                                           |
| GET    | `/api/scans?limit=&offset=`                     | Your scans, newest first; `limit` 1-500 (default 100), total in `X-Total-Count`                 |
| GET    | `/api/scans/export.csv`                         | All completed scans as CSV                                                                      |
| POST   | `/api/process-mri`                              | Upload and queue (`202`); `409` at `MAX_SCANS_PER_USER`                                         |
| GET    | `/api/scans/{scan_id}`                          | One scan (poll this for progress)                                                               |
| PUT    | `/api/scans/{scan_id}`                          | Change `patientName` or `patientId`                                                             |
| DELETE | `/api/scans/{scan_id}`                          | Delete the scan and its files                                                                   |
| POST   | `/api/scans/{scan_id}/retry`                    | Re-queue a failed scan (`202`); `409` otherwise                                                 |
| GET    | `/api/scans/{scan_id}/slice/{slice_idx}`        | Axial MRI slice as JPEG; `?modality=` is `flair`, `t1`, `t1ce` or `t2`; header `X-Total-Slices` |
| GET    | `/api/scans/{scan_id}/segmentation/{slice_idx}` | Segmentation slice as PNG                                                                       |
| GET    | `/api/scans/{scan_id}/download/{key}`           | `key` is `flair`, `t1`, `t1ce`, `t2` or `segmentation`                                          |
| GET    | `/api/scans/{scan_id}/report.pdf`               | Formal MRI brain report, see below (`409` until completed)                                      |
| GET    | `/api/scans/{scan_id}/report.csv`               | CSV report (`409` until completed)                                                              |
| GET    | `/api/health`, `/api/ready`                     | Liveness; readiness of database and models (`503` when not ready)                               |

### Rules worth knowing

- **PDF report:** a paginated MRI brain report with a letterhead (the requesting user's department and institution), patient and study details, an impression, the sequences received with matrix size and voxel spacing, detection probability, per-class probabilities, WT/TC/ET volumes with their axial extent, key images with the segmentation overlay (radiological orientation from the file header: anterior at the top, the patient's right on the left), methodology, limitations and a radiologist sign-off block. It is served inline, so the app opens it in a new browser tab, and it is marked preliminary until a radiologist signs it. Per-class and detection probabilities are stored for scans processed after this report version; older scans show only the predicted class and its confidence.
- **Passwords:** 12 to 72 bytes (bcrypt's limit). Usernames: 3 to 32 of `A-Z a-z 0-9 _ . -`, unique regardless of case; emails are stored lower case and unique.
- **Login protection:** 5 wrong passwords or codes lock the account for 15 minutes; the lock message is shown only to someone who then enters the right password. Wrong passwords and codes on the password and 2FA routes count towards the same lock, and those routes return `429` with `Retry-After` while it lasts. Login, registration, password and 2FA routes also allow `AUTH_RATE_LIMIT_PER_MINUTE` requests per client per minute (`429` beyond that).
- **2FA codes** are standard 30-second TOTP codes with one step of clock drift allowed; a code cannot be used twice.
- **Request size:** 1 MB for JSON routes; `MAX_UPLOAD_FILE_MB` x 4 plus 1 MB for uploads (`413` beyond).
- **CSV exports** prefix cells that start with `=`, `+`, `-`, `@`, tab or carriage return with `'`, so spreadsheets never execute them.

### Scan object

| Field                      | Notes                                                                                                    |
| -------------------------- | -------------------------------------------------------------------------------------------------------- |
| `id`                       | `scan-` followed by 32 hex characters (older scans have 6)                                               |
| `patientId`, `patientName` | Given at upload or generated (`PT-<year>-<4 hex>`, `Uploaded Scan`)                                      |
| `scanDate`, `createdAt`    | Upload date `YYYY-MM-DD`; UTC timestamp                                                                  |
| `modalities`               | For example `["FLAIR", "T1", "T1CE", "T2"]`                                                              |
| `status`                   | `queued`, `processing`, `completed` or `failed`                                                          |
| `pipelineStep`, `progress` | `queued`, `detection`, `classification`, `segmentation`, `complete`; 0-100                               |
| `results`                  | `detected`, `classification`, `confidence`, `tumorVolume`, `wtVolume`, `tcVolume`, `etVolume`, or `null` |
| `hasSegmentation`          | Whether a segmentation mask exists                                                                       |
| `errorMessage`             | User-facing reason when `failed`                                                                         |

Server file paths and the owner ID are never returned.

```powershell
curl.exe -c cookies.txt -H "X-Requested-With: NeuroScan" -H "Content-Type: application/json" `
  -d '{\"username\":\"demo\",\"password\":\"a-long-passphrase\"}' http://localhost:8080/api/auth/login
curl.exe -b cookies.txt -H "X-Requested-With: NeuroScan" `
  -F "files=@BraTS20_Training_001_flair.nii" -F "files=@BraTS20_Training_001_t1.nii" `
  -F "files=@BraTS20_Training_001_t1ce.nii" -F "files=@BraTS20_Training_001_t2.nii" `
  -F "patientName=Case 001" http://localhost:8080/api/process-mri
```

## Data storage

- **Database:** SQLite at `Backend/neuroscan.db` by default. Alembic migrations run automatically at start-up. Tables, invariants, migration commands and data lifecycle are in [`DATABASE.md`](DATABASE.md).
- **Files:** `<UPLOAD_DIR>/<scan_id>/` holds one file per modality (`flair.nii`, `t1ce.nii.gz`, ...) and `segmentation.nii` when segmentation ran. Scans uploaded by earlier versions keep their original file names and still work.

## Research notebooks and results

Each research task has one Kaggle notebook that trains and evaluates every architecture of the task with the same code and split. The 2D notebooks export the checkpoint the web app loads; the web app's segmentation checkpoint is copied from the segmentation run. All three were executed on Kaggle (2x Tesla T4) and their outputs are in `Materials/Notebooks/<task>/`. [`Materials/Notebooks/README.md`](Materials/Notebooks/README.md) walks through every cell group with all metrics and plots; the summary below comes from each `metrics/summary_table.csv` and `weights/deploy/metadata.json`.

| Task                                           | Notebook                                                               | Protocol                                                                                                                                                                                                                                        | Test result                                                                                                                                                                                                         | Deployed checkpoint                                             |
| ---------------------------------------------- | ---------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| Detection (tumour vs tumour-negative, 2D)      | [`binary-detection.ipynb`](Materials/Notebooks/binary-detection.ipynb) | 9 backbones x 5 folds; 3,253 images, 1,185 after perceptual-hash deduplication; group-aware split with 171 held-out test images                                                                                                                 | Fold-ensemble accuracy 0.9942 (95% CI 0.9825 to 1.0000) for CoAtNet-0, EfficientNetB0 and ViT-B/16; all Holm-corrected McNemar p = 1.0; only VGG16 and MobileNetV3-Large (0.9708) separable from the leader         | EfficientNetB0, fold 4: fold test accuracy 0.9766               |
| Classification (glioma, meningioma, pituitary) | [`classification.ipynb`](Materials/Notebooks/classification.ipynb)     | 9 backbones x 5 folds; 5,828 images, 4,730 after deduplication and label-noise exclusion; 45 held-out test images (1 glioma, 13 meningioma, 31 pituitary)                                                                                       | Six models 1.0000 (45 of 45), VGG16, EfficientNetB0 and MobileNetV3-Large 0.9778; no model separable from the leader                                                                                                | EfficientNetB0, fold 0: fold test accuracy 0.9778               |
| Segmentation (WT, TC, ET, 3D BraTS 2020)       | [`segmentation.ipynb`](Materials/Notebooks/segmentation.ipynb)         | nnU-Net, SegResNet and Swin UNETR (MONAI), one seed; native 1 mm, 128^3 patches; BraTS 2020 split 257/56/56 by grade; region-adaptive ensemble tuned on validation; 60 BraTS-Africa cases as external test; per-patient metrics with 8-flip TTA | Internal mean Dice: SegResNet 0.8717, proposed ensemble 0.8530, CNN mean 0.8512, nnU-Net 0.8404, Swin UNETR 0.8360. External: CNN mean 0.8005, SegResNet 0.7967, proposed 0.7966, Swin UNETR 0.7888, nnU-Net 0.7765 | SegResNet, seed 42: internal 0.8717, external 0.7967 (with TTA) |

Points to keep in mind:

- **The deduplication threshold is not validated.** Every 64-bit pHash in both pools has exactly 32 bits set, so all Hamming distances are even and the tolerance of 5 keeps the same pool as 4 (`metrics/splits.csv`, `metrics/deduplication_threshold_sweep.csv`). The value was carried over from an earlier version, and no threshold sensitivity analysis of the test results has been run.
- **Curation is fast at this scale only.** Decoding, hashing and cropping took 39 s for 3,253 detection images and 68 s for 5,828 classification images on four CPU cores (`logs/notebook.log`), about 83 and 86 images per second. The hash was not timed on its own, and the pairwise distance matrix grows with the square of the pool size.
- **The classification test set cannot rank the models.** Grouping at Hamming distance 8 joined 1,431 images into one group, so only 45 images (one glioma) fell into the held-out test set and every model scores 44 or 45 of 45.
- **Background-only shortcut tests are positive.** Models retrained on images with the head masked out still beat the majority-class rate (Holm-corrected) for 7 of 9 detection backbones (EfficientNetB0 0.7778 against 0.6257) and all 9 classification backbones (EfficientNetB0 0.8889 against 0.6889).
- **The proposed segmentation ensemble does not beat its best member.** SegResNet alone is significantly better internally (Holm-corrected Wilcoxon p = 0.018) and equal externally; the ensemble beats nnU-Net and Swin UNETR internally. The disagreement between the members is the strongest result: it flags cases with mean Dice below 0.80 with AUROC 0.99 internally and 0.87 externally.
- **The web app does not reproduce the notebook evaluation exactly.** The notebooks train and test on 2D JPEG slices from public datasets; the backend takes the middle axial slice of an uploaded NIfTI volume. The crop is identical, but the backend ignores the exported temperature and threshold, and segments with SegResNet alone and without TTA. Accuracy of the full web pipeline on NIfTI uploads is `Not measured in the current repository.`

## Papers and presentation materials

[`Materials/Research Papers/`](Materials/Research%20Papers/) contains two LaTeX paper projects in the Elsevier CAS single-column format (`cas-sc`) for _Engineering Applications of Artificial Intelligence_, both rewritten from the notebook outputs above:

| Folder                                                                                                      | Paper                                                                                                                                                                                                                    | Files                                                                                                                                                                                                         |
| ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Standardised_Comparison_of_Convolutional_and_Transformer_Backbones_for_Brain_Tumour_Image_Classification/` | Brain Tumour Magnetic Resonance Image Classification with Perceptual-Hash Deduplication: A Comparative Study Using Advanced Deep Learning Models (nine-backbone benchmark for 2D detection and subtype classification)   | `main.tex`, `supplementary.tex`, `preamble.tex`, `refs.bib`, `highlights.tex`, `graphical_abstract.tex`, `main.pdf`, `supplementary.pdf`, variant wrappers and PDFs, `README_Overleaf.md`, CAS template files |
| `Region-Adaptive_CNN-Transformer_Ensembles_for_Brain_Tumour_Segmentation/`                                  | Region-Adaptive CNN-Transformer Ensembles for Brain Tumour Segmentation with External Validation and Disagreement-Based Quality Control (nnU-Net, SegResNet and Swin UNETR on BraTS 2020, external test on BraTS-Africa) | `main.tex`, `refs.bib`, `highlights.tex`, `graphical_abstract.tex`, `main.pdf`, variant wrappers and PDFs, `README_Overleaf.md`, CAS template files                                                           |

The papers include the notebook plots directly from `Materials/Notebooks/<task>/plots/` through `\graphicspath`, so they compile in place without copied figures. Every notebook plot is used except the two dataset overview plots (`01_dataset_overview.png`) of the classification paper, whose counts are in its provenance table; each figure and table is set directly after the paragraph that first cites it, and citations, cross-references, DOIs and URLs are links. Each `README_Overleaf.md` says where to upload the plots for Overleaf and which output file each table comes from. The classification paper has its supplementary material as a separate document, `supplementary.tex`, which shares `preamble.tex` with `main.tex`; the two cross-reference each other through the `xr-hyper` package, so references such as "Supplementary F3" are numbered and link into the other PDF. The supplement extends the paper: it has no author block, abstract or reference list, only section headings and figures and tables whose captions carry every detail.

`npm run papers` compiles `main.tex` (or, when a folder has none, every `.tex` file) in each project folder with Tectonic, which also runs BibTeX. When a folder also has `supplementary.tex`, it compiles `main.tex`, `supplementary.tex` and `main.tex` again with `--keep-intermediates`, because each document reads the other's `.aux` file; those `.aux`, `.bbl`, `.blg`, `.out` and `.abs` files are Git-ignored. It then builds each `main-<variant>.tex` wrapper, and its `supplementary-<variant>.tex` partner in the same order when one exists: `main-anonymised` is the double-anonymised submission copy without author names, e-mails, affiliations or the repository link, `main-title-page` is the separate title page (title, authors in order, affiliations, abstract, keywords and the corresponding author's e-mail, phone and postal address), and `main-no-references` is the Turnitin similarity copy without the reference list (citations still resolve). It uses `Materials/tectonic.exe` (`Materials/tectonic` on macOS and Linux), then a `tectonic` on `PATH`, or the path in the `TECTONIC` environment variable. The binary is Git-ignored, so download [Tectonic](https://tectonic-typesetting.github.io/) first; use version 0.17.0 or later, because 0.15.0 reruns TeX six times on every paper with the warning `internal consistency problem when checking if main.bbl changed` (fixed upstream in Tectonic pull request 1155). Its package cache is kept in `.cache/tectonic/`, and an empty Fontconfig configuration is created in `.cache/fontconfig/` so Tectonic does not print `Fontconfig error: Cannot load default config file` on Windows.

```bash
npm run papers                  # all projects
npm run papers -- Standardised  # folders whose name contains "Standardised" (case-insensitive)
```

## Testing and code quality

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs all of these on every push and pull request, plus a gitleaks scan of the full Git history.

| Check                     | Command                                                                                                                 | Result when this README was written                                                                                                                                                                                                            |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Backend tests             | `pytest` (in `Backend/`)                                                                                                | 75 passed; a fake inference engine and a stand-in segmentation network, so no weights are needed                                                                                                                                               |
| Backend lint and format   | `ruff check neuroscan tests main.py`, `ruff format --check ...`                                                         | Clean                                                                                                                                                                                                                                          |
| Backend types             | `mypy` (strict)                                                                                                         | Clean                                                                                                                                                                                                                                          |
| Architecture contracts    | `lint-imports`                                                                                                          | 3 contracts kept                                                                                                                                                                                                                               |
| Backend security          | `bandit -q -r neuroscan main.py`, `pip-audit -r requirements.txt -r requirements-dev.txt --ignore-vuln CVE-2026-137940` | No findings; the one exception is explained in `SECURITY.md` (R10)                                                                                                                                                                             |
| Everything frontend       | `npm run check` (in `Frontend/`)                                                                                        | Strict typecheck, lint, Prettier, jscpd (0 clones), 39 tests, and build all pass                                                                                                                                                               |
| Browser journeys          | `npx playwright install chromium` once, then `npm run test:e2e` (in `Frontend/`)                                        | 18 passed (9 tests at desktop and phone size): upload to report, keyboard use, error recovery, sign-out, and axe WCAG A and AA in both themes. Uses the production build and the real API with a fake inference engine, on ports 8010 and 8090 |
| Frontend dependency audit | `npm audit`                                                                                                             | 0 vulnerabilities                                                                                                                                                                                                                              |

From the repository root, `black .` and `npm run format` produce the same output CI checks. Prettier is pinned to the same exact version in the root `package.json` and `Frontend/package.json`, so after `npm install` at the root (`npm run dev` does this automatically), `npm run format` and `npx prettier . --write` both use that version and match CI. The CI `format` job fails if the two pins differ and checks the whole repository with `npm run format:check`; `.prettierignore` keeps lockfiles untouched. `npm install` in `Frontend/` also sets `core.hooksPath` to `.githooks`, whose pre-commit hook rejects staged frontend files that fail the CI Prettier check. In addition, black uses ruff's 100-character line length from the root `pyproject.toml`, and `.gitattributes` checks files out with LF so Prettier does not rewrite line endings on Windows.

## Troubleshooting

| Problem                                                                                  | Likely cause                                                                                    | Fix                                                                                             |
| ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| Backend exits with a `ValidationError` naming `jwt_secret` or `data_encryption_key`      | `.env` is missing, empty, or still has the example value                                        | Delete `.env` and run `npm run dev`, or generate the values with the commands in `.env.example` |
| `sqlite3.OperationalError: unable to open database file`                                 | `DATABASE_URL` points to a folder that does not exist, or uses a Git Bash path such as `/d/...` | Use a Windows path such as `sqlite:///D:/data/neuroscan.db` and create the folder               |
| Upload returns `503 AI models are not loaded`                                            | A `.pth` file is missing or does not match the architecture                                     | Check the start-up log and `GET /api/ready`; place the weights and restart                      |
| Upload returns `400 Cannot tell the modality of ...`                                     | A filename has none of FLAIR, T1CE, T1C, T2 or T1                                               | Rename the files                                                                                |
| Upload returns `400 ... not a readable NIfTI image`                                      | The file is not NIfTI (for example DICOM)                                                       | Convert to NIfTI (`.nii` or `.nii.gz`) first                                                    |
| Upload returns `413`                                                                     | A file is larger than `MAX_UPLOAD_FILE_MB`                                                      | Raise the limit in `.env` if the file is legitimate                                             |
| Scan stays `failed`                                                                      | The pipeline raised an error                                                                    | Find the scan ID in the backend log, fix the cause, then press Retry                            |
| Upload returns `409 ... Delete scans you no longer need`                                 | The account holds `MAX_SCANS_PER_USER` scans                                                    | Delete scans that are no longer needed, or raise the limit in `.env`                            |
| Upload returns `400 ... File is incomplete`                                              | An uncompressed file is shorter than its header declares                                        | Export or copy the file again                                                                   |
| `npm run dev` says `Port 8000 ... is already in use`                                     | Another program, or an earlier launch, holds the port                                           | Stop it, then run again                                                                         |
| Volumes are `0.0` and there is no overlay                                                | Fewer than four modalities, or segmentation failed                                              | Upload all four modalities; check the log for `Segmentation failed`                             |
| Every request returns `401` after login                                                  | Browser blocked the `Secure` cookie on plain HTTP other than `localhost`                        | Use HTTPS, or `localhost` in development                                                        |
| `403 Missing or invalid X-Requested-With header`                                         | A script called the API without the CSRF header                                                 | Send `X-Requested-With: NeuroScan` on `POST`, `PUT` and `DELETE`                                |
| Locked out, or lost the authenticator                                                    | Lockout after 5 failures, or 2FA device lost                                                    | Wait 15 minutes, or use the [account recovery](#account-recovery) commands                      |
| `npm run papers` says `Tectonic not found`                                               | The binary is Git-ignored                                                                       | Download Tectonic and place `tectonic.exe` in `Materials/`, or put `tectonic` on `PATH`         |
| `npm run papers` prints `internal consistency problem when checking if main.bbl changed` | Tectonic 0.15.0 BibTeX bug                                                                      | Replace `Materials/tectonic.exe` with Tectonic 0.17.0 or later (`tectonic --version` to check)  |
| Supplementary references show `??` in `main.pdf`                                         | `main.tex` was compiled alone, without `supplementary.aux`                                      | Run `npm run papers -- Standardised`, which builds both documents in the right order            |

## Known limitations

- **Detection and classification use a single 2D slice** (the middle slice of one modality), not the whole volume. The models were trained on 2D JPEG slices of unknown MRI sequence, so their notebook scores do not transfer directly to this input.
- **The 2D calibration is not applied, and segmentation runs without TTA.** The backend does not read the exported temperature and detection threshold in the 2D `metadata.json` files; it hard-codes the segmentation ET size filter (800 voxels) from the segmentation run.
- **Segmentation expects BraTS-style input**: four co-registered, skull-stripped sequences on one grid, ideally 1 mm isotropic. It is slow on a CPU (see [Project metrics](#project-metrics)).
- **DICOM is not supported**; convert to NIfTI first.
- **One backend process.** The job queue and rate limiter are in memory and SQLite has one writer. See `ARCHITECTURE.md` for what to change before running several instances.
- **No email service**, so there is no self-service password reset; operators use the recovery CLI.

## Security notes

[`SECURITY.md`](SECURITY.md) covers how to report a vulnerability privately, the threat model, every control with its source file, the latest scan results, residual risks, and the actions an operator must take before deployment. In short: bcrypt passwords with lockout and rate limits, `HttpOnly` cookie sessions with a CSRF header, optional TOTP, owner checks on every scan route, validated and size-capped uploads, and secret, dependency and static scans in CI.

Keep `.env` out of Git (it is already ignored) and rotate `JWT_SECRET` and `DATA_ENCRYPTION_KEY` if they are ever exposed.

## Project metrics

| Metric                    | Value                                                                                                                                                  | Source                                                                       |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------- |
| API routes                | 23                                                                                                                                                     | `Backend/neuroscan/api/`                                                     |
| Database tables           | 2 (`user`, `scan`), 2 migrations                                                                                                                       | `Backend/neuroscan/models.py`, `migrations/versions/`                        |
| Frontend routes           | 9 including the 404 page                                                                                                                               | `Frontend/src/App.tsx`                                                       |
| Backend tests             | 75                                                                                                                                                     | `Backend/tests/`                                                             |
| Frontend tests            | 39                                                                                                                                                     | `Frontend/src/test/`                                                         |
| Browser tests             | 9, each at desktop and phone size                                                                                                                      | `Frontend/e2e/`                                                              |
| Research notebooks        | 3 (detection, classification, segmentation), each with executed outputs                                                                                | `Materials/Notebooks/*.ipynb`                                                |
| Deployed model parameters | Detection and classification: EfficientNet-B0 (4,008,829 and 4,011,391); segmentation: SegResNet 19,917,353                                            | `metrics/run_metrics.csv`, `metrics/model_profiles.csv`                      |
| Session lifetime          | 30 minutes by default                                                                                                                                  | `ACCESS_TOKEN_EXPIRE_MINUTES`                                                |
| Ports                     | 8000 (API, localhost only), 8080 (Vite dev)                                                                                                            | `scripts/dev.mjs`, `vite.config.ts`                                          |
| Processing time per scan  | About 1 minute 53 seconds from upload to result for one four-sequence BraTS case (111.3 s and 114.9 s in two runs) on an Intel Core i7-9750H, CPU only | Two local runs of the full app on `BraTS20_Validation_001`, 22 December 2026 |

## Contributing

- Read [`ARCHITECTURE.md`](ARCHITECTURE.md) for where new code goes and which imports are allowed, and [`DESIGN.md`](DESIGN.md) before changing the UI.
- Report security problems privately as described in [`SECURITY.md`](SECURITY.md), not in public issues.
- Keep API response shapes in `Backend/neuroscan/schemas.py` and `Frontend/src/lib/types.ts` in sync.
- Schema changes need a new Alembic migration; never edit an applied one.
- Do not commit `.pth`, `.db`, `.nii` or `.nii.gz` files; `.gitignore` already excludes them. Install the pre-commit hook with `pre-commit install`.
- Run `npm run test:e2e` in `Frontend/` after changing a page, the viewer or an API route the browser uses.
- Changing `segresnet()` or the EfficientNet head in `neuroscan/inference/networks.py`, or the `monai` pin in `Backend/requirements.txt`, can break loading of the existing weight files; `tests/test_inference.py` checks the SegResNet layout against the checkpoint's parameter count.
- Before opening a pull request, run the checks in [Testing and code quality](#testing-and-code-quality).

No licence file is present in the repository.

## Documentation

| File                                                             | Answers                                                                |
| ---------------------------------------------------------------- | ---------------------------------------------------------------------- |
| [`AGENTS.md`](AGENTS.md)                                         | What must an agent know in every task here?                            |
| [`ARCHITECTURE.md`](ARCHITECTURE.md)                             | How is the code organised, and why?                                    |
| [`DATABASE.md`](DATABASE.md)                                     | What data is stored, and what rules hold?                              |
| [`DESIGN.md`](DESIGN.md)                                         | How does the UI look and behave?                                       |
| [`SECURITY.md`](SECURITY.md)                                     | How is it protected, and what is at risk?                              |
| [`RESEARCH.md`](RESEARCH.md)                                     | What was evaluated before choosing models, data, references and tools? |
| [`Materials/Notebooks/README.md`](Materials/Notebooks/README.md) | What does each notebook cell group do, and what did it measure?        |

# Database

Purpose: what data is stored, and what rules hold. Read when: changing a table, a migration, or how scan files are stored.
Last verified: 2026-12-22.

## Stores

| Store               | Contents                                                        | Configured by                                   |
| ------------------- | --------------------------------------------------------------- | ----------------------------------------------- |
| SQLite, in WAL mode | Accounts and scan records                                       | `DATABASE_URL` (default `Backend/neuroscan.db`) |
| Upload folder       | `<scan_id>/<modality>.nii` or `.nii.gz`, and `segmentation.nii` | `UPLOAD_DIR` (default `Backend/uploads/`)       |

WAL lets the background worker write while requests read. A connection waits up to 30 seconds for a lock.

## Entities

Tables are defined in [`models.py`](Backend/neuroscan/models.py).

| Table  | Key                                   | Relations             | Columns that need care                                                                                                                                          |
| ------ | ------------------------------------- | --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `user` | `id`                                  | Owns scans            | `tokenVersion` revokes sessions; `failedLoginCount` and `lockedUntil` drive the lockout; `totpSecret` is encrypted with Fernet; `totpLastStep` stops code reuse |
| `scan` | `id` (`scan-` plus 32 hex characters) | `userId` to `user.id` | `filePaths` maps a modality to a path under the upload folder; `results` is `null` until processing completes                                                   |

## Invariants

| Rule                                                                         | Enforced by                                                                                    |
| ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `username` and `email` are unique                                            | Unique indexes                                                                                 |
| Usernames are unique regardless of case, and emails are stored in lower case | `api/auth.py`, `schemas.py`                                                                    |
| Foreign keys are checked                                                     | `PRAGMA foreign_keys=ON` in `db.py`                                                            |
| A user reads and changes only their own scans                                | `owned_scan` in `api/scans.py`                                                                 |
| A user holds at most `MAX_SCANS_PER_USER` scans                              | `api/scans.py`, checked before an upload. Parallel uploads can pass it by the number in flight |
| Stored paths stay inside the upload folder                                   | `ScanStorage`                                                                                  |
| Paths, owner IDs and class probabilities are not returned by the API         | Response models in `schemas.py`                                                                |

## Indexes and queries

| Query                                      | Index                               |
| ------------------------------------------ | ----------------------------------- |
| Sign in by username, and uniqueness checks | `ix_user_username`, `ix_user_email` |
| List, count and export one user's scans    | Index on `scan.userId`              |

## Migrations

Run these from `Backend/` with the virtual environment active.

- **Create:** `alembic revision --autogenerate -m "describe change"`, then review the file in `neuroscan/migrations/versions/`.
- **Apply:** automatic at start-up (`db.migrate`).
- **Roll back:** no supported command. Restore a backup taken before the upgrade.
- Never edit an applied migration.
- A database created before migrations existed is stamped at `0001_baseline` and upgraded in place. The upgrade adds only columns and an index.

## Data lifecycle

- **Seeds:** none. Accounts come from registration.
- **Recovery:** scans left `queued` or `processing` by a stopped server are queued again at start-up.
- **Retention:** nothing expires. Scans stay until their owner deletes them.
- **Deletion:** deleting a scan removes its row, then its folder. A folder that cannot be removed is logged. Accounts have no delete route.
- **Backups:** none are automated. Stop the server, then copy the database file and the upload folder together.
- **Personal data:** patient names, patient IDs and MRI volumes are stored unencrypted. See `SECURITY.md`, R3.

# Authentication: developer and end-to-end usage guide

## 1. What this adds

The application now has a local username/password login in front of its existing
Flask dashboard and HTTP endpoints. Accounts are created by administrators.
Every active user can use Overview, Live Monitoring, Analytics, Calibration, and
all existing station controls. Only administrators can manage accounts.

Authentication lives at the web boundary. The vision decision logic, recipe
configuration, calibration handlers, analytics calculations, process launcher,
and station handoff behavior have not been changed. Station publishers attach a
machine credential to their existing HTTP requests.

This guide covers local use on the computer running the application. The feature
branch for this work is `feat/authentication`.

## 2. Quick start in this checkout

Repository: `/home/sajin/dev/Ivertoai/powder_line_vision`.

### Activate Python

Open a terminal in that repository, then:

```bash
conda activate "$PWD/.conda"
python --version
```

This checkout has a dedicated Python 3.11 Conda environment in `.conda/`.
There is no `.venv`. If Conda is not initialized in your terminal, use:

```bash
source /home/sajin/miniconda3/etc/profile.d/conda.sh
conda activate "$PWD/.conda"
```

Alternatively, invoke the interpreter directly from the repository:

```bash
.conda/bin/python --version
```

### Create your first administrator

```bash
python -m webapp.auth_cli create-admin admin
```

Enter and confirm a password when prompted. Password entry is private; it is
not supplied on the command line. No default account or password is shipped.

Rules:

- Usernames have 3–64 characters, start with a letter or number, and contain
  letters, numbers, dots, underscores, or hyphens.
- Usernames are normalized to lowercase; surrounding whitespace is removed.
- Passwords have 12–1024 characters and are case-sensitive. Password whitespace
  is preserved.
- Duplicate usernames are rejected, including differences only in case.
- `create-admin` works only while the authentication database has no accounts.
  Afterward, create accounts through the admin screen.

The CLI can be run before or after the web server starts. Both use the same
default authentication database unless `POWDER_AUTH_DB` is set differently.

### Start the webapp

If the application has already been started for this session, open
**http://localhost:5000**; do not start a second server on the same port.

For a normal manual start:

```bash
export POWDER_AUTH_STATION_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m webapp.app
```

The generated credential remains in the environment. Station processes launched
by the dashboard inherit it automatically. Log in with the administrator account
you created. **User accounts** and **Sign out** appear in the dashboard header.

The application still uses its existing port, server entry point, and process
ownership behavior. `Ctrl+C` stops a foreground server; the existing launcher
cleanup handles processes it owns.

## 3. Installing on another development computer

From a checkout of this repository, create a dedicated Conda environment:

```bash
conda create --prefix "$PWD/.conda" python=3.11 pip -y
conda activate "$PWD/.conda"
```

For dashboard/authentication development without running vision inference:

```bash
python -m pip install flask==3.1.3 structlog==25.4.0 \
  ruamel.yaml==0.19.1 PyYAML==6.0.3 opencv-python==4.10.0.84 \
  numpy==1.26.4 pytest==9.1.1
```

Flask supplies Werkzeug, which provides password hashing. The authentication
layer introduces no additional external login service, email service, or database
server.

For actual station operation, follow the original [README](../README.md) and
the package/driver notes in `requirements.txt`. Its Torch CUDA pins and Paddle
runtime requirements reflect the original installation; select compatible
packages for the machine running the cameras. Authentication does not change
those requirements or automatically supply model weights.

The environment created during this implementation includes the lightweight
webapp dependencies plus CPU Torch/Torchvision, Ultralytics, BoxMOT, PyMongo and
SQLAlchemy needed for publisher and process-isolation regression tests. It does
not include PaddleOCR/PaddlePaddle. Calibration files, camera assignments, model
weights and recorded test videos are per-install artifacts and are absent from
this fresh clone.

## 4. Managing accounts

Sign in as an administrator, then select **User accounts**.

### Create a user

1. Enter a unique username and a password meeting the rules above.
2. Leave **Administrator access** unchecked for an ordinary operator.
3. Select **Create user**.
4. Give the user their credentials through your normal local process.

An ordinary user has exactly the same access to existing station features as an
administrator. The additional administrator permission is only account management.

### Create another administrator

Use the same form with **Administrator access** checked. An account's admin role
is selected at creation; there is no role-editing endpoint in this implementation.

### Disable or enable an account

Select **Disable** beside the account to revoke its logins and prevent new ones.
Select **Enable** to allow login again. Re-enabling does not resurrect old sessions.
The last active administrator cannot be disabled.

### Reset a password

Enter the replacement password beside the account and select **Reset password**.
All of that account's existing sessions are revoked. Resetting your own password
also signs you out on your next request; sign back in with the replacement.

There is no self-registration, email recovery, or ordinary-user password-change
screen. Users ask an administrator for account changes.

### Recover a forgotten administrator password

On the local computer, from the same environment and database configuration:

```bash
python -m webapp.auth_cli reset-password admin
```

This command prompts for a replacement and confirmation, and revokes that user's
sessions. It does not enable a disabled account or change its role. Account
recovery through this command relies on local access to the authentication database.

## 5. Sessions and browser behavior

- A successful login creates a fresh, unpredictable session token. The previous
  session used to submit the login form is removed.
- Authenticated sessions have a fixed **12-hour** lifetime. Viewing pages or
  polling status does not extend it.
- The cookie lasts across browser restarts until its expiry. **Sign out** removes
  the current session; password resets and disabling revoke all sessions for that
  account.
- The cookie is called `powder_session`, is HttpOnly, has `SameSite=Strict`, and
  applies to `/`. The browser receives the opaque token; the database stores its
  SHA-256 hash.
- Opening the login form without a session creates a 15-minute anonymous session
  used only to protect the login submission against CSRF. It gives no application
  access.
- Dashboard JavaScript adds the CSRF header to existing mutating requests. It
  returns the browser to the login page on an API `401` or the fixed expiry timer.
- MJPEG responses recheck session validity about once per second while delivering
  frames. Revoked/expired sessions stop receiving new images. The original stream
  iterator is closed so its existing cleanup runs.
- Authentication responses are marked `Cache-Control: no-store` and vary by cookie.
- Signing out or expiring a session does not stop station processing or station
  handoff. A running station uses its own machine credential.

## 6. Configuration

Set environment variables **before** importing or starting the web application.

| Variable | Default | Purpose |
|---|---|---|
| `POWDER_AUTH_STATION_TOKEN` | Unconfigured | Shared machine credential for existing station HTTP requests. Must contain 32–256 ASCII letters, numbers, underscores or hyphens. Generate it with `secrets.token_urlsafe(32)`. |
| `POWDER_AUTH_DB` | `webapp/auth.db`, resolved from this repository's webapp directory | Select an authentication database. An absolute path is recommended for a custom location; its parent directory must already exist. Both CLI and webapp must use the same value. |
| `POWDER_AUTH_COOKIE_SECURE` | Off | Set exactly `1` when serving the application through HTTPS. Leave off for local HTTP or the browser will not send the cookie over HTTP. |

There is no authentication-disable setting or special `TESTING` bypass. There is
no default machine credential. If it is missing, malformed, or does not match,
station ingestion and automatic handoff calls fail closed. Browser login can
still be used to manage accounts and view the dashboard.

The web server captures its machine credential at initialization. Each publisher
captures its value when constructed. Restart both the server and separately
launched publishers when changing that credential. Generating a new token at a
normal restart works for dashboard-launched children because they inherit the
new server environment.

The running server started by the coding session generates its credential
privately at launch. Dashboard-launched children receive it. If you want to run
publishers manually from another terminal, use a normal manual start with an
environment value shared by the server and those publishers.

## 7. Architecture and file map

```text
Browser
  -> login + session cookie + CSRF
  -> Flask before-request authentication wrapper
  -> existing dashboard/API handlers

Station publisher
  -> existing requests + Authorization: Bearer <machine credential>
  -> same wrapper, restricted machine endpoint list
  -> existing ingest handlers / automatic process-start handler

Authentication wrapper -> webapp/auth.db
Existing analytics    -> webapp/analytics.db
```

| File | Responsibility |
|---|---|
| `webapp/auth_store.py` | SQLite account/session persistence, scrypt password hashes, revocation, validation, login throttling. |
| `webapp/auth.py` | Authentication blueprint, request checks, CSRF checks, admin permission checks, cookie handling and authenticated streaming wrapper. |
| `webapp/auth_cli.py` | Local first-admin setup and password recovery. Does not import the web server or vision frameworks. |
| `webapp/app.py` | Calls `init_auth(app)`; existing handlers retain their original behavior. |
| `src/utils/webapp_publisher.py` | Reads the machine credential and attaches it to existing HTTP POSTs. |
| `webapp/templates/auth/` | Login, user management and account-error pages. |
| `webapp/static/auth.js` | Shared authenticated browser fetch helper and expiry handling. |
| `webapp/static/auth.css` | Styles scoped to authentication UI. |
| `webapp/templates/index.html` | Login metadata, current username, admin account link and sign-out form. |
| `webapp/static/app.js`, `calibration.js` | Existing fetch calls use the authentication helper. Request paths, bodies and business logic stay the same. |

Password hashes use Werkzeug's salted scrypt implementation. Session and CSRF
values are generated with Python's `secrets` module. SQL queries use parameters.
The authentication database is created with owner-only file permissions on
platforms supporting POSIX permissions.

### Authentication database tables

| Table | Fields and purpose |
|---|---|
| `users` | `id`, unique normalized `username`, `password_hash`, `is_admin`, `enabled`. |
| `sessions` | `token_hash`, nullable `user_id`, `csrf_token`, `expires_at`. Null user IDs are anonymous login-form sessions. |
| `login_failures` | Normalized `username`, client `address`, timestamp `ts`; supports persistent login throttling. |

Within a rolling five-minute window, five failures for a username or ten failures
from one client address block further attempts with `429`. Unknown/disabled users
use the same invalid-credentials message. Unknown users still incur a password
hash check. Successful login clears that username's recorded failures.

Account updates that must preserve the last active administrator use SQLite
transactions. Disabling and resetting remove the affected user's sessions.
Expired sessions are pruned when a new session is created.

## 8. HTTP interface

### Human-facing authentication routes

These accept HTML forms, not JSON. All POST forms require `csrf_token`.

| Method and path | Access | Fields / result |
|---|---|---|
| `GET /auth/login` | Public | Renders the sign-in form and obtains login-form CSRF protection. |
| `POST /auth/login` | Public, with login-form CSRF | `username`, `password`, `csrf_token`, optional `next`; successful login redirects with `303`. |
| `POST /auth/logout` | Logged-in user | Revokes current session, removes cookie and redirects to login. |
| `GET /auth/users` | Admin | Account management page. |
| `POST /auth/users` | Admin | `username`, `password`, optional `is_admin=1`; creates account. |
| `POST /auth/users/<id>/enabled` | Admin | `enabled=0` or `enabled=1`. |
| `POST /auth/users/<id>/password` | Admin | `password`; resets password and revokes sessions. |

The login redirect destination is restricted to `/` or `/auth/users`; external
redirect destinations are not accepted. Static assets remain public to render
the login page.

### Existing browser APIs

All existing browser APIs require a valid user session. GET requests need no CSRF
header. POST and other mutating requests require `X-CSRF-Token` or a form field
`csrf_token` matching the current session. This includes station start/stop,
cycle reset, device assignments, camera sessions, camera controls, calibration
saves and recipe-setting saves.

For example, dashboard code should use:

```javascript
const response = await window.PLVAuth.fetch("/api/station1/process/start", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ continuous: true }),
});
const result = await response.json();
if (!response.ok) throw new Error(result.error || "Could not start station");
```

The helper preserves the request's payload and content type, supplies session
credentials and CSRF, and rejects requests to a different origin. MJPEG images
continue to use their existing `<img>` URLs; the browser sends the session cookie.

### Machine-authenticated endpoints

Only these existing POST endpoints accept machine credentials:

```text
POST /api/<station>/ingest/frame
POST /api/<station>/ingest/event
POST /api/<station>/ingest/end
POST /api/<station>/process/start
```

The last endpoint supports the existing automatic handoff. It can also be called
by a logged-in browser with CSRF. Ingestion requires machine authentication even
if a browser has a valid user session.

Use `Authorization: Bearer <POWDER_AUTH_STATION_TOKEN>`. Machine credentials do
not authorize viewing dashboards, reading analytics, calibrating cameras,
stopping processes, resetting cycles, or managing accounts. They are not user
sessions and do not require browser CSRF.

Station request bodies, status headers, command responses and handoff decisions
remain unchanged. The publisher keeps its original best-effort behavior: a
failed authenticated POST returns `False` and is logged without disrupting the
vision decision loop. Missing/malformed credential configuration makes no HTTP
request. Authorization is attached as a non-redirected header, so an HTTP redirect
cannot forward the secret to another host.

### Status codes

| Status | Meaning for authentication |
|---|---|
| `302` | An unauthenticated human-facing page redirects to login. |
| `303` | Successful login/logout or account form submission redirects to a page. |
| `400` | Invalid account form data, duplicate username, missing user, or attempted last-admin disable. |
| `401` | Invalid login credentials, unauthenticated browser API, or invalid/missing machine credentials. |
| `403` | Invalid CSRF, non-admin account action, or machine credential used outside its endpoint allowlist. |
| `413` | Authentication form exceeds its 8 KB limit. Existing upload limits elsewhere are unchanged. |
| `429` | Too many failed logins; wait for the five-minute window to clear. |
| `503` | Authentication database unavailable while handling an authentication request. Access fails closed. |

API authentication errors return JSON with `error` and `login_url`. Authentication
page/form errors render HTML. Once authenticated, existing endpoint validation
and responses remain those of the original application.

## 9. Manual end-to-end test walkthrough

### A. Verify the login boundary

1. Create the first admin if you have not already done so.
2. Open an incognito/private window at `http://localhost:5000`.
3. Confirm you see **Sign in**, rather than the dashboard.
4. Open `http://localhost:5000/api/overview` before login: expect JSON with `401`.
5. Try a wrong password once: expect **Invalid username or password**.
6. Sign in correctly: expect the original dashboard and the admin account link.

Use `localhost` consistently for this test; `127.0.0.1` is a different cookie host.

### B. Verify admin and ordinary-user access

1. In **User accounts**, create `operator-test` with a password you choose, leaving
   administrator access unchecked.
2. Use another private browser session to sign in as `operator-test`.
3. Confirm Overview, Analytics, Live Monitoring and Calibration are available.
4. Confirm there is no **User accounts** link for the operator.
5. Navigate directly to `/auth/users` as the operator: expect an access-denied page
   with `403`.

### C. Verify revocation and password reset

1. Keep the operator logged in in that second browser session.
2. As admin, disable `operator-test`.
3. Refresh the operator dashboard or let its polling continue: it must lose API
   access and return to login. An active stream stops delivering new frames.
4. Confirm the disabled user cannot sign in with the correct password.
5. Enable the user again. Sign in using the original password.
6. As admin, reset that user's password to a new one.
7. Confirm the old session loses access and the old password fails.
8. Confirm the replacement password works.
9. Try disabling the only active admin: expect rejection without changing access.

### D. Verify logout and CSRF

1. As a logged-in user, select **Sign out** and confirm the login screen appears.
2. Revisit `/api/overview`: expect `401`.
3. Log in again. From the browser's developer-console on the dashboard, run:

   ```javascript
   const response = await fetch("/api/station1/process/stop", { method: "POST" });
   console.log(response.status); // 403: no CSRF token, handler is not called
   ```

4. Existing UI buttons use the authenticated helper, so they supply the required
   CSRF token. Do not manually stop an operating station just to test this check.

The fixed 12-hour expiry is covered by automated tests; you do not need to wait
12 hours or alter the live database to verify it.

### E. Verify station operation when installation artifacts are available

1. Install the original camera/vision runtime and provide the existing trained
   models and per-install files.
2. In **Calibration**, assign the cameras and save the appropriate calibration
   regions. This intentionally uses the original application workflow.
3. Start a station from **Live Monitoring**. Confirm process status and the
   annotated stream behave as before.
4. Confirm real decision events reach Overview/Analytics.
5. With the original handoff-enabled mode, confirm the next station starts when
   the existing decision conditions require it.
6. Sign out while processing continues, then log back in and confirm the station
   is still live. Authentication does not alter that running process.

For this fresh clone, Station 1 is configured to use PaddleOCR and Station 2's
weights path is `models/detection/runs/plate_v4_yolo11n/weights/best.pt`.
Those runtime prerequisites must be supplied for real inference. Recipe values
and existing audit database settings have not been changed for this authentication
work.

## 10. Automated checks

### Authentication and real HTTP round trip

```bash
python -m pytest tests/unit/test_auth_store.py tests/unit/test_auth_cli.py \
  tests/unit/test_auth_routes.py tests/unit/test_auth_roundtrip.py \
  tests/unit/test_station_auth_transport.py -q
node --test tests/unit/test_auth_browser.cjs
```

The HTTP test starts a temporary local server and uses real HTTP requests,
temporary account/analytics databases, and the actual base station publisher. It
tests login, CSRF-protected start, JPEG/status publishing, event persistence,
automatic handoff, logout, and machine access after logout. Only the station
launcher is substituted to avoid opening cameras or starting vision inference.

### Focused regression suite

With the additional publisher dependencies described above:

```bash
python -m pytest \
  tests/unit/test_auth_store.py tests/unit/test_auth_cli.py \
  tests/unit/test_auth_routes.py tests/unit/test_auth_roundtrip.py \
  tests/unit/test_station_auth_transport.py \
  tests/unit/test_webapp_nc_reset.py tests/unit/test_camera_controls_routes.py \
  tests/unit/test_station_runner.py tests/unit/test_station_settings.py \
  tests/unit/test_camera_session.py tests/unit/test_webapp_publisher.py \
  tests/unit/test_process_isolation.py \
  -q -k 'not test_the_real_runner_uses_this_repos_venv'
```

Verification during implementation: **147 passed, 1 deselected** in this Python
suite; **5 passed** in the Node authentication-helper suite. JavaScript syntax
checks also pass for `auth.js`, `app.js` and `calibration.js`.

The deselected test is an existing assertion that the real station runner uses
this repository's `.venv`. It fails on the original code when using Conda without
a `.venv`. Interpreter selection is unchanged: it prefers `.venv` if present,
otherwise uses the current Python executable. Running the webapp from this Conda
environment therefore launches children with this Conda Python.

The full camera/GPU/integration suite was not run. These focused tests do not
claim to verify image-recognition accuracy or the availability of installation
artifacts.

## 11. Guidelines for future development

- Keep new human-facing routes behind the global authentication wrapper. They
  are protected by default; do not create a general public-route bypass.
- Use `window.PLVAuth.fetch` for new dashboard API calls. Do not override global
  browser `fetch` or store session tokens in local storage.
- Browser mutations require CSRF even for administrators.
- Add a machine endpoint to the explicit allowlist only when it is genuinely part
  of station communication. A station token must never grant account management
  or general dashboard access.
- Keep the shared publisher independent of Flask and both vision frameworks.
  The existing process-isolation tests enforce this constraint.
- Do not import the webapp to run account-setup commands; `auth_cli` and
  `auth_store` are deliberately independent.
- In tests, use a temporary `AuthStore`, a real session cookie and real CSRF token.
  `tests/unit/conftest.py` provides an authenticated client for the existing
  webapp regression tests. It does not disable authentication.
- Keep authentication changes separate from vision, recipe, analytics or camera
  behavior. Review changes to the existing handlers and publishers accordingly.

## 12. Persistence and troubleshooting

Preserve `webapp/auth.db` across restarts; it contains accounts, session records
and login-failure records. It is separate from analytics and has no migration
that modifies existing event tables. For backups, use SQLite's backup API or stop
the server and use your normal private database backup process. Restoring an old
backup may also restore sessions that have not yet expired; handle backups as
private authentication data.

| Symptom | What to check |
|---|---|
| Login always says invalid credentials | Username/password, account enabled state, and whether CLI and server use the same `POWDER_AUTH_DB`. |
| `Accounts already exist` from first-admin setup | Sign in with the existing admin or use the local `reset-password` command for that admin. |
| Login returns `429` | Wait five minutes after failed attempts. Changing browser windows does not clear database-backed throttling. |
| Form returns `403` | Reload the form to obtain a valid CSRF token. It may have expired or another login may have rotated the session. |
| Login appears to work but dashboard returns to login | Use the same hostname throughout; make sure Secure cookies are not enabled for plain local HTTP. |
| Station logs `missing_station_auth_configuration` | Credential is missing/malformed. Generate a URL-safe token and start server/publisher with the same value. |
| Ingest or handoff returns `401` | Server and publisher credentials differ, or one was restarted without the configured value. |
| Station token returns `403` | It was used on a non-machine endpoint or with a non-POST method. Use a user session for browser actions. |
| Account service returns `503`, or server fails during auth initialization | Database path exists, its parent directory exists, and the service user can read/write it; check disk availability. |
| Start reports missing camera/calibration, or process fails loading a model | Original installation prerequisites are missing. Check Calibration, per-install files, model weights and runtime dependencies. |
| Port 5000 is already occupied | The server may already be running. Use it or stop that specific server before restarting; do not stop unrelated applications. |

For the server launched during this coding session, logs are at
`.auth-work/server.log` and its PID is recorded in `.auth-work/server.pid`.
Both are ignored local runtime artifacts. For a normal foreground start, logs
appear in that terminal; existing station process logs remain under `logs/`.

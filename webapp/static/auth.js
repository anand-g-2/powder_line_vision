(() => {
  "use strict";

  const csrfToken = document.querySelector('meta[name="auth-csrf-token"]')?.content || "";
  const expiresAt = Number(document.querySelector('meta[name="auth-expires-at"]')?.content || 0);
  let redirecting = false;

  function signInAgain() {
    if (redirecting) return;
    redirecting = true;
    document.querySelectorAll('img[src*="/api/"]').forEach((image) => image.removeAttribute("src"));
    window.location.assign("/auth/login");
  }

  async function authFetch(path, options = {}) {
    const url = new URL(path, window.location.href);
    if (url.origin !== new URL(window.location.href).origin) {
      throw new Error("Authenticated requests must use the same origin.");
    }
    const headers = new Headers(options.headers);
    const method = (options.method || "GET").toUpperCase();
    if (!["GET", "HEAD", "OPTIONS"].includes(method)) {
      headers.set("X-CSRF-Token", csrfToken);
    }
    const response = await fetch(path, { ...options, headers, credentials: "same-origin" });
    if (response.status === 401) {
      signInAgain();
      throw new Error("Please sign in again.");
    }
    return response;
  }

  window.PLVAuth = { fetch: authFetch };
  if (expiresAt) setTimeout(signInAgain, Math.max(0, expiresAt * 1000 - Date.now()));
})();

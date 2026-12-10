// Point non-local deployments (such as Vercel) to the deployed Render backend.
const isLocalHost =
  window.location.hostname === "127.0.0.1" ||
  window.location.hostname === "localhost";

window.MINI_RAG_API_URL =
  window.MINI_RAG_API_URL ||
  (isLocalHost ? "" : "https://assessment-project-1-zamr.onrender.com");

const API_BASE = import.meta.env.VITE_API_BASE_URL || "";

async function fetchApi(path, options) {
  try {
    return await fetch(`${API_BASE}${path}`, options);
  } catch (error) {
    if (error instanceof TypeError) {
      throw new Error(
        "Cannot reach the Academia AI backend. Start the FastAPI server in another terminal, then try again.",
      );
    }
    throw error;
  }
}

export async function askAssistant(question) {
  const response = await fetchApi("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || `The assistant could not respond (${response.status}).`);
  }
  return payload;
}

export async function getHealth() {
  const response = await fetchApi("/api/health");
  if (!response.ok) throw new Error("Unable to reach the Academia AI service.");
  return response.json();
}

export function getSourceUrl(page) {
  return `${API_BASE}/api/source#page=${encodeURIComponent(page)}`;
}

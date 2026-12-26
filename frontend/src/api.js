const API_BASE = "/api";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      detail = data.detail || detail;
    } catch {
      // ignore non-JSON error
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  getHealth: () => request("/health"),
  getFacets: () => request("/facets"),

  searchAll: (payload) =>
    request("/search", { method: "POST", body: JSON.stringify(payload) }),

  getItem: (type, id) => request(`/items/${type}/${id}`),
  getSimilar: (type, id, topK = 8) => request(`/similar/${type}/${id}?top_k=${topK}`),
  getCrossModal: (type, id, topK = 8) => request(`/cross-modal/${type}/${id}?top_k=${topK}`),

  getCollections: () => request("/collections"),
  getCollection: (slug, limit = 8) => request(`/collections/${slug}?limit=${limit}`),

  addInteraction: (item_type, item_id, action) =>
    request("/interactions", {
      method: "POST",
      body: JSON.stringify({ item_type, item_id, action }),
    }),
  removeInteraction: (item_type, item_id, action) =>
    request(`/interactions/${item_type}/${item_id}/${action}`, { method: "DELETE" }),
  getLibrary: (action = null) =>
    request(action ? `/library?action=${action}` : "/library"),

  getHistory: (limit = 30) => request(`/history?limit=${limit}`),
  deleteHistoryItem: (id) => request(`/history/${id}`, { method: "DELETE" }),
  clearHistory: () => request("/history", { method: "DELETE" }),
};

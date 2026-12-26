import { useEffect, useState } from "react";
import { Bookmark, Clock, EyeOff, Heart, RotateCcw, Search, Trash2 } from "lucide-react";
import { api } from "../api";
import MediaCard from "../components/MediaCard";

export default function SavedPage({
  onOpenItem,
  onToggleAction,
  onRunHistoryQuery,
  libraryVersion,
  onHistoryCleared,
}) {
  const [tab, setTab] = useState("save");
  const [items, setItems] = useState([]);
  const [counts, setCounts] = useState({ save: 0, like: 0, dismiss: 0 });
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const loadData = async () => {
    setLoading(true);
    setError("");
    try {
      const [lib, hist] = await Promise.all([
        api.getLibrary(tab === "history" ? null : tab),
        api.getHistory(40),
      ]);
      setItems(lib.items || []);
      setCounts(lib.counts || { save: 0, like: 0, dismiss: 0 });
      setHistory(hist.history || []);
    } catch (err) {
      setItems([]);
      setHistory([]);
      setError(err.message || "Could not load your library. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, [tab, libraryVersion]);

  const handleDeleteHistory = async (id) => {
    try {
      await api.deleteHistoryItem(id);
      setHistory((prev) => prev.filter((h) => h.id !== id));
    } catch (err) {
      setError(err.message || "Could not delete this search.");
    }
  };

  const handleClearHistory = async () => {
    try {
      await api.clearHistory();
      setHistory([]);
      if (onHistoryCleared) onHistoryCleared();
    } catch (err) {
      setError(err.message || "Could not clear search history.");
    }
  };

  return (
    <div>
      <div className="section-head" style={{ marginTop: 12 }}>
        <div>
          <h1 style={{ fontSize: "2.2rem" }}>Your library</h1>
          <p className="section-sub">
            Keep the films and songs you want to come back to.
          </p>
        </div>
      </div>

      <div className="segmented" style={{ marginBottom: 24, flexWrap: "wrap" }}>
        <button type="button" className={`seg-btn ${tab === "save" ? "active" : ""}`} onClick={() => setTab("save")}>
          <Bookmark size={13} style={{ verticalAlign: -2, marginRight: 5 }} />
          Saved ({counts.save})
        </button>
        <button type="button" className={`seg-btn ${tab === "like" ? "active" : ""}`} onClick={() => setTab("like")}>
          <Heart size={13} style={{ verticalAlign: -2, marginRight: 5 }} />
          Liked ({counts.like})
        </button>
        <button type="button" className={`seg-btn ${tab === "dismiss" ? "active" : ""}`} onClick={() => setTab("dismiss")}>
          <EyeOff size={13} style={{ verticalAlign: -2, marginRight: 5 }} />
          Dismissed ({counts.dismiss})
        </button>
        <button type="button" className={`seg-btn ${tab === "history" ? "active" : ""}`} onClick={() => setTab("history")}>
          <Clock size={13} style={{ verticalAlign: -2, marginRight: 5 }} />
          History ({history.length})
        </button>
      </div>

      {error && <div className="error-banner" role="alert">{error}</div>}

      {loading && (
        <div className="media-grid">
          {[0, 1, 2].map((i) => <div key={i} className="skeleton" style={{ height: 280 }} />)}
        </div>
      )}

      {!loading && tab !== "history" && (
        items.length === 0 ? (
          <div className="empty-state">
            <h3>
              {tab === "save"
                ? "Nothing saved yet"
                : tab === "like"
                ? "No liked items yet"
                : "No dismissed items"}
            </h3>
            <p>
              {tab === "like"
                ? "Tap the heart on a film or song to keep it here."
                : tab === "save"
                ? "Bookmark any film or track to revisit it anytime."
                : "Items you dismiss are tucked away from future search results."}
            </p>
          </div>
        ) : (
          <div className="media-grid">
            {items.map((it) => (
              <MediaCard
                key={`${it.type}-${it.id}`}
                item={it}
                onOpen={onOpenItem}
                onToggleAction={onToggleAction}
              />
            ))}
          </div>
        )
      )}

      {!loading && tab === "history" && (
        history.length === 0 ? (
          <div className="empty-state">
            <h3>No search history yet</h3>
            <p>Your natural-language mood searches will appear here so you can replay them in one click.</p>
          </div>
        ) : (
          <div>
            <div style={{ display: "flex", justifyContent: "flex-end", marginBottom: 12 }}>
              <button type="button" className="toggle-chip" onClick={handleClearHistory}>
                <Trash2 size={14} /> Clear all history
              </button>
            </div>
            <div className="history-list">
              {history.map((h) => (
                <div key={h.id} className="history-row">
                  <button
                    type="button"
                    className="history-query-btn"
                    onClick={() => onRunHistoryQuery(h.query)}
                  >
                    <div className="history-query-text">
                      <Search size={14} style={{ verticalAlign: -2, marginRight: 8, color: "var(--lavender)" }} />
                      {h.query}
                    </div>
                    <div className="history-meta">
                      {h.result_count} results · {h.latency_ms} ms · mode: {h.mode} ·{" "}
                      {new Date(h.created_at).toLocaleString()}
                    </div>
                  </button>
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={() => onRunHistoryQuery(h.query)}
                    title="Run again"
                  >
                    <RotateCcw size={15} />
                  </button>
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={() => handleDeleteHistory(h.id)}
                    title="Delete entry"
                  >
                    <Trash2 size={15} />
                  </button>
                </div>
              ))}
            </div>
          </div>
        )
      )}
    </div>
  );
}

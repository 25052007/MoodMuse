import { useCallback, useEffect, useState } from "react";
import { Bookmark, Compass, Film, Home, Layers } from "lucide-react";
import { api } from "./api";
import HomePage from "./pages/HomePage";
import DiscoverPage from "./pages/DiscoverPage";
import CollectionsPage from "./pages/CollectionsPage";
import SavedPage from "./pages/SavedPage";
import DetailModal from "./components/DetailModal";

const DEFAULT_FILTERS = {
  genres: [],
  music_tags: [],
  min_year: "",
  max_year: "",
  min_rating: "",
  language: "",
};

export default function App() {
  const [page, setPage] = useState("home");
  const [facets, setFacets] = useState({ genres: [], languages: [], music_tags: [], year_bounds: {} });
  const [collections, setCollections] = useState([]);
  const [selectedCollection, setSelectedCollection] = useState(null);

  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("hybrid");
  const [personalized, setPersonalized] = useState(false);
  const [sortBy, setSortBy] = useState("relevance");
  const [filters, setFilters] = useState(DEFAULT_FILTERS);

  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [selectedItem, setSelectedItem] = useState(null);
  const [libraryCounts, setLibraryCounts] = useState({ save: 0, like: 0, dismiss: 0 });
  const [libraryVersion, setLibraryVersion] = useState(0);
  const [toast, setToast] = useState("");

  const showToast = useCallback((msg) => {
    setToast(msg);
    setTimeout(() => setToast(""), 2400);
  }, []);

  const refreshCounts = useCallback(async () => {
    try {
      const lib = await api.getLibrary("save");
      setLibraryCounts(lib.counts || { save: 0, like: 0, dismiss: 0 });
    } catch {
      // ignore if backend starting
    }
  }, []);

  useEffect(() => {
    api.getFacets().then(setFacets).catch(() => {});
    api
      .getCollections()
      .then((res) => setCollections(res.collections || []))
      .catch(() => {});
    refreshCounts();
  }, [refreshCounts]);

  const runSearch = useCallback(
    async (
      overrideQuery,
      opts = {}
    ) => {
      const q = (overrideQuery ?? query).trim();
      if (!q) return;
      const effMode = opts.mode ?? mode;
      const effPers = opts.personalized ?? personalized;
      const effSort = opts.sortBy ?? sortBy;
      const effFilters = opts.filters ?? filters;

      setPage("discover");
      setLoading(true);
      setError("");
      setResults(null);
      try {
        const res = await api.searchAll({
          query: q,
          top_k: 12,
          mode: effMode,
          personalized: effPers,
          sort_by: effSort,
          genres: effFilters.genres,
          music_tags: effFilters.music_tags,
          min_year: effFilters.min_year ? Number(effFilters.min_year) : null,
          max_year: effFilters.max_year ? Number(effFilters.max_year) : null,
          min_rating: effFilters.min_rating ? Number(effFilters.min_rating) : null,
          language: effFilters.language || null,
          record_history: opts.recordHistory ?? true,
        });
        setResults(res);
      } catch (err) {
        setError(err.message || "Search failed. Please verify the backend is running.");
      } finally {
        setLoading(false);
      }
    },
    [query, mode, personalized, sortBy, filters]
  );

  const patchItemActions = (itemType, itemId, nextActions) => {
    const updater = (arr) =>
      arr.map((it) =>
        it.type === itemType && it.id === itemId ? { ...it, user_actions: nextActions } : it
      );
    setResults((prev) =>
      prev ? { ...prev, movies: updater(prev.movies), music: updater(prev.music) } : prev
    );
    setSelectedItem((prev) =>
      prev && prev.type === itemType && prev.id === itemId
        ? { ...prev, user_actions: nextActions }
        : prev
    );
  };

  const handleToggleAction = async (item, action) => {
    const has = (item.user_actions || []).includes(action);
    try {
      const res = has
        ? await api.removeInteraction(item.type, item.id, action)
        : await api.addInteraction(item.type, item.id, action);
      patchItemActions(item.type, item.id, res.user_actions || []);
      setLibraryVersion((v) => v + 1);
      refreshCounts();
      const labels = {
        like: has ? "Removed like" : "Liked — future picks will take this into account.",
        save: has ? "Removed from saved" : "Saved to your library",
        dismiss: has ? "Restored item" : "Dismissed from future searches",
      };
      showToast(labels[action]);
    } catch (err) {
      showToast(err.message || "Could not save interaction");
    }
  };

  const handleModeChange = (nextMode) => {
    setMode(nextMode);
    if (query.trim() && results) runSearch(query, { mode: nextMode, recordHistory: false });
  };

  const handlePersonalizedChange = (nextPers) => {
    setPersonalized(nextPers);
    if (nextPers && libraryCounts.like + libraryCounts.save === 0) {
      showToast("Like or save a few films or songs first.");
    }
    if (query.trim() && results) runSearch(query, { personalized: nextPers, recordHistory: false });
  };

  const handleSortChange = (nextSort) => {
    setSortBy(nextSort);
    if (query.trim() && results) runSearch(query, { sortBy: nextSort, recordHistory: false });
  };

  const handleFiltersChange = (nextFilters) => {
    setFilters(nextFilters);
    if (query.trim() && results) runSearch(query, { filters: nextFilters, recordHistory: false });
  };

  const handleResetFilters = () => {
    setFilters(DEFAULT_FILTERS);
    if (query.trim() && results) runSearch(query, { filters: DEFAULT_FILTERS, recordHistory: false });
  };

  const handleOpenCollection = (slug) => {
    setSelectedCollection(slug);
    setPage("collections");
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <div className="app-shell">
      <div className="aura-bg" aria-hidden="true" />

      <header className="site-header">
        <div className="header-inner">
          <button
            type="button"
            className="brand-btn"
            onClick={() => {
              setPage("home");
              window.scrollTo({ top: 0, behavior: "smooth" });
            }}
          >
            <div className="brand-mark">
              <Film size={19} strokeWidth={2.2} />
            </div>
            <div className="brand-text">
              <span className="brand-name">MoodMuse</span>
              <span className="brand-tagline">Find what you feel.</span>
            </div>
          </button>

          <nav className="nav-links" aria-label="Main navigation">
            <button
              type="button"
              className={`nav-btn ${page === "home" ? "active" : ""}`}
              onClick={() => setPage("home")}
            >
              <Home size={15} /> Home
            </button>
            <button
              type="button"
              className={`nav-btn ${page === "discover" ? "active" : ""}`}
              onClick={() => setPage("discover")}
            >
              <Compass size={15} /> Discover
            </button>
            <button
              type="button"
              className={`nav-btn ${page === "collections" ? "active" : ""}`}
              onClick={() => setPage("collections")}
            >
              <Layers size={15} /> Collections
            </button>
            <button
              type="button"
              className={`nav-btn ${page === "saved" ? "active" : ""}`}
              onClick={() => setPage("saved")}
            >
              <Bookmark size={15} /> Saved
              {libraryCounts.save + libraryCounts.like > 0 && (
                <span className="nav-badge">{libraryCounts.save + libraryCounts.like}</span>
              )}
            </button>
          </nav>
        </div>
      </header>

      <main className="main-content">
        {page === "home" && (
          <HomePage
            query={query}
            onQueryChange={setQuery}
            onSearch={(q) => runSearch(q)}
            loading={loading}
            collections={collections}
            onOpenCollection={handleOpenCollection}
            onNavigate={setPage}
          />
        )}

        {page === "discover" && (
          <DiscoverPage
            query={query}
            onQueryChange={setQuery}
            onSearch={(q) => runSearch(q)}
            loading={loading}
            error={error}
            results={results}
            mode={mode}
            onModeChange={handleModeChange}
            personalized={personalized}
            onPersonalizedChange={handlePersonalizedChange}
            sortBy={sortBy}
            onSortChange={handleSortChange}
            filters={filters}
            onFiltersChange={handleFiltersChange}
            onResetFilters={handleResetFilters}
            facets={facets}
            onOpenItem={setSelectedItem}
            onToggleAction={handleToggleAction}
            likeCount={libraryCounts.like + libraryCounts.save}
          />
        )}

        {page === "collections" && (
          <CollectionsPage
            collections={collections}
            selectedSlug={selectedCollection}
            onSelectSlug={setSelectedCollection}
            onOpenItem={setSelectedItem}
            onToggleAction={handleToggleAction}
          />
        )}

        {page === "saved" && (
          <SavedPage
            onOpenItem={setSelectedItem}
            onToggleAction={handleToggleAction}
            onRunHistoryQuery={(q) => {
              setQuery(q);
              runSearch(q);
            }}
            libraryVersion={libraryVersion}
            onHistoryCleared={() => showToast("Search history cleared")}
          />
        )}
      </main>

      <footer className="site-footer">
        <strong>MoodMuse</strong> · Thoughtful discovery for film and music, guided by your mood.
        Data sources: MovieLens, TMDB (not endorsed or certified), and KGRec-Music (CC BY-NC 3.0).
      </footer>

      {selectedItem && (
        <DetailModal
          item={selectedItem}
          onClose={() => setSelectedItem(null)}
          onSelectItem={setSelectedItem}
          onToggleAction={handleToggleAction}
        />
      )}

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}

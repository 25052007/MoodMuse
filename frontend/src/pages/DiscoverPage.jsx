import { useState } from "react";
import { Film, Heart, Music2, SlidersHorizontal } from "lucide-react";
import SearchBar from "../components/SearchBar";
import FilterPanel from "../components/FilterPanel";
import MediaCard from "../components/MediaCard";

export default function DiscoverPage({
  query,
  onQueryChange,
  onSearch,
  loading,
  error,
  results,
  mode,
  onModeChange,
  personalized,
  onPersonalizedChange,
  sortBy,
  onSortChange,
  filters,
  onFiltersChange,
  onResetFilters,
  facets,
  onOpenItem,
  onToggleAction,
  likeCount,
}) {
  const [showFilters, setShowFilters] = useState(false);
  const [tab, setTab] = useState("all");

  const activeFilterCount =
    (filters.genres?.length || 0) +
    (filters.music_tags?.length || 0) +
    (filters.min_year ? 1 : 0) +
    (filters.max_year ? 1 : 0) +
    (filters.min_rating ? 1 : 0) +
    (filters.language ? 1 : 0);

  const movies = results?.movies || [];
  const music = results?.music || [];

  return (
    <div>
      <div style={{ paddingTop: 8 }}>
        <SearchBar
          value={query}
          onChange={onQueryChange}
          onSubmit={(q) => onSearch(q)}
          loading={loading}
        />

        <div className="controls-row">
          <div className="controls-group">
            <div className="segmented" role="group" aria-label="Ranking mode">
              <button
                type="button"
                className={`seg-btn ${mode === "hybrid" ? "active" : ""}`}
                onClick={() => onModeChange("hybrid")}
                title="Balances text matches with genres, tags, and ratings"
              >
                Balanced
              </button>
              <button
                type="button"
                className={`seg-btn ${mode === "semantic" ? "active" : ""}`}
                onClick={() => onModeChange("semantic")}
                title="Finds results based on the wording of your search"
              >
                Text match
              </button>
            </div>

            <button
              type="button"
              className={`toggle-chip ${personalized ? "active" : ""}`}
              onClick={() => onPersonalizedChange(!personalized)}
              title="Give more weight to films and songs similar to what you've liked or saved"
            >
              <Heart size={14} />
              Use my picks{likeCount > 0 ? ` (${likeCount})` : ""}
            </button>

            <button
              type="button"
              className={`toggle-chip ${showFilters || activeFilterCount > 0 ? "active-sky" : ""}`}
              onClick={() => setShowFilters((s) => !s)}
            >
              <SlidersHorizontal size={14} />
              Filters{activeFilterCount > 0 ? ` (${activeFilterCount})` : ""}
            </button>
          </div>

          <div className="controls-group">
            <select
              className="select-pill"
              value={sortBy}
              onChange={(e) => onSortChange(e.target.value)}
              aria-label="Sort results"
            >
              <option value="relevance">Best match</option>
              <option value="semantic">Text match</option>
              <option value="rating">Top rated</option>
              <option value="newest">Newest first</option>
              <option value="oldest">Oldest first</option>
              <option value="popular">Most popular</option>
            </select>
          </div>
        </div>

        {showFilters && (
          <FilterPanel
            facets={facets}
            filters={filters}
            onChange={onFiltersChange}
            onReset={onResetFilters}
          />
        )}
      </div>

      {error && <div className="error-banner">{error}</div>}

      {results && !loading && (
        <div className="results-meta">
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <span>
              Results for <strong>“{results.query}”</strong>
            </span>
            {results.personalized_active && (
              <span className="meta-pill" style={{ background: "var(--coral-soft)", color: "var(--coral)" }}>
                Picks tuned to you
              </span>
            )}
          </div>

          <div className="segmented">
            <button type="button" className={`seg-btn ${tab === "all" ? "active" : ""}`} onClick={() => setTab("all")}>
              All ({movies.length + music.length})
            </button>
            <button type="button" className={`seg-btn ${tab === "movies" ? "active" : ""}`} onClick={() => setTab("movies")}>
              Movies ({movies.length})
            </button>
            <button type="button" className={`seg-btn ${tab === "music" ? "active" : ""}`} onClick={() => setTab("music")}>
              Music ({music.length})
            </button>
          </div>
        </div>
      )}

      {results?.suggestions?.length > 0 && !loading && (
        <div style={{ marginTop: 14, display: "flex", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <span style={{ fontSize: "0.8rem", color: "var(--muted)", fontWeight: 600 }}>Try refining:</span>
          {results.suggestions.map((s) => (
            <button
              key={s}
              type="button"
              className="prompt-chip"
              style={{ fontSize: "0.78rem", padding: "5px 12px" }}
              onClick={() => {
                onQueryChange(s);
                onSearch(s);
              }}
            >
              {s}
            </button>
          ))}
        </div>
      )}

      {loading && (
        <div className="media-grid" style={{ marginTop: 26 }}>
          {[0, 1, 2, 3, 4, 5, 6, 7].map((i) => (
            <div key={i} className="skeleton" />
          ))}
        </div>
      )}

      {!loading && !results && !error && (
        <div className="empty-state" style={{ marginTop: 32 }}>
          <h3>What are you in the mood for?</h3>
          <p>Search for a feeling, a kind of story, or the music you want to hear.</p>
        </div>
      )}

      {!loading && results && (tab === "all" || tab === "movies") && (
        <section className="section" style={{ marginTop: 30 }}>
          <div className="section-head">
            <div>
              <h2 className="section-title">
                <Film size={22} color="var(--sky)" /> Movies
              </h2>
              <p className="section-sub">
                {results.counts?.movie_candidates || 0} candidates matched · MovieLens + TMDB overviews
              </p>
            </div>
          </div>

          {movies.length === 0 ? (
            <div className="empty-state">
              <h3>No movies matched these filters</h3>
              <p>Try widening your year range, clearing a genre filter, or phrasing your mood more broadly.</p>
            </div>
          ) : (
            <div className="media-grid">
              {movies.map((item) => (
                <MediaCard
                  key={`movie-${item.id}`}
                  item={item}
                  onOpen={onOpenItem}
                  onToggleAction={onToggleAction}
                />
              ))}
            </div>
          )}
        </section>
      )}

      {!loading && results && (tab === "all" || tab === "music") && (
        <section className="section" style={{ marginTop: 44 }}>
          <div className="section-head">
            <div>
              <h2 className="section-title">
                <Music2 size={22} color="var(--peach)" /> Music
              </h2>
              <p className="section-sub">
                {results.music_available
                  ? `${results.counts?.music_candidates || 0} candidates matched · KGRec-Music (CC BY-NC 3.0)`
                  : "Music pipeline integration point"}
              </p>
            </div>
          </div>

          {!results.music_available ? (
            <div className="empty-state">
              <h3>Music index isn't built yet</h3>
              <p>{results.music_message || "Run python -m src.music_pipeline to index KGRec-Music tracks."}</p>
            </div>
          ) : music.length === 0 ? (
            <div className="empty-state">
              <h3>No songs matched these filters</h3>
              <p>Try clearing music tag filters or describing the feeling in different words.</p>
            </div>
          ) : (
            <div className="media-grid">
              {music.map((item) => (
                <MediaCard
                  key={`music-${item.id}`}
                  item={item}
                  onOpen={onOpenItem}
                  onToggleAction={onToggleAction}
                />
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
}

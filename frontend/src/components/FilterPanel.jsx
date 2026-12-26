import { RotateCcw } from "lucide-react";

export default function FilterPanel({ facets, filters, onChange, onReset }) {
  const toggleInList = (key, val) => {
    const cur = filters[key] || [];
    const next = cur.includes(val) ? cur.filter((x) => x !== val) : [...cur, val];
    onChange({ ...filters, [key]: next });
  };

  return (
    <div className="filter-panel">
      <div className="filter-row">
        <div className="filter-field">
          <label>Min Year</label>
          <input
            type="number"
            placeholder={String(facets.year_bounds?.min || 1920)}
            value={filters.min_year}
            onChange={(e) => onChange({ ...filters, min_year: e.target.value })}
          />
        </div>
        <div className="filter-field">
          <label>Max Year</label>
          <input
            type="number"
            placeholder={String(facets.year_bounds?.max || 2020)}
            value={filters.max_year}
            onChange={(e) => onChange({ ...filters, max_year: e.target.value })}
          />
        </div>
        <div className="filter-field">
          <label>Min Movie Rating</label>
          <select
            value={filters.min_rating}
            onChange={(e) => onChange({ ...filters, min_rating: e.target.value })}
          >
            <option value="">Any rating</option>
            <option value="3.0">3.0+ stars</option>
            <option value="3.5">3.5+ stars</option>
            <option value="4.0">4.0+ stars</option>
            <option value="4.3">4.3+ stars</option>
          </select>
        </div>
        <div className="filter-field">
          <label>Movie Language</label>
          <select
            value={filters.language}
            onChange={(e) => onChange({ ...filters, language: e.target.value })}
          >
            <option value="">Any language</option>
            {(facets.languages || []).map((l) => (
              <option key={l.code} value={l.code}>
                {l.code.toUpperCase()} ({l.count})
              </option>
            ))}
          </select>
        </div>
      </div>

      {facets.genres?.length > 0 && (
        <div className="filter-field">
          <label>Movie Genres</label>
          <div className="chip-scroll">
            {facets.genres.map((g) => (
              <button
                key={g}
                type="button"
                className={`filter-chip ${filters.genres.includes(g) ? "active" : ""}`}
                onClick={() => toggleInList("genres", g)}
              >
                {g}
              </button>
            ))}
          </div>
        </div>
      )}

      {facets.music_tags?.length > 0 && (
        <div className="filter-field">
          <label>Music Tags</label>
          <div className="chip-scroll">
            {facets.music_tags.slice(0, 22).map((t) => (
              <button
                key={t}
                type="button"
                className={`filter-chip music ${filters.music_tags.includes(t) ? "active" : ""}`}
                onClick={() => toggleInList("music_tags", t)}
              >
                {t}
              </button>
            ))}
          </div>
        </div>
      )}

      <div style={{ display: "flex", justifyContent: "flex-end" }}>
        <button type="button" className="toggle-chip" onClick={onReset}>
          <RotateCcw size={14} /> Reset filters
        </button>
      </div>
    </div>
  );
}

import { ArrowRight } from "lucide-react";
import SearchBar from "../components/SearchBar";

const EXAMPLE_PROMPTS = [
  "A quiet rainy evening",
  "Starting over somewhere new",
  "Songs for the ride home",
];

export default function HomePage({
  query,
  onQueryChange,
  onSearch,
  loading,
  collections,
  onOpenCollection,
  onNavigate,
}) {
  return (
    <div>
      <section className="hero home-hero">
        <div className="hero-eyebrow">FILMS & MUSIC, PICKED BY MOOD</div>
        <h1 className="hero-title">
          Some nights call for a <em>certain story.</em>
        </h1>
        <p className="hero-subtitle">
          Tell us what kind of evening you’re having, or name a scene you have in mind.
          We’ll find films and songs that feel close.
        </p>

        <SearchBar
          value={query}
          onChange={onQueryChange}
          onSubmit={onSearch}
          loading={loading}
        />

        <div className="prompt-chips home-prompts" aria-label="Try a search">
          <span className="prompt-label">Try</span>
          {EXAMPLE_PROMPTS.map((p) => (
            <button
              key={p}
              type="button"
              className="prompt-chip"
              onClick={() => {
                onQueryChange(p);
                onSearch(p);
              }}
            >
              {p}
            </button>
          ))}
        </div>
      </section>

      <section className="section home-collections">
        <div className="section-head">
          <div>
            <h2 className="section-title">Pick a mood to start</h2>
            <p className="section-sub">
              A few places to begin. You can always search for your own.
            </p>
          </div>
          <button type="button" className="link-btn" onClick={() => onNavigate("collections")}>
            Browse all <ArrowRight size={16} />
          </button>
        </div>

        <div className="collections-grid">
          {(collections || []).slice(0, 3).map((col) => (
            <button
              key={col.slug}
              type="button"
              className={`collection-card accent-${col.accent || "sky"}`}
              onClick={() => onOpenCollection(col.slug)}
            >
              <div>
                <div className="collection-emoji">{col.emoji}</div>
                <div className="collection-title">{col.title}</div>
                <p className="collection-sub">{col.subtitle}</p>
              </div>
              <span className="collection-cta">
                Explore collection <ArrowRight size={14} />
              </span>
            </button>
          ))}
        </div>
      </section>
    </div>
  );
}

import { useEffect, useState } from "react";
import { ArrowRight, Film, Music2 } from "lucide-react";
import { api } from "../api";
import MediaCard from "../components/MediaCard";

export default function CollectionsPage({
  collections,
  selectedSlug,
  onSelectSlug,
  onOpenItem,
  onToggleAction,
}) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const slug = selectedSlug || collections?.[0]?.slug;
    if (!slug) return;
    if (!selectedSlug) onSelectSlug(slug);

    let cancelled = false;
    setLoading(true);
    setError("");
    api
      .getCollection(slug, 8)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message || "Failed to load collection");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedSlug, collections?.length]);

  return (
    <div>
      <div className="section-head" style={{ marginTop: 12 }}>
        <div>
          <h1 style={{ fontSize: "2.2rem" }}>Discovery collections</h1>
          <p className="section-sub">
            Browse a few moods, then explore the films and music that come with them.
          </p>
        </div>
      </div>

      <div className="collections-grid">
        {(collections || []).map((col) => (
          <button
            key={col.slug}
            type="button"
            className={`collection-card accent-${col.accent || "sky"} ${
              selectedSlug === col.slug ? "active" : ""
            }`}
            onClick={() => onSelectSlug(col.slug)}
          >
            <div>
              <div className="collection-emoji">{col.emoji}</div>
              <div className="collection-title">{col.title}</div>
              <p className="collection-sub">{col.subtitle}</p>
            </div>
            <span className="collection-cta">
              {selectedSlug === col.slug ? "Currently viewing" : "Explore"} <ArrowRight size={14} />
            </span>
          </button>
        ))}
      </div>

      {error && <div className="error-banner">{error}</div>}

      {loading && (
        <div className="media-grid" style={{ marginTop: 28 }}>
          {[0, 1, 2, 3].map((i) => (
            <div key={i} className="skeleton" />
          ))}
        </div>
      )}

      {!loading && data && (
        <div style={{ marginTop: 36 }}>
          <div className="results-meta">
            <div>
              <strong style={{ fontFamily: "var(--font-display)", fontSize: "1.15rem" }}>
                {data.emoji} {data.title}
              </strong>
            </div>
          </div>

          <section className="section" style={{ marginTop: 26 }}>
            <h2 className="section-title" style={{ marginBottom: 16 }}>
              <Film size={20} color="var(--sky)" /> Films in this mood
            </h2>
            <div className="media-grid">
              {(data.movies || []).map((m) => (
                <MediaCard key={`cm-${m.id}`} item={m} onOpen={onOpenItem} onToggleAction={onToggleAction} />
              ))}
            </div>
          </section>

          {data.music?.length > 0 && (
            <section className="section" style={{ marginTop: 40 }}>
              <h2 className="section-title" style={{ marginBottom: 16 }}>
                <Music2 size={20} color="var(--peach)" /> Soundtrack for this mood
              </h2>
              <div className="media-grid">
                {data.music.map((t) => (
                  <MediaCard key={`ct-${t.id}`} item={t} onOpen={onOpenItem} onToggleAction={onToggleAction} />
                ))}
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  );
}

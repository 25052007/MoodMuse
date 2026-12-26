import { useEffect, useState } from "react";
import {
  Bookmark,
  ExternalLink,
  EyeOff,
  Film,
  Heart,
  Music2,
  Sparkles,
  Star,
  Volume2,
  X,
} from "lucide-react";
import { api } from "../api";
import ArtworkCover from "./ArtworkCover";

export default function DetailModal({ item, onClose, onSelectItem, onToggleAction }) {
  const [detail, setDetail] = useState(item);
  const [activeTab, setActiveTab] = useState("similar");
  const [similar, setSimilar] = useState([]);
  const [crossModal, setCrossModal] = useState([]);
  const [crossMeta, setCrossMeta] = useState(null);
  const [loadingRelated, setLoadingRelated] = useState(false);

  useEffect(() => {
    setDetail(item);
    setActiveTab("similar");
    setSimilar([]);
    setCrossModal([]);
    setCrossMeta(null);

    let cancelled = false;
    setLoadingRelated(true);

    Promise.all([
      api.getItem(item.type, item.id).catch(() => item),
      api.getSimilar(item.type, item.id, 6).catch(() => ({ items: [] })),
      api.getCrossModal(item.type, item.id, 6).catch(() => ({ items: [], available: false })),
    ]).then(([fullItem, simRes, cmRes]) => {
      if (cancelled) return;
      if (fullItem) {
        setDetail({ ...item, ...fullItem, why_match: item.why_match, semantic_score: item.semantic_score });
      }
      setSimilar(simRes.items || []);
      setCrossModal(cmRes.items || []);
      setCrossMeta(cmRes);
      setLoadingRelated(false);
    });

    const onKey = (e) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      cancelled = true;
      window.removeEventListener("keydown", onKey);
    };
  }, [item.type, item.id]);

  // Keep user_actions synced when parent updates item
  useEffect(() => {
    setDetail((prev) => ({ ...prev, user_actions: item.user_actions }));
  }, [item.user_actions]);

  const isMovie = detail.type === "movie";
  const actions = new Set(detail.user_actions || []);
  const liked = actions.has("like");
  const saved = actions.has("save");
  const dismissed = actions.has("dismiss");

  const activeList = activeTab === "similar" ? similar : crossModal;

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true">
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <button type="button" className="modal-close" onClick={onClose} aria-label="Close">
          <X size={18} />
        </button>

        <div className="modal-hero">
          <div className={`modal-poster ${detail.type}`}>
            <ArtworkCover item={detail} />
          </div>

          <div className="modal-info">
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <span className={`mini-tag ${detail.type}`} style={{ fontSize: "0.75rem", padding: "4px 10px" }}>
                {isMovie ? <Film size={12} style={{ verticalAlign: -2, marginRight: 4 }} /> : <Music2 size={12} style={{ verticalAlign: -2, marginRight: 4 }} />}
                {isMovie ? "Film" : "Track"}
              </span>
              {detail.year && <span className="mini-tag">{detail.year}</span>}
              {detail.runtime && <span className="mini-tag">{detail.runtime} min</span>}
              {detail.language && <span className="mini-tag">{detail.language.toUpperCase()}</span>}
              {detail.rating_mean ? (
                <span className="mini-tag" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                  <Star size={12} fill="#eab308" color="#eab308" />
                  {detail.rating_mean.toFixed(1)} ({detail.rating_count} ratings)
                </span>
              ) : null}
              {!isMovie && detail.interaction_count > 0 && (
                <span className="mini-tag">{detail.interaction_count.toLocaleString()} Last.fm plays</span>
              )}
            </div>

            <h2 className="modal-title">{detail.title}</h2>
            {!isMovie && detail.artist && (
              <div style={{ fontSize: "1rem", fontWeight: 600, color: "var(--ink-soft)" }}>
                by {detail.artist}
                {detail.album ? ` · ${detail.album}` : ""}
              </div>
            )}
            {detail.tagline && <p className="modal-tagline">“{detail.tagline}”</p>}

            <p className="modal-desc">
              {isMovie
                ? detail.overview || "No TMDB overview is available for this title."
                : detail.description || "No Songfacts story text is available for this track; matched using its artist, title, and Last.fm tags."}
            </p>

            {detail.why_match && (
              <div className="why-box">
                <span className="why-label">Why this matches</span>
                {detail.why_match}
              </div>
            )}

            <div className="card-tags">
              {(detail.genres || []).map((g) => (
                <span key={g} className="mini-tag movie">{g}</span>
              ))}
              {(detail.tags || []).slice(0, 10).map((t) => (
                <span key={t} className="mini-tag mood">{t}</span>
              ))}
            </div>

            {!isMovie && detail.preview_url && (
              <div className="audio-preview">
                <Volume2 size={18} color="var(--peach)" />
                <audio controls src={detail.preview_url} preload="none">
                  Your browser does not support audio preview.
                </audio>
              </div>
            )}

            <div className="modal-actions">
              <button
                type="button"
                className={`action-btn ${liked ? "active-like" : ""}`}
                onClick={() => onToggleAction(detail, "like")}
              >
                <Heart size={15} fill={liked ? "currentColor" : "none"} />
                {liked ? "Liked" : "Like"}
              </button>
              <button
                type="button"
                className={`action-btn ${saved ? "active-save" : ""}`}
                onClick={() => onToggleAction(detail, "save")}
              >
                <Bookmark size={15} fill={saved ? "currentColor" : "none"} />
                {saved ? "Saved" : "Save"}
              </button>
              <button
                type="button"
                className={`action-btn ${dismissed ? "active-dismiss" : ""}`}
                onClick={() => onToggleAction(detail, "dismiss")}
              >
                <EyeOff size={15} />
                {dismissed ? "Restore" : "Dismiss"}
              </button>
              {detail.external_url && (
                <a
                  href={detail.external_url}
                  target="_blank"
                  rel="noreferrer"
                  className="action-btn"
                >
                  <ExternalLink size={14} />
                  {isMovie ? "View on TMDB" : "Listen preview"}
                </a>
              )}
            </div>

            {!isMovie && (
              <div style={{ fontSize: "0.73rem", color: "var(--muted)" }}>
                Source: {detail.source || "KGRec-Music"} · License: {detail.license || "CC BY-NC 3.0"} (Songfacts & Last.fm attribution).
              </div>
            )}
          </div>
        </div>

        <div className="modal-body">
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
            <div className="segmented">
              <button
                type="button"
                className={`seg-btn ${activeTab === "similar" ? "active" : ""}`}
                onClick={() => setActiveTab("similar")}
              >
                Similar {isMovie ? "films" : "songs"}
              </button>
              <button
                type="button"
                className={`seg-btn ${activeTab === "cross" ? "active" : ""}`}
                onClick={() => setActiveTab("cross")}
              >
                <Sparkles size={12} style={{ verticalAlign: -1, marginRight: 4 }} />
                Matching {isMovie ? "songs" : "films"}
              </button>
            </div>
            {activeTab === "cross" && (
              <span style={{ fontSize: "0.75rem", color: "var(--muted)" }}>
                Matched via shared 384-d text embedding space (themes & mood)
              </span>
            )}
          </div>

          {loadingRelated ? (
            <div className="mini-grid">
              {[0, 1, 2, 3].map((i) => (
                <div key={i} className="skeleton" style={{ height: 180 }} />
              ))}
            </div>
          ) : activeList.length === 0 ? (
            <div className="empty-state" style={{ marginTop: 14, padding: 26 }}>
              {activeTab === "cross" && crossMeta && !crossMeta.available
                ? "The companion music index isn't loaded yet."
                : "No related recommendations available right now."}
            </div>
          ) : (
            <div className="mini-grid">
              {activeList.map((rel) => (
                <div
                  key={`${rel.type}-${rel.id}`}
                  className="mini-card"
                  onClick={() => onSelectItem(rel)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => e.key === "Enter" && onSelectItem(rel)}
                >
                  <div className="mini-card-art">
                    <ArtworkCover item={rel} compact />
                  </div>
                  <div className="mini-card-body">
                    <div className="mini-card-title">{rel.title}</div>
                    <div className="mini-card-sub">
                      {rel.type === "movie"
                        ? `${rel.year || "Film"} · ${(rel.genres || [])[0] || ""}`
                        : rel.artist || "Track"}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

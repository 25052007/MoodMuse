import { Bookmark, EyeOff, Film, Heart, Music2, Star } from "lucide-react";
import ArtworkCover from "./ArtworkCover";

export default function MediaCard({ item, onOpen, onToggleAction }) {
  const isMovie = item.type === "movie";
  const actions = new Set(item.user_actions || []);
  const liked = actions.has("like");
  const saved = actions.has("save");
  const dismissed = actions.has("dismiss");

  return (
    <article className="media-card">
      <div
        className={`card-art-wrap ${item.type}`}
        onClick={() => onOpen(item)}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onOpen(item);
          }
        }}
      >
        <ArtworkCover item={item} />
        <span className="card-badge-top">
          {isMovie ? <Film size={12} /> : <Music2 size={12} />}
          {isMovie ? "Film" : "Music"}
        </span>
      </div>

      <div className="card-body">
        <div
          className="card-title-row"
          onClick={() => onOpen(item)}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              onOpen(item);
            }
          }}
        >
          <h3 className="card-title">{item.title}</h3>
          <div className="card-meta">
            {isMovie ? (
              <>
                {item.year && <span>{item.year}</span>}
                {item.rating_mean ? (
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
                    <Star size={12} fill="#eab308" color="#eab308" />
                    {item.rating_mean.toFixed(1)}
                  </span>
                ) : null}
                {item.language && item.language !== "en" && (
                  <span style={{ textTransform: "uppercase" }}>{item.language}</span>
                )}
              </>
            ) : (
              <>
                <span>{item.artist || "Unknown artist"}</span>
                {item.interaction_count > 0 && (
                  <span>· {item.interaction_count.toLocaleString()} plays</span>
                )}
              </>
            )}
          </div>
        </div>

        <div className="card-tags">
          {isMovie
            ? (item.genres || []).slice(0, 3).map((g) => (
                <span key={g} className="mini-tag movie">
                  {g}
                </span>
              ))
            : (item.tags || []).slice(0, 3).map((t) => (
                <span key={t} className="mini-tag music">
                  {t}
                </span>
              ))}
        </div>

        {item.why_match && (
          <div className="why-box">
            <span className="why-label">Why this matches</span>
            {item.why_match}
          </div>
        )}

        <div className="card-footer">
          <div className="icon-actions">
            <button
              type="button"
              className={`icon-btn ${liked ? "active-like" : ""}`}
              onClick={() => onToggleAction(item, "like")}
              title={liked ? "Unlike" : "Like"}
              aria-label={liked ? "Unlike" : "Like"}
            >
              <Heart size={15} fill={liked ? "currentColor" : "none"} />
            </button>
            <button
              type="button"
              className={`icon-btn ${saved ? "active-save" : ""}`}
              onClick={() => onToggleAction(item, "save")}
              title={saved ? "Remove from saved" : "Save for later"}
              aria-label={saved ? "Unsave" : "Save"}
            >
              <Bookmark size={15} fill={saved ? "currentColor" : "none"} />
            </button>
            <button
              type="button"
              className={`icon-btn ${dismissed ? "active-dismiss" : ""}`}
              onClick={() => onToggleAction(item, "dismiss")}
              title={dismissed ? "Restore" : "Dismiss"}
              aria-label={dismissed ? "Restore" : "Dismiss"}
            >
              <EyeOff size={15} />
            </button>
          </div>
          <button type="button" className="explore-btn" onClick={() => onOpen(item)}>
            Explore
          </button>
        </div>
      </div>
    </article>
  );
}

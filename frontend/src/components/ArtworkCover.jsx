import { useState } from "react";
import { Film, Music2 } from "lucide-react";

const PASTEL_GRADIENTS = [
  "linear-gradient(145deg, #ffd8d1 0%, #ffeef0 100%)",
  "linear-gradient(145deg, #dfd7ff 0%, #f1f6ff 100%)",
  "linear-gradient(145deg, #ffdfc7 0%, #fff4e0 100%)",
  "linear-gradient(145deg, #cde8fb 0%, #eef5ff 100%)",
  "linear-gradient(145deg, #f9e8b2 0%, #fff1df 100%)",
  "linear-gradient(145deg, #d7f2e4 0%, #eaf8f5 100%)",
];

function pickGradient(seedStr = "") {
  let hash = 0;
  for (let i = 0; i < seedStr.length; i++) {
    hash = (hash * 31 + seedStr.charCodeAt(i)) >>> 0;
  }
  return PASTEL_GRADIENTS[hash % PASTEL_GRADIENTS.length];
}

export default function ArtworkCover({ item, className = "card-art", compact = false }) {
  const [imgFailed, setImgFailed] = useState(false);
  const showImage = item.poster_url && !imgFailed;

  if (showImage) {
    return (
      <img
        src={item.poster_url}
        alt={item.title}
        className={className}
        loading="lazy"
        onError={() => setImgFailed(true)}
      />
    );
  }

  return (
    <div
      className="art-fallback"
      style={{ background: pickGradient(`${item.type}-${item.id}-${item.title}`) }}
    >
      {item.type === "movie" ? (
        <Film size={compact ? 22 : 28} strokeWidth={1.6} color="#5e524a" />
      ) : (
        <Music2 size={compact ? 22 : 28} strokeWidth={1.6} color="#5e524a" />
      )}
      {!compact && (
        <>
          <div className="art-fallback-title">{item.title}</div>
          <div className="art-fallback-sub">
            {item.type === "movie" ? item.year || "Film" : item.artist || "Track"}
          </div>
        </>
      )}
    </div>
  );
}

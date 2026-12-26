import { ArrowRight, Cpu, Database, Layers, ShieldCheck, Sparkles } from "lucide-react";

export default function AboutPage({ health }) {
  return (
    <div>
      <section className="hero" style={{ paddingTop: 28, paddingBottom: 18 }}>
        <div className="hero-eyebrow">
          <Cpu size={14} /> How MoodMuse Works
        </div>
        <h1 style={{ fontSize: "clamp(2.2rem, 4.5vw, 3.2rem)", marginBottom: 12 }}>
          Built on meaning, <em>not keywords.</em>
        </h1>
        <p className="hero-subtitle">
          MoodMuse encodes natural-language mood descriptions alongside film overviews, taglines,
          viewer tags, and song stories into a shared 384-dimensional multilingual vector space —
          running smoothly on a local CPU.
        </p>

        <div className="pipeline-strip" style={{ justifyContent: "center" }}>
          <span className="pipeline-step">1. Mood Prompt</span>
          <ArrowRight size={16} color="var(--muted)" />
          <span className="pipeline-step">2. MiniLM-L12-v2 (384-d)</span>
          <ArrowRight size={16} color="var(--muted)" />
          <span className="pipeline-step">3. FAISS CPU IndexFlatIP</span>
          <ArrowRight size={16} color="var(--muted)" />
          <span className="pipeline-step">4. Hybrid Mood Reranker</span>
          <ArrowRight size={16} color="var(--muted)" />
          <span className="pipeline-step">5. Grounded Explanations</span>
        </div>
      </section>

      <div className="about-grid">
        <div className="about-card">
          <h3><Sparkles size={18} style={{ verticalAlign: -3, marginRight: 6, color: "var(--lavender)" }} />Semantic Embeddings</h3>
          <p>
            Every movie and song is embedded once in batches using{" "}
            <strong>paraphrase-multilingual-MiniLM-L12-v2</strong> (384 dimensions, L2-normalized)
            and persisted to disk alongside exact <strong>FAISS IndexFlatIP</strong> indexes for
            fast CPU cosine similarity search.
          </p>
        </div>

        <div className="about-card">
          <h3><Layers size={18} style={{ verticalAlign: -3, marginRight: 6, color: "var(--coral)" }} />Hybrid Ranking Formula</h3>
          <p>
            Semantic similarity stays dominant so popularity never overwhelms a nuanced mood prompt:
          </p>
          <ul style={{ paddingLeft: 18, margin: "8px 0 0" }}>
            <li><strong>Movies:</strong> 72% semantic + 14% tag/genre/text alignment + 10% Bayesian rating + 4% popularity</li>
            <li><strong>Music:</strong> 76% semantic + 17% tag/story alignment + 7% listener popularity</li>
            <li><strong>Personalized mode:</strong> optional +10% cosine boost toward your liked & saved embedding centroid</li>
          </ul>
        </div>

        <div className="about-card">
          <h3><Database size={18} style={{ verticalAlign: -3, marginRight: 6, color: "var(--sky)" }} />Honest Cross-Modal Discovery</h3>
          <p>
            Because both movie descriptions and song stories are encoded with the same multilingual
            MiniLM text model, MoodMuse can project a film's embedding directly into the music index
            (and vice versa) to surface thematically similar picks. It is explicitly{" "}
            <strong>shared-text-embedding matching</strong>, not raw audio or video perception.
          </p>
        </div>

        <div className="about-card">
          <h3><ShieldCheck size={18} style={{ verticalAlign: -3, marginRight: 6, color: "var(--sage)" }} />Data & License Attribution</h3>
          <ul style={{ paddingLeft: 18, margin: "8px 0 0" }}>
            <li><strong>MovieLens Latest-Small:</strong> GroupLens Research (titles, genres, ratings, user tags).</li>
            <li><strong>TMDB API:</strong> Film overviews, taglines, and cached posters. This product uses the TMDB API but is not endorsed or certified by TMDB.</li>
            <li><strong>KGRec-Music:</strong> UPF Music Technology Group (Oramas et al.), licensed <strong>CC BY-NC 3.0</strong> (non-commercial research/educational use). Aggregated from Songfacts.com descriptions and Last.fm tags/interactions.</li>
            <li><strong>iTunes Search API:</strong> Public album art and optional 30-second previews cached locally.</li>
          </ul>
        </div>
      </div>

      {health && (
        <div className="callout-note">
          <strong>Live index status:</strong> {health.movies?.count?.toLocaleString()} movies (
          {health.movies?.with_overview?.toLocaleString()} with TMDB overviews) ·{" "}
          {health.music?.count?.toLocaleString()} songs indexed · Model:{" "}
          <code>{health.model_name}</code> · Backend credentials remain strictly in{" "}
          <code>.env</code> and are never exposed to the browser.
        </div>
      )}
    </div>
  );
}

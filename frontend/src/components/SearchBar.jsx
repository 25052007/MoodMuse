import { ArrowRight, Search, X } from "lucide-react";

export default function SearchBar({
  value,
  onChange,
  onSubmit,
  loading = false,
  placeholder = "What would you like to watch or listen to?",
  autoFocus = false,
}) {
  const handleSubmit = (e) => {
    e.preventDefault();
    if (value.trim()) onSubmit(value.trim());
  };

  return (
    <form className="search-shell" onSubmit={handleSubmit} role="search">
      <Search className="search-icon" size={20} strokeWidth={2.2} />
      <input
        type="text"
        className="search-input"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        aria-label="Search films and music by mood"
        autoFocus={autoFocus}
      />
      {value && (
        <button
          type="button"
          className="search-clear"
          onClick={() => onChange("")}
          aria-label="Clear search"
        >
          <X size={15} />
        </button>
      )}
      <button type="submit" className="search-submit" disabled={loading || !value.trim()}>
        {loading ? "Looking..." : "Show me"}
        {!loading && <ArrowRight size={16} />}
      </button>
    </form>
  );
}

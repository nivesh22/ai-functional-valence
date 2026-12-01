import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { GLOSSARY, type GlossaryTerm } from "../content/glossary";

/**
 * Inline glossary term. Hover or keyboard focus shows the definition; a tap/click toggles it
 * (touch); Escape closes. The definition is always referenced by aria-describedby.
 */
export function Term({ t, children }: { t: GlossaryTerm; children?: ReactNode }) {
  const id = useId();
  const [open, setOpen] = useState(false);
  const [pinned, setPinned] = useState(false);
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    if (!pinned) return;
    const onDoc = (e: PointerEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        setPinned(false);
        setOpen(false);
      }
    };
    document.addEventListener("pointerdown", onDoc);
    return () => document.removeEventListener("pointerdown", onDoc);
  }, [pinned]);
  return (
    <span className="term" ref={ref}>
      <button
        type="button"
        className="term-btn"
        aria-describedby={`${id}-def`}
        aria-expanded={open}
        onClick={() => {
          const next = !pinned;
          setPinned(next);
          setOpen(next);
        }}
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => !pinned && setOpen(false)}
        onFocus={() => setOpen(true)}
        onBlur={() => {
          setOpen(false);
          setPinned(false);
        }}
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            setOpen(false);
            setPinned(false);
          }
        }}
      >
        {children ?? t}
      </button>
      <span role="tooltip" id={`${id}-def`} className="term-tip" data-open={open ? "true" : "false"}>
        <strong>{t}</strong>: {GLOSSARY[t]}
      </span>
    </span>
  );
}

export function Expander({ title, children, tone }: { title: string; children: ReactNode; tone?: "expert" | "fine" }) {
  return (
    <details className={`expander expander-${tone ?? "fine"}`}>
      <summary>
        <span className="expander-label">{title}</span>
      </summary>
      <div className="expander-body">{children}</div>
    </details>
  );
}

export function SectionHead({ id, num, kicker, title, children }: { id: string; num?: string; kicker?: string; title: ReactNode; children?: ReactNode }) {
  return (
    <header className="section-head">
      {(num || kicker) && (
        <div className="section-kicker">
          {num && <span className="section-num">{num}</span>}
          {kicker}
        </div>
      )}
      <h2 id={`${id}-h`} className="section-title">
        {title}
      </h2>
      {children && <p className="section-dek">{children}</p>}
    </header>
  );
}

/** Small SVG icons (decorative; always paired with a text label). */
export function Icon({ name }: { name: IconName }) {
  const common = { width: 22, height: 22, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.6, strokeLinecap: "round" as const, strokeLinejoin: "round" as const, "aria-hidden": true };
  switch (name) {
    case "lock":
      return (
        <svg {...common}>
          <rect x="5" y="11" width="14" height="9" rx="2" />
          <path d="M8 11V8a4 4 0 0 1 8 0v3" />
        </svg>
      );
    case "eye":
      return (
        <svg {...common}>
          <path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6S2 12 2 12z" />
          <circle cx="12" cy="12" r="2.5" />
        </svg>
      );
    case "dice":
      return (
        <svg {...common}>
          <rect x="4" y="4" width="16" height="16" rx="3" />
          <circle cx="9" cy="9" r="1" fill="currentColor" />
          <circle cx="15" cy="15" r="1" fill="currentColor" />
          <circle cx="15" cy="9" r="1" fill="currentColor" />
          <circle cx="9" cy="15" r="1" fill="currentColor" />
        </svg>
      );
    case "split":
      return (
        <svg {...common}>
          <path d="M4 7h7l3 5-3 5H4" />
          <path d="M14 12h6" />
          <path d="M17 9l3 3-3 3" />
        </svg>
      );
    case "zero":
      return (
        <svg {...common}>
          <ellipse cx="12" cy="12" rx="6" ry="8" />
          <path d="M8 18L16 6" />
        </svg>
      );
    case "placebo":
      return (
        <svg {...common}>
          <rect x="3" y="8" width="18" height="8" rx="4" />
          <path d="M12 8v8" />
        </svg>
      );
    case "archive":
      return (
        <svg {...common}>
          <rect x="3" y="4" width="18" height="5" rx="1" />
          <path d="M5 9v10h14V9" />
          <path d="M10 13h4" />
        </svg>
      );
    case "stop":
      return (
        <svg {...common}>
          <path d="M8 3h8l5 5v8l-5 5H8l-5-5V8z" />
          <path d="M9 12h6" />
        </svg>
      );
    case "check":
      return (
        <svg {...common}>
          <path d="M12 3l7 3v5c0 4.5-3 8.5-7 10-4-1.5-7-5.5-7-10V6z" />
          <path d="M9 12l2 2 4-4" />
        </svg>
      );
    case "arrow":
      return (
        <svg {...common} width={16} height={16}>
          <path d="M5 12h14" />
          <path d="M13 6l6 6-6 6" />
        </svg>
      );
    case "external":
      return (
        <svg {...common} width={14} height={14}>
          <path d="M14 4h6v6" />
          <path d="M20 4l-9 9" />
          <path d="M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5" />
        </svg>
      );
    case "sun":
      return (
        <svg {...common} width={18} height={18}>
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
        </svg>
      );
    case "moon":
      return (
        <svg {...common} width={18} height={18}>
          <path d="M20 14.5A8 8 0 0 1 9.5 4 8 8 0 1 0 20 14.5z" />
        </svg>
      );
  }
}
export type IconName = "lock" | "eye" | "dice" | "split" | "zero" | "placebo" | "archive" | "stop" | "check" | "arrow" | "external" | "sun" | "moon";

export function ExtLink({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a href={href} target="_blank" rel="noopener noreferrer" className="ext">
      {children}
      <Icon name="external" />
      <span className="sr-only"> (opens in a new tab)</span>
    </a>
  );
}

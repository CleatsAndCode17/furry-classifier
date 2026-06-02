import { Link, Outlet } from "@tanstack/react-router";
import { useState } from "react";
import { Menu, X } from "lucide-react";

const links = [
  { to: "/", label: "Home" },
  { to: "/predict", label: "Try It" },
  { to: "/about", label: "About" },
  { to: "/notebook", label: "Notebook" },
] as const;

export function Layout() {
  const [open, setOpen] = useState(false);
  return (
    <div className="min-h-screen flex flex-col">
      <div className="text-center text-xs text-muted-foreground py-1 bg-background/50 border-b border-border/50">
        Built by Abdulbari & Hunzla
      </div>
      <header className="sticky top-0 z-50 backdrop-blur-xl bg-background/70 border-b border-border">
        <nav className="max-w-6xl mx-auto px-6 h-16 flex items-center justify-between">
          <Link to="/" className="text-lg font-bold tracking-tight">
            🐾 PawDetect <span className="text-primary">AI</span>
          </Link>
          <div className="hidden md:flex items-center gap-8">
            {links.map((l) => (
              <Link
                key={l.to}
                to={l.to}
                activeOptions={{ exact: l.to === "/" }}
                className="text-sm text-muted-foreground hover:text-foreground transition-colors relative py-1
                  [&[data-status=active]]:text-foreground
                  [&[data-status=active]]:after:content-['']
                  [&[data-status=active]]:after:absolute
                  [&[data-status=active]]:after:left-0
                  [&[data-status=active]]:after:right-0
                  [&[data-status=active]]:after:-bottom-1
                  [&[data-status=active]]:after:h-0.5
                  [&[data-status=active]]:after:bg-primary
                  [&[data-status=active]]:after:rounded-full"
              >
                {l.label}
              </Link>
            ))}
          </div>
          <button
            className="md:hidden p-2 rounded-md hover:bg-accent"
            onClick={() => setOpen((o) => !o)}
            aria-label="Toggle menu"
          >
            {open ? <X size={20} /> : <Menu size={20} />}
          </button>
        </nav>
        {open && (
          <div className="md:hidden border-t border-border px-6 py-4 flex flex-col gap-3 bg-background/95">
            {links.map((l) => (
              <Link
                key={l.to}
                to={l.to}
                onClick={() => setOpen(false)}
                activeOptions={{ exact: l.to === "/" }}
                className="text-sm text-muted-foreground [&[data-status=active]]:text-primary"
              >
                {l.label}
              </Link>
            ))}
          </div>
        )}
      </header>

      <main className="flex-1">
        <Outlet />
      </main>

      <footer className="border-t border-border mt-16">
        <div className="max-w-6xl mx-auto px-6 py-6 text-center text-xs text-muted-foreground">
          Built with TensorFlow & Google Colab • Final Year Project
        </div>
      </footer>
    </div>
  );
}

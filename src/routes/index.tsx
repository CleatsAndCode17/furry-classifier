import { createFileRoute, Link } from "@tanstack/react-router";
import { Brain, Zap, BarChart3, ArrowRight, Upload, Sparkles, CheckCircle2 } from "lucide-react";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "PawDetect AI — Cat vs Dog Classifier" },
      { name: "description", content: "Upload a photo. Our AI decides — Cat or Dog." },
    ],
  }),
  component: Home,
});

function Home() {
  return (
    <div>
      {/* Hero */}
      <section className="max-w-6xl mx-auto px-6 pt-20 pb-24 text-center">
        <div className="inline-flex items-center gap-2 rounded-full border border-border bg-card px-4 py-1.5 text-xs text-muted-foreground mb-6">
          <Sparkles size={14} className="text-primary" /> Powered by a Convolutional Neural Network
        </div>
        <h1 className="text-5xl md:text-7xl font-extrabold tracking-tight">
          PawDetect AI <span className="inline-block">🐾</span>
        </h1>
        <p className="mt-6 text-lg md:text-xl text-muted-foreground max-w-2xl mx-auto">
          Upload a photo. Our AI decides — <span className="text-[color:var(--cat)] font-semibold">Cat</span> or <span className="text-[color:var(--dog)] font-semibold">Dog</span>.
        </p>
        <div className="mt-10 flex justify-center">
          <Link
            to="/predict"
            className="group inline-flex items-center gap-2 rounded-full bg-primary px-7 py-3.5 text-base font-semibold text-primary-foreground shadow-lg shadow-primary/30 hover:shadow-primary/50 transition-all hover:-translate-y-0.5"
          >
            Try It Now <ArrowRight size={18} className="group-hover:translate-x-1 transition-transform" />
          </Link>
        </div>
      </section>

      {/* Features */}
      <section className="max-w-6xl mx-auto px-6 pb-24">
        <div className="grid md:grid-cols-3 gap-6">
          {[
            { icon: Brain, color: "var(--cat)", emoji: "🧠", title: "Deep Learning CNN", desc: "Trained on 23,000 images using a multi-layer convolutional network." },
            { icon: Zap, color: "var(--dog)", emoji: "⚡", title: "Instant Results", desc: "Get predictions in under a second — fully client-side inference." },
            { icon: BarChart3, color: "var(--cat)", emoji: "📊", title: "Confidence Score", desc: "See exactly how sure the AI is with every prediction." },
          ].map((f) => (
            <div key={f.title} className="glass-card p-7">
              <div
                className="w-12 h-12 rounded-xl flex items-center justify-center text-2xl mb-4"
                style={{ background: `color-mix(in oklab, ${f.color} 20%, transparent)` }}
              >
                {f.emoji}
              </div>
              <h3 className="text-lg font-semibold">{f.title}</h3>
              <p className="mt-2 text-sm text-muted-foreground">{f.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* How it works */}
      <section className="max-w-6xl mx-auto px-6 pb-24">
        <h2 className="text-3xl md:text-4xl font-bold text-center">How It Works</h2>
        <div className="mt-12 grid md:grid-cols-3 gap-6">
          {[
            { icon: Upload, step: "01", title: "Upload", desc: "Drop your favorite cat or dog photo." },
            { icon: Sparkles, step: "02", title: "AI Analyzes", desc: "Our CNN runs through 4 convolutional blocks." },
            { icon: CheckCircle2, step: "03", title: "Get Result", desc: "See the prediction with confidence score." },
          ].map((s) => (
            <div key={s.step} className="glass-card p-7 relative">
              <div className="text-xs font-mono text-primary">{s.step}</div>
              <s.icon className="mt-3 text-primary" size={28} />
              <h3 className="mt-4 text-lg font-semibold">{s.title}</h3>
              <p className="mt-2 text-sm text-muted-foreground">{s.desc}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}

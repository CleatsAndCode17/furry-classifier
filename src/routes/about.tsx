import { createFileRoute } from "@tanstack/react-router";
import { Database, Layers, Cpu, BarChart3, Wrench } from "lucide-react";

export const Route = createFileRoute("/about")({
  head: () => ({
    meta: [
      { title: "About the Model — PawDetect AI" },
      { name: "description", content: "Architecture, training, and results behind the PawDetect CNN." },
    ],
  }),
  component: About,
});

const pipeline = [
  { label: "Input", sub: "150×150×3", color: "var(--cat)" },
  { label: "Conv(32)", sub: "+ Pool", color: "var(--cat)" },
  { label: "Conv(64)", sub: "+ Pool", color: "var(--cat)" },
  { label: "Conv(128)", sub: "+ Pool", color: "var(--dog)" },
  { label: "Conv(256)", sub: "+ Pool", color: "var(--dog)" },
  { label: "Flatten", sub: "→ Dropout 50%", color: "var(--dog)" },
  { label: "Dense(512)", sub: "ReLU", color: "var(--primary)" },
  { label: "Output", sub: "Cat / Dog", color: "var(--primary)" },
];

function Section({
  icon: Icon, title, children,
}: { icon: typeof Database; title: string; children: React.ReactNode }) {
  return (
    <div className="glass-card p-7">
      <div className="flex items-center gap-3">
        <div className="w-10 h-10 rounded-lg bg-primary/15 flex items-center justify-center">
          <Icon className="text-primary" size={20} />
        </div>
        <h2 className="text-xl font-semibold">{title}</h2>
      </div>
      <div className="mt-4 text-sm text-muted-foreground leading-relaxed">{children}</div>
    </div>
  );
}

function About() {
  const stats = [
    { label: "Test Accuracy", value: "~92%" },
    { label: "Parameters", value: "~2.5M" },
    { label: "Training Images", value: "18,600" },
    { label: "Epochs", value: "~15" },
  ];
  return (
    <div className="max-w-4xl mx-auto px-6 py-16">
      <h1 className="text-4xl md:text-5xl font-extrabold text-center">About the Model</h1>
      <p className="mt-3 text-center text-muted-foreground">The CNN powering PawDetect, end to end.</p>

      <div className="mt-12 grid gap-6">
        <Section icon={Database} title="Dataset">
          Microsoft <strong className="text-foreground">Cats vs Dogs</strong> dataset — <strong className="text-foreground">23,262</strong> labeled images.
          Loaded via TensorFlow Datasets (no Kaggle account needed). Split <strong className="text-foreground">80 / 10 / 10</strong> for train / val / test.
        </Section>

        <Section icon={Layers} title="Architecture">
          <div className="flex gap-3 overflow-x-auto pb-2">
            {pipeline.map((p, i) => (
              <div key={i} className="flex items-center gap-3 shrink-0">
                <div
                  className="rounded-xl border-2 px-4 py-3 min-w-[120px] text-center bg-card"
                  style={{ borderColor: p.color }}
                >
                  <div className="font-semibold text-foreground">{p.label}</div>
                  <div className="text-[11px] text-muted-foreground">{p.sub}</div>
                </div>
                {i < pipeline.length - 1 && <span className="text-muted-foreground">→</span>}
              </div>
            ))}
          </div>
        </Section>

        <Section icon={Cpu} title="Training">
          Optimizer: <strong className="text-foreground">Adam</strong> · Loss: <strong className="text-foreground">Binary Crossentropy</strong> ·
          Max <strong className="text-foreground">30 epochs</strong> with <strong className="text-foreground">EarlyStopping (patience=7)</strong> and
          <strong className="text-foreground"> ReduceLROnPlateau</strong>.
        </Section>

        <Section icon={BarChart3} title="Results">
          <div className="grid grid-cols-2 gap-4 mt-2">
            {stats.map((s) => (
              <div key={s.label} className="rounded-xl border border-border bg-card p-5 text-center">
                <div className="text-2xl font-extrabold text-foreground">{s.value}</div>
                <div className="mt-1 text-xs text-muted-foreground">{s.label}</div>
              </div>
            ))}
          </div>
        </Section>

        <Section icon={Wrench} title="Tech Stack">
          TensorFlow / Keras · OpenCV · scikit-learn · Google Colab T4 GPU
        </Section>
      </div>
    </div>
  );
}

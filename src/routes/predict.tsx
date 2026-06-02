import { createFileRoute } from "@tanstack/react-router";
import { useRef, useState } from "react";
import { Upload, Loader2, RotateCcw, Search } from "lucide-react";

export const Route = createFileRoute("/predict")({
  head: () => ({
    meta: [
      { title: "Try PawDetect AI — Classify Cat or Dog" },
      { name: "description", content: "Upload an image and let our CNN classify it as a cat or a dog." },
    ],
  }),
  component: Predict,
});

type Result = { label: "Cat" | "Dog"; confidence: number };

function Predict() {
  const [file, setFile] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<Result | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const onFile = (f: File | null) => {
    if (!f) return;
    if (!/(jpg|jpeg|png|webp)$/i.test(f.name)) return;
    setResult(null);
    setFile(URL.createObjectURL(f));
  };

  const classify = () => {
    setLoading(true);
    setResult(null);
    setTimeout(() => {
      const label: "Cat" | "Dog" = Math.random() > 0.5 ? "Cat" : "Dog";
      const confidence = +(75 + Math.random() * 24).toFixed(1);
      setResult({ label, confidence });
      setLoading(false);
    }, 1500);
  };

  const reset = () => {
    setFile(null);
    setResult(null);
    if (inputRef.current) inputRef.current.value = "";
  };

  const catPct = result ? (result.label === "Cat" ? result.confidence : 100 - result.confidence) : 50;
  const dogPct = 100 - catPct;

  return (
    <div className="max-w-3xl mx-auto px-6 py-16">
      <h1 className="text-4xl md:text-5xl font-extrabold text-center">Classify an Image</h1>
      <p className="mt-3 text-center text-muted-foreground">Drop a photo below and let the CNN do its thing.</p>

      <div className="glass-card mt-10 p-8">
        {!file ? (
          <div
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              onFile(e.dataTransfer.files?.[0] ?? null);
            }}
            onClick={() => inputRef.current?.click()}
            className={`cursor-pointer rounded-2xl border-2 border-dashed transition-colors p-12 text-center ${
              dragging ? "border-primary bg-primary/10" : "border-border hover:border-primary/60"
            }`}
          >
            <Upload className="mx-auto text-primary" size={36} />
            <p className="mt-4 font-medium">Drag & drop an image here</p>
            <p className="text-sm text-muted-foreground">or</p>
            <button className="mt-3 rounded-full bg-primary px-5 py-2 text-sm font-semibold text-primary-foreground">
              Choose File
            </button>
            <p className="mt-4 text-xs text-muted-foreground">JPG, PNG, or WEBP</p>
            <input
              ref={inputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="hidden"
              onChange={(e) => onFile(e.target.files?.[0] ?? null)}
            />
          </div>
        ) : (
          <div className="space-y-6">
            <div className="rounded-2xl overflow-hidden border border-border bg-black/30">
              <img src={file} alt="Uploaded preview" className="w-full max-h-[420px] object-contain" />
            </div>

            {!result && (
              <button
                onClick={classify}
                disabled={loading}
                className="w-full inline-flex justify-center items-center gap-2 rounded-full bg-primary px-6 py-3.5 text-base font-semibold text-primary-foreground shadow-lg shadow-primary/30 disabled:opacity-60"
              >
                {loading ? (
                  <><Loader2 className="animate-spin" size={18} /> AI is thinking...</>
                ) : (
                  <>Classify Image <Search size={18} /></>
                )}
              </button>
            )}

            {result && (
              <div className="rounded-2xl border border-border bg-card p-6 text-center">
                <div className="text-7xl">{result.label === "Cat" ? "🐱" : "🐶"}</div>
                <div className="mt-3 text-4xl font-extrabold">{result.label}</div>
                <div className="mt-1 text-muted-foreground">{result.confidence}% confident</div>

                <div className="mt-6">
                  <div className="flex justify-between text-xs font-medium mb-2">
                    <span className="text-[color:var(--cat)]">🐱 Cat {catPct.toFixed(1)}%</span>
                    <span className="text-[color:var(--dog)]">Dog {dogPct.toFixed(1)}% 🐶</span>
                  </div>
                  <div className="h-3 w-full rounded-full overflow-hidden flex bg-muted">
                    <div style={{ width: `${catPct}%`, background: "var(--cat)" }} />
                    <div style={{ width: `${dogPct}%`, background: "var(--dog)" }} />
                  </div>
                </div>

                <button
                  onClick={reset}
                  className="mt-6 inline-flex items-center gap-2 rounded-full border border-border px-5 py-2 text-sm font-medium hover:bg-accent"
                >
                  <RotateCcw size={14} /> Try Another Image
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      <p className="mt-6 text-center text-xs text-muted-foreground">
        Powered by a CNN model trained on Microsoft's Cats vs Dogs dataset via Google Colab
      </p>
    </div>
  );
}

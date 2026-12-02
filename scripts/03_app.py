"""Etap 3: prototyp systemu – aplikacja Gradio lub tryb wiersza poleceń.

    python scripts/03_app.py                       # interfejs w przeglądarce
    python scripts/03_app.py --image zdjecie.jpg   # predykcja z linii poleceń
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from foodrec import config  # noqa: E402
from foodrec.pipeline import FoodRecognizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.MODEL_PATH))
    ap.add_argument("--image", default=None, help="ścieżka do zdjęcia (tryb CLI)")
    ap.add_argument("--share", action="store_true", help="publiczny link Gradio")
    args = ap.parse_args()

    system = FoodRecognizer.load(args.model)

    if args.image:
        print(json.dumps(system.predict([args.image])[0], indent=2, ensure_ascii=False))
        return

    import gradio

    def run(img):
        if img is None:
            return {}
        return dict(system.predict([img])[0]["dish"])

    gradio.Interface(
        fn=run,
        inputs=gradio.Image(type="pil", label="Zdjęcie posiłku"),
        outputs=gradio.Label(num_top_classes=3, label="Danie"),
        title="Rozpoznawanie dań ze zdjęć",
        description="Własna sieć CNN trenowana od zera na MM-Food-100K.",
        flagging_mode="never",
    ).launch(share=args.share)


if __name__ == "__main__":
    main()

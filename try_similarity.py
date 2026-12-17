"""
Try the multilingual matching for yourself.

    pip install sentence-transformers
    python try_similarity.py demo          # run the built-in examples
    python try_similarity.py compare       # type in your own two sentences
    python try_similarity.py search        # type one complaint, search a small corpus

First run downloads LaBSE (~1.8 GB) and caches it. After that it's instant.
On Apple Silicon pass --device mps for a big speed-up; use cpu elsewhere.
"""

import argparse

# --- built-in examples -------------------------------------------------------
# Each tuple: (label, sentence A, sentence B, what it should show)

DEMO = [
    ("Same pothole, Sinhala vs English",
     "රොඩ්‍රිගෝ පාරේ ලොකු වළක් තියෙනවා",
     "Big pothole on Rodrigo Road",
     "HIGH - same meaning, different script"),

    ("Same pothole, Singlish vs English",
     "rodrigo paare loku walak thiyenawa",
     "Big pothole on Rodrigo Road",
     "HIGH - romanised Sinhala still matches"),

    ("Same pothole, Tamil vs Sinhala",
     "ரொட்ரிகோ சாலையில் பெரிய பள்ளம்",
     "රොඩ්‍රිගෝ පාරේ ලොකු වළක් තියෙනවා",
     "HIGH - no shared characters at all"),

    ("Different problem, same road",
     "රොඩ්‍රිගෝ පාරේ ලොකු වළක් තියෙනවා",
     "Street light not working on Rodrigo Road",
     "LOW - different fault type"),

    ("Same words, opposite meaning",
     "පාරේ වළක් තියෙනවා",
     "පාරේ වළක් නෑ",
     "should be LOWER - negation changes meaning"),

    ("Completely unrelated",
     "Big pothole on Rodrigo Road",
     "කෙසෙල් ගෙඩියක් මිලදී ගත්තා",
     "VERY LOW - nothing in common"),

    ("Same fault, different wording",
     "Large hole in the road surface near the temple",
     "Damaged road, deep pit beside the temple",
     "HIGH - paraphrase, few shared words"),
]

# A tiny corpus for the search demo - stands in for your complaints table.
CORPUS = [
    "Big pothole on Rodrigo Road near the temple",
    "rodrigo paare loku walak, pansala issaraha",
    "ரொட்ரிகோ சாலையில் பெரிய பள்ளம்",
    "Street light not working on Rodrigo Road",
    "Blocked drain on Galle Road, Colombo 03",
    "ගාලු පාරේ කාණුව අවහිර වෙලා",
    "Garbage not collected for three days in Negombo",
    "Traffic signal broken at Main Street junction",
    "පාරේ ලොකු වළක් - මෝටර් සයිකල් වැටෙනවා",
    "Water leak near the bus stand in Ja-Ela",
]


def load(device):
    from sentence_transformers import SentenceTransformer
    print(f"loading LaBSE on {device} (first run downloads ~1.8 GB)...\n")
    return SentenceTransformer("sentence-transformers/LaBSE", device=device)


def bar(score, width=30):
    """Simple visual scale so the numbers are easy to read."""
    filled = max(0, min(width, int(round(score * width))))
    return "█" * filled + "·" * (width - filled)


def verdict(score, threshold=0.85):
    if score >= threshold:
        return "MATCH"
    if score >= threshold - 0.15:
        return "borderline"
    return "no match"


def demo(model, threshold):
    from sentence_transformers import util

    print(f"threshold = {threshold}\n" + "=" * 72)
    for label, a, b, expected in DEMO:
        ea, eb = model.encode([a, b], normalize_embeddings=True)
        score = float(util.cos_sim(ea, eb))
        print(f"\n{label}")
        print(f"  A: {a}")
        print(f"  B: {b}")
        print(f"  {bar(score)}  {score:.3f}  ->  {verdict(score, threshold)}")
        print(f"  expected: {expected}")
    print("\n" + "=" * 72)
    print("Note how the cross-language pairs score high despite sharing no characters,")
    print("and how the negation pair drops - that's sentence meaning, not word overlap.")


def compare(model, threshold):
    from sentence_transformers import util

    print("Type two sentences (any language). Blank line to quit.\n")
    while True:
        a = input("A: ").strip()
        if not a:
            break
        b = input("B: ").strip()
        if not b:
            break
        ea, eb = model.encode([a, b], normalize_embeddings=True)
        score = float(util.cos_sim(ea, eb))
        print(f"   {bar(score)}  {score:.3f}  ->  {verdict(score, threshold)}\n")


def search(model, threshold, top_k):
    from sentence_transformers import util

    print(f"Corpus of {len(CORPUS)} complaints loaded.")
    print("Type a new complaint - it finds the most similar existing ones.")
    print("Blank line to quit.\n")

    corpus_emb = model.encode(CORPUS, normalize_embeddings=True)

    while True:
        q = input("new complaint: ").strip()
        if not q:
            break
        q_emb = model.encode(q, normalize_embeddings=True)
        scores = util.cos_sim(q_emb, corpus_emb)[0]
        ranked = sorted(enumerate(scores.tolist()), key=lambda kv: -kv[1])[:top_k]

        print()
        for rank, (i, s) in enumerate(ranked, 1):
            flag = "  <- possible duplicate" if s >= threshold else ""
            print(f"  {rank}. {bar(s, 20)} {s:.3f}  {CORPUS[i]}{flag}")
        print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["demo", "compare", "search"], default="demo", nargs="?")
    ap.add_argument("--device", default="mps", help="mps on Apple Silicon, else cpu")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--top-k", type=int, default=5)
    a = ap.parse_args()

    m = load(a.device)
    if a.mode == "demo":
        demo(m, a.threshold)
    elif a.mode == "compare":
        compare(m, a.threshold)
    else:
        search(m, a.threshold, a.top_k)

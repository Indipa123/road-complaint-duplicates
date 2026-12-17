"""
How does the embedding model handle real Sri Lankan complaint text?

People write complaints in Sinhala script but keep English words for the
technical terms, because that is what they say in speech:

    "පාරේ ලොකු pothole එකක් තියෙනවා"
     Sinhala script     ↑ English word

QUESTION
    Does this code-mixed form still match the same complaint written in
    pure Sinhala, pure English, and Tamil?

    If it matches English well but pure Sinhala poorly, that is a finding:
    the English technical term pulls the sentence toward English, and a real
    system would struggle to link a code-mixed report with a pure-Sinhala one
    describing the same fault.

    python test_codemix.py                  # run the experiment
    python test_codemix.py --show-terms     # also test term substitution
    python test_codemix.py --interactive    # try your own complaints
"""

import argparse

# Each incident: the same road fault written four ways.
#   mixed   - Sinhala script with English technical terms (how people write)
#   sinhala - pure Sinhala, no English words
#   english - pure English
#   tamil   - pure Tamil
INCIDENTS = [
    {
        "fault": "pothole",
        "mixed":   "පාරේ ලොකු pothole එකක් තියෙනවා",
        "sinhala": "පාරේ ලොකු වළක් තියෙනවා",
        "english": "There is a large pothole on the road",
        "tamil":   "சாலையில் ஒரு பெரிய பள்ளம் உள்ளது",
    },
    {
        "fault": "street light",
        "mixed":   "Junction එකේ street light එක වැඩ කරන්නේ නෑ",
        "sinhala": "හංදියේ විදුලි පහන වැඩ කරන්නේ නෑ",
        "english": "The street light at the junction is not working",
        "tamil":   "சந்திப்பில் தெரு விளக்கு வேலை செய்யவில்லை",
    },
    {
        "fault": "drain",
        "mixed":   "Main Street එකේ drain එක කැඩිලා",
        "sinhala": "ප්‍රධාන වීදියේ කානුව කැඩිලා",
        "english": "The drain on Main Street is broken",
        "tamil":   "பிரதான வீதியில் வடிகால் உடைந்துள்ளது",
    },
    {
        "fault": "garbage",
        "mixed":   "ගමේ පාරේ garbage collect කරන්නේ නෑ",
        "sinhala": "ගමේ පාරේ කුණු එකතු කරන්නේ නෑ",
        "english": "Garbage is not being collected on the village road",
        "tamil":   "கிராம சாலையில் குப்பை சேகரிக்கப்படவில்லை",
    },
    {
        "fault": "water leak",
        "mixed":   "Bus stand එක ළඟ water leak එකක් තියෙනවා",
        "sinhala": "බස් නැවතුම ළඟ ජල කාන්දුවක් තියෙනවා",
        "english": "There is a water leak near the bus stand",
        "tamil":   "பேருந்து நிலையம் அருகே நீர் கசிவு உள்ளது",
    },
    {
        "fault": "road damage",
        "mixed":   "Temple Road එකේ road surface එක damage වෙලා",
        "sinhala": "විහාර පාරේ මාර්ග පෘෂ්ඨය හානි වෙලා",
        "english": "The road surface on Temple Road is damaged",
        "tamil":   "விகாரை வீதியில் சாலை மேற்பரப்பு சேதமடைந்துள்ளது",
    },
]

# For the optional substitution test: English technical term -> Sinhala term.
TERM_MAP = {
    "pothole": "වළක්", "potholes": "වළවල්",
    "street light": "විදුලි පහන", "streetlight": "විදුලි පහන",
    "drain": "කානුව", "drainage": "කානු පද්ධතිය",
    "garbage": "කුණු", "waste": "අපද්‍රව්‍ය",
    "water leak": "ජල කාන්දුව", "leak": "කාන්දුව",
    "road surface": "මාර්ග පෘෂ්ඨය", "damage": "හානි",
    "junction": "හංදිය", "collect": "එකතු",
    "bus stand": "බස් නැවතුම",
}


def substitute_terms(text):
    """Replace English technical terms with their Sinhala equivalents."""
    out, changed = text, []
    # longest first, so "street light" is matched before "light"
    for en in sorted(TERM_MAP, key=len, reverse=True):
        for variant in (en, en.capitalize(), en.title()):
            if variant in out:
                out = out.replace(variant, TERM_MAP[en])
                changed.append(f"{variant}->{TERM_MAP[en]}")
                break
    return out, changed


def bar(score, width=22):
    f = max(0, min(width, int(round(score * width))))
    return "█" * f + "·" * (width - f)


def run(device, threshold, show_terms):
    from sentence_transformers import SentenceTransformer, util

    model = SentenceTransformer("sentence-transformers/LaBSE", device=device)
    print(f"\nthreshold = {threshold}")
    print("Comparing each code-mixed complaint against the same fault written "
          "in pure Sinhala, English and Tamil.\n" + "=" * 78)

    totals = {"sinhala": [], "english": [], "tamil": []}
    sub_before, sub_after = [], []

    for inc in INCIDENTS:
        mixed = inc["mixed"]
        emb = model.encode([mixed, inc["sinhala"], inc["english"], inc["tamil"]],
                           normalize_embeddings=True)

        s_si = float(util.cos_sim(emb[0], emb[1]))
        s_en = float(util.cos_sim(emb[0], emb[2]))
        s_ta = float(util.cos_sim(emb[0], emb[3]))
        totals["sinhala"].append(s_si)
        totals["english"].append(s_en)
        totals["tamil"].append(s_ta)

        print(f"\n[{inc['fault']}]")
        print(f"  mixed   : {mixed}")
        print(f"  vs Sinhala  {bar(s_si)}  {s_si:.3f}  {'MATCH' if s_si >= threshold else 'below'}")
        print(f"  vs English  {bar(s_en)}  {s_en:.3f}  {'MATCH' if s_en >= threshold else 'below'}")
        print(f"  vs Tamil    {bar(s_ta)}  {s_ta:.3f}  {'MATCH' if s_ta >= threshold else 'below'}")

        if show_terms:
            subbed, changes = substitute_terms(mixed)
            if changes:
                e_sub = model.encode(subbed, normalize_embeddings=True)
                s_si2 = float(util.cos_sim(e_sub, emb[1]))
                sub_before.append(s_si)
                sub_after.append(s_si2)
                print(f"  substituted: {subbed}")
                print(f"    ({', '.join(changes)})")
                print(f"  vs Sinhala  {bar(s_si2)}  {s_si2:.3f}   ({s_si2 - s_si:+.3f})")

    n = len(INCIDENTS)
    m_si = sum(totals["sinhala"]) / n
    m_en = sum(totals["english"]) / n
    m_ta = sum(totals["tamil"]) / n

    print("\n" + "=" * 78)
    print("MEAN SIMILARITY of code-mixed complaints against each pure form")
    print(f"  vs pure Sinhala   {bar(m_si)}  {m_si:.3f}   "
          f"({sum(s >= threshold for s in totals['sinhala'])}/{n} above threshold)")
    print(f"  vs pure English   {bar(m_en)}  {m_en:.3f}   "
          f"({sum(s >= threshold for s in totals['english'])}/{n} above threshold)")
    print(f"  vs pure Tamil     {bar(m_ta)}  {m_ta:.3f}   "
          f"({sum(s >= threshold for s in totals['tamil'])}/{n} above threshold)")

    if show_terms and sub_before:
        b = sum(sub_before) / len(sub_before)
        a = sum(sub_after) / len(sub_after)
        print("\nTERM SUBSTITUTION (English technical terms -> Sinhala)")
        print(f"  vs pure Sinhala   before {b:.3f}   after {a:.3f}   ({a - b:+.3f})")

    print("\nWhat this means:")
    gap = m_en - m_si
    if gap > 0.08:
        print(f"  Code-mixed complaints sit closer to English ({m_en:.3f}) than to pure")
        print(f"  Sinhala ({m_si:.3f}) - a gap of {gap:.3f}. The English technical term")
        print("  pulls the sentence toward English, so a code-mixed report and a")
        print("  pure-Sinhala report of the same fault are harder to link than they")
        print("  should be. That asymmetry is worth reporting and worth handling.")
    elif gap < -0.08:
        print(f"  Code-mixed complaints stay closer to Sinhala ({m_si:.3f}) than to")
        print(f"  English ({m_en:.3f}) - the Sinhala grammar dominates the meaning.")
    else:
        print(f"  Code-mixed complaints sit roughly between the two forms")
        print(f"  (Sinhala {m_si:.3f}, English {m_en:.3f}) - the model handles the")
        print("  mixture without a strong pull in either direction, which is a")
        print("  positive result for matching real Sri Lankan complaint text.")

    print(f"\n  Tamil is the hardest case at {m_ta:.3f}, as expected: it shares neither")
    print("  script nor vocabulary with the code-mixed form.")


def interactive(device):
    from sentence_transformers import SentenceTransformer, util

    model = SentenceTransformer("sentence-transformers/LaBSE", device=device)
    print("\nEnter a code-mixed complaint, then the version to compare it with.")
    print("Blank line quits.\n")
    while True:
        a = input("mixed   : ").strip()
        if not a:
            break
        b = input("compare : ").strip()
        if not b:
            break
        e1, e2 = model.encode([a, b], normalize_embeddings=True)
        s = float(util.cos_sim(e1, e2))
        print(f"  {bar(s)}  {s:.3f}")
        subbed, changes = substitute_terms(a)
        if changes:
            e3 = model.encode(subbed, normalize_embeddings=True)
            s2 = float(util.cos_sim(e3, e2))
            print(f"  with terms substituted: {subbed}")
            print(f"  {bar(s2)}  {s2:.3f}   ({s2 - s:+.3f})")
        print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps", help="mps on Apple Silicon, else cpu")
    ap.add_argument("--threshold", type=float, default=0.75)
    ap.add_argument("--show-terms", action="store_true",
                    help="also test substituting English terms with Sinhala")
    ap.add_argument("--interactive", action="store_true")
    a = ap.parse_args()

    interactive(a.device) if a.interactive else run(a.device, a.threshold, a.show_terms)

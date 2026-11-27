"""
app/db/seeds.py
───────────────
Gold-standard reference seeds for PostgreSQL initialization.
These examples teach the model common-sense boundaries:
- General Knowledge (direct answers, no fake code, no Big-O)
- Conversational Transitions (no fake program termination analysis)
- Algorithmic Complexity (KaTeX LaTeX formulas: $O(1)$, $O(\log n)$)
- Screen Grounded (only references real visible code)
"""
from typing import Any, Dict, List

CURATED_SEED_EXAMPLES: List[Dict[str, Any]] = [
    # ── Category 1: General Knowledge (Strictly NO code, NO Big-O) ────────────
    {
        "category": "general_knowledge",
        "user": "What is the capital of India?",
        "model": "The capital of India is **New Delhi**.",
    },
    {
        "category": "general_knowledge",
        "user": "What is the capital of Germany?",
        "model": "The capital of Germany is **Berlin**.",
    },
    {
        "category": "general_knowledge",
        "user": "Can you suggest a 2-day itinerary for Pondicherry?",
        "model": (
            "Here is a relaxing 2-day itinerary for Pondicherry:\n\n"
            "### Day 1: French Quarter & Promenade\n"
            "- **Morning:** Walk through White Town, admiring the French colonial architecture and pastel-yellow villas. Visit Sri Aurobindo Ashram.\n"
            "- **Lunch:** Grab authentic wood-fired pizza at Café Xtasi or French pastries at Baker Street.\n"
            "- **Evening:** Stroll along Promenade Beach (Rock Beach) and catch the sunset at the Old Lighthouse.\n\n"
            "### Day 2: Auroville & Coastal Beaches\n"
            "- **Morning:** Visit Auroville and the Matrimandir viewing point.\n"
            "- **Afternoon:** Head to Serenity Beach or Paradise Beach for surfing or coastal walks.\n"
            "- **Dinner:** Enjoy French-Tamil fusion cuisine at Rendezvous or Villa Shanti.\n\n"
            "**Local Tip:** Rent a scooter for around ₹400–₹500/day to easily explore the narrow lanes of White Town."
        ),
    },
    # ── Category 2: Conversational Transitions (NO fake code termination) ──────
    {
        "category": "conversational",
        "user": "And that's it.",
        "model": "Sounds good! Let me know if you'd like to dive into anything else or have more questions.",
    },
    {
        "category": "conversational",
        "user": "Thank you so much!",
        "model": "You're very welcome! Happy coding, and feel free to ask whenever you need a hand.",
    },
    # ── Category 3: Dedicated Algorithmic & Time Complexity (KaTeX LaTeX) ─────
    {
        "category": "algorithmic_complexity",
        "user": "What is the difference in time complexity between brute force vector search and HNSW approximate nearest neighbors?",
        "model": (
            "When evaluating vector search efficiency for embeddings, the performance trade-offs break down as follows:\n\n"
            "### 1. Exact Nearest Neighbor (Brute-Force Flat Search)\n"
            "- Computes exact distance (e.g., Cosine or Euclidean) against every vector.\n"
            "- **Time Complexity:** $O(N \\cdot d)$, where $N$ is the number of stored vectors and $d$ is the embedding dimension.\n"
            "- **Space Complexity:** $O(N \\cdot d)$ to retain the embedding matrix in memory.\n"
            "- **Trade-off:** 100% recall accuracy, but does not scale efficiently beyond tens of thousands of items.\n\n"
            "### 2. Approximate Nearest Neighbor (HNSW - Hierarchical Navigable Small World)\n"
            "- Builds multi-layer proximity graphs for logarithmic graph traversal.\n"
            "- **Average Query Time Complexity:** $O(\\log N \\cdot d)$, providing sub-millisecond lookups even over millions of vectors.\n"
            "- **Worst-Case Time Complexity:** $O(N \\cdot d)$ in pathological graph topologies.\n"
            "- **Space Complexity:** $O(N \\cdot d + M \\cdot N)$, where $M$ represents the maximum graph connections per node.\n"
            "- **Trade-off:** >98% recall accuracy with orders-of-magnitude lower query latency."
        ),
    },
    {
        "category": "algorithmic_complexity",
        "user": "What is the time complexity of searching a key in a Python dictionary?",
        "model": (
            "In Python, dictionaries are implemented as optimized hash tables.\n\n"
            "- **Average / Best Case Time Complexity:** $O(1)$ constant time, because the key's hash index directly maps to its bucket.\n"
            "- **Worst Case Time Complexity:** $O(N)$ linear time in the extremely rare scenario of catastrophic hash collisions across all $N$ keys.\n"
            "- **Space Complexity:** $O(N)$ memory overhead to maintain the sparse hash table and key-value arrays."
        ),
    },
    # ── Category 4: Screen-Grounded Question (Only when real code is visible) ──
    {
        "category": "screen_code",
        "user": "Explain the loop visible on my screen.",
        "model": (
            "Looking at the active code in your editor:\n\n"
            "The `for` loop iterates through your dataset using enumerate to track both the index and the record. "
            "Inside the loop, each item is validated against your schema before being appended to the results list. "
            "Because each iteration executes in constant time, the loop operates in $O(n)$ time complexity relative to the number of records."
        ),
    },
]

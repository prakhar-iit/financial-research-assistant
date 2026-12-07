"""Build the tool-level retrieval set: queries written the way the agent would call
`search_filings` (one focused need, one filing, with filters), not the user's question.

Most queries split an extended question (`from`) into the per-filing searches an agent
would make. Gold pages started from that question's page labels and were checked against
the indexed text; `evidence` is a regex that the answering text must match. The script
re-checks every query against the index and warns when the evidence also appears on
pages outside the gold set (a hint that the labels are incomplete).

Fields: kind = fact | table | definition | narrative | risk | risk_section | governance;
style = keyword (filing words) | natural (a question) | paraphrase (words the filing
does not use, e.g. "capital expenditures" for "purchases of property and equipment").

Blind set (`blind_queries.jsonl`, 30 queries): the queries in `blind_queries_draft.json`
were written before any answer was looked up; the gold pages in BLIND_LABELS were found
afterwards by searching the filing text (never by running the retrieval pipeline).

    python -m app_eval.retrieval.build_tool_set
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from app.core.config import load_settings

OUT = Path(__file__).with_name("tool_queries.jsonl")
BLIND_DRAFT = Path(__file__).with_name("blind_queries_draft.json")
BLIND_OUT = Path(__file__).with_name("blind_queries.jsonl")

# (doc_id, query, gold pages, evidence regex or None, kind, style, from)
QUERIES: list[tuple[str, str, list[int], str | None, str, str, str]] = [
    # --- Apple FY2025 ---
    ("AAPL-FY2025", "countries included in the Greater China segment", [5, 47], r"Greater China includes", "definition", "natural", "ext_008"),
    ("AAPL-FY2025", "number of full-time equivalent employees", [6, 7], r"166,000", "fact", "keyword", "ext_010"),
    ("AAPL-FY2025", "how many people work at the company", [6, 7], r"166,000", "fact", "paraphrase", "ext_070"),
    ("AAPL-FY2025", "are cash and marketable securities enough to meet cash requirements", [26, 27], r"next 12 months and beyond", "narrative", "natural", "ext_022"),
    ("AAPL-FY2025", "why did Wearables, Home and Accessories net sales decrease", [25], r"Wearables, Home and Accessories net sales decreased", "narrative", "natural", "ext_027"),
    ("AAPL-FY2025", "share repurchase program shares repurchased and amount", [45], r"402 million shares", "fact", "keyword", "ext_028"),
    ("AAPL-FY2025", "how are the new U.S. tariffs affecting the business", [8, 9, 23, 24], r"U\.S\. Tariffs", "narrative", "natural", "ext_034"),
    ("AAPL-FY2025", "EU Digital Markets Act changes to the App Store", [16, 20], r"Digital\W*Markets Act", "narrative", "keyword", "ext_033"),
    ("AAPL-FY2025", "physical risks of climate change and natural disasters", [8, 9], r"climate change", "risk", "natural", "ext_041"),
    ("AAPL-FY2025", "who oversees cybersecurity risk at board level", [19, 20], r"Audit Committee assists the Board", "governance", "natural", "ext_045"),
    ("AAPL-FY2025", "insider trading arrangements adopted by directors and officers", [52], r"Insider Trading Arrangements", "governance", "keyword", "ext_046"),
    ("AAPL-FY2025", "products and services gross margin percentage", [25], r"gross margin percentage", "table", "keyword", "ext_058"),
    ("AAPL-FY2025", "total shareholders' equity balance sheet", [31, 32], r"Total shareholders’ equity\|", "table", "keyword", "ext_066"),
    ("AAPL-FY2025", "operating income by geographic segment", [48], r"Operating income/\(loss\)", "table", "paraphrase", "ext_071"),
    ("AAPL-FY2025", "what drove the growth in research and development expense", [26], r"growth in R&D expense", "narrative", "natural", "ext_083"),
    ("AAPL-FY2025", "safety risks of AI features", [11], r"safety risks", "risk", "keyword", "ext_087"),
    ("AAPL-FY2025", "capital expenditures", [33, 34], r"acquisition of property, plant and equipment", "table", "paraphrase", "ext_067"),
    ("AAPL-FY2025", "business risks", [11, 12, 13], None, "risk_section", "keyword", "rag_test_q1"),
    ("AAPL-FY2025", "financial risks", [18], None, "risk_section", "keyword", "rag_test_q4"),
    # --- Apple FY2024 ---
    ("AAPL-FY2024", "one-time income tax charge related to the State Aid Decision", [27, 42], r"one-time income tax charge", "fact", "keyword", "ext_072"),
    ("AAPL-FY2024", "why did Greater China net sales decrease", [24, 25], r"Greater China net sales decreased", "narrative", "natural", "ext_077"),
    # --- Microsoft FY2025 ---
    ("MSFT-FY2025", "Intelligent Cloud revenue growth driven by Azure", [37, 38], r"Azure and other cloud services revenue grew|Intelligent Cloud revenue increased", "narrative", "keyword", "ext_019"),
    ("MSFT-FY2025", "cash flow statement additions to property and equipment", [50], r"Additions to property and equipment\|", "table", "keyword", "ext_067"),
    ("MSFT-FY2025", "free cash flow", [50], r"Net cash from operations", "table", "paraphrase", "ext_021"),
    ("MSFT-FY2025", "risks from developing and using AI", [17, 18, 23], r"development, deployment, and use of AI", "risk", "natural", "ext_026"),
    ("MSFT-FY2025", "Digital Markets Act compliance obligations", [13, 14], r"Digital Markets Act", "narrative", "keyword", "ext_033"),
    ("MSFT-FY2025", "carbon negative, water positive and zero waste by 2030", [5, 25], r"carbon negative", "narrative", "keyword", "ext_084"),
    ("MSFT-FY2025", "long-term effects of climate change on operations", [28], r"effects of climate change", "risk", "natural", "ext_041"),
    ("MSFT-FY2025", "board oversight of cybersecurity", [31], r"Board of Directors oversees cybersecurity", "governance", "keyword", "ext_045"),
    ("MSFT-FY2025", "Rule 10b5-1 trading arrangements adopted by officers or directors", [85], r"10b5-1 trading arrangement", "governance", "keyword", "ext_046"),
    ("MSFT-FY2025", "competitive risks to the business", [16, 17], r"compet", "risk", "natural", "ext_051"),
    ("MSFT-FY2025", "will AI infrastructure spending reduce operating margins", [34], r"may decrease our operating margins", "narrative", "natural", "ext_048"),
    ("MSFT-FY2025", "revenue from the United States and other countries", [80], r"United States", "table", "keyword", "ext_054"),
    ("MSFT-FY2025", "why were prior period segment results recast", [35, 51, 52], r"recast", "narrative", "natural", "ext_056"),
    ("MSFT-FY2025", "remaining performance obligations", [72], r"remaining performance obligations", "fact", "keyword", "ext_074"),
    ("MSFT-FY2025", "losses on equity method investments including OpenAI", [40, 59], r"OpenAI", "fact", "keyword", "ext_075"),
    ("MSFT-FY2025", "what constrains datacenter capacity growth", [10, 23, 34], r"buildable land", "narrative", "paraphrase", "ext_079"),
    ("MSFT-FY2025", "how many employees", [10], r"228,000", "fact", "paraphrase", "ext_070"),
    ("MSFT-FY2025", "cybersecurity, data privacy and platform abuse risks", [20, 21, 22], None, "risk_section", "keyword", "rag_test_q2"),
    # --- Microsoft FY2024 ---
    ("MSFT-FY2024", "Activision Blizzard acquisition impact on gaming revenue", [39, 44, 45], r"net impact from the Activision", "narrative", "keyword", "ext_076"),
    ("MSFT-FY2024", "Intelligent Cloud segment revenue", [43, 91, 92], r"Intelligent Cloud\|", "table", "keyword", "ext_056"),
    # --- Alphabet FY2025 ---
    ("GOOGL-FY2025", "what does Other Bets consist of", [7, 87, 88], r"Other Bets is a combination|portfolio of Other Bets", "definition", "natural", "ext_009"),
    ("GOOGL-FY2025", "why did other income increase: unrealized gains on equity securities", [35, 39], r"unrealized gains", "narrative", "natural", "ext_020"),
    ("GOOGL-FY2025", "traffic acquisition costs paid to distribution partners", [30, 31, 36, 37], r"traffic acquisition costs|\bTAC\b", "narrative", "keyword", "ext_029"),
    ("GOOGL-FY2025", "Google Search & other revenues", [35, 36, 61], r"Google Search & other\|", "table", "keyword", "ext_030"),
    ("GOOGL-FY2025", "Other Bets operating loss", [35, 38, 39], r"Other Bets operating loss|\|Other Bets\|", "fact", "keyword", "ext_032"),
    ("GOOGL-FY2025", "Digital Markets Act", [19, 22, 78], r"Digital Markets Act", "narrative", "keyword", "ext_033"),
    ("GOOGL-FY2025", "dividend payments to stockholders", [27, 40, 41, 52], r"Dividend payments", "fact", "keyword", "ext_038"),
    ("GOOGL-FY2025", "how much voting power do the founders hold", [23, 24, 80], r"10 votes", "governance", "paraphrase", "ext_047"),
    ("GOOGL-FY2025", "capital expenditures", [41, 52, 53], r"purchases of property and equipment", "table", "paraphrase", "ext_067"),
    ("GOOGL-FY2025", "pending acquisition of Wiz", [35, 43, 76], r"Wiz", "fact", "keyword", "ext_089"),
    ("GOOGL-FY2025", "number of employees", [35], r"190,820", "fact", "paraphrase", "ext_070"),
    ("GOOGL-FY2025", "revenue backlog", [62], r"revenue backlog", "fact", "keyword", "ext_074"),
    ("GOOGL-FY2025", "board oversight of cybersecurity risk", [26], r"oversight responsibility", "governance", "keyword", "ext_045"),
    ("GOOGL-FY2025", "10b5-1 trading plans adopted by directors and officers", [90], r"10b5-1 Trading Plans", "governance", "keyword", "ext_046"),
    ("GOOGL-FY2025", "physical risks from climate change and natural disasters", [13, 14], r"climate change", "risk", "natural", "ext_041"),
    ("GOOGL-FY2025", "what drove the increase in research and development expenses", [38], r"Research and development expenses increased", "narrative", "natural", "ext_083"),
    ("GOOGL-FY2025", "how do AI energy and power constraints affect the business", [13, 20], r"power, water, and land|energy and water demands", "risk", "natural", "ext_086"),
    ("GOOGL-FY2025", "risks related to laws, regulations and policies", [19, 20, 21, 22], None, "risk_section", "keyword", "rag_test_q3"),
    # --- Alphabet FY2024 ---
    ("GOOGL-FY2024", "Google Cloud revenue growth drivers", [40], r"Google Cloud revenues increased", "narrative", "natural", "ext_078"),
]


# Labels for the blind drafts, in draft order: (gold pages, evidence regex).
BLIND_LABELS: list[tuple[list[int], str]] = [
    ([24, 37], r"\|iPhone\|"),
    ([10], r"single-source"),
    ([16, 20, 21], r"antitrust|Epic Games"),
    ([43, 44], r"Total lease liabilities|\|2026\|"),
    ([42, 43, 50], r"unrecognized tax benefits"),
    ([36], r"Services net sales, control transfers over time"),
    ([29, 39], r"Foreign Exchange Rate Risk"),
    ([31, 32, 37], r"Deferred revenue|deferred revenue of"),
    ([2, 31], r"issued and outstanding"),
    ([5], r"indirect distribution channels accounted for"),
    ([33, 34, 38, 80], r"LinkedIn revenue increased|\|LinkedIn\|"),
    ([33, 34, 38, 39], r"Xbox content and services revenue increased|Gaming revenue increased"),
    ([66, 67], r"NOTE 8 — GOODWILL"),
    ([50, 51, 76], r"Stock-based compensation expense\|"),
    ([40], r"severance"),
    ([8, 9, 33, 34, 38, 39], r"Windows OEM"),
    ([72], r"Unearned revenue by segment"),
    ([74], r"not yet commenced"),
    ([26, 41, 72, 83], r"NOPAs"),
    ([39, 44, 45], r"Search and news advertising revenue (excluding|increased)"),
    ([36], r"YouTube ads revenues increased"),
    ([38, 42, 74], r"EC fine|fines and settlements"),
    ([37, 38, 52, 53], r"depreciation"),
    ([42, 80], r"repurchased and subsequently retired|remained available"),
    ([4, 30, 38, 87, 88], r"Alphabet-level activities"),
    ([38, 39, 88], r"Google Services operating income|\|Google Services\|"),
    ([35, 36, 37, 61], r"subscriptions, platforms, and devices"),
    ([63, 64, 66], r"carrying value of our non-marketable|non-marketable equity securities"),
    ([38, 42, 90], r"severance"),
    ([39], r"[Pp]aid clicks"),
]


def blind_queries() -> list[tuple]:
    drafts = json.loads(BLIND_DRAFT.read_text())["queries"]
    assert len(drafts) == len(BLIND_LABELS), "one label per draft query"
    return [(d["doc_id"], d["query"], pages, evidence, d["kind"], d["style"], "blind")
            for d, (pages, evidence) in zip(drafts, BLIND_LABELS)]


def build(chunks, queries=QUERIES, prefix="tq") -> tuple[list[dict], list[str]]:
    records, problems = [], []
    for i, (doc_id, query, pages, evidence, kind, style, source) in enumerate(queries, 1):
        qid = f"{prefix}_{i:03d}"
        if evidence:
            doc = chunks[chunks.doc_id == doc_id]
            matching = doc[doc.text.str.contains(evidence, flags=re.I, regex=True)]
            on_gold = matching[matching.apply(lambda r: any(r.page_start <= p <= r.page_end for p in pages), axis=1)]
            if on_gold.empty:
                problems.append(f"{qid} evidence /{evidence}/ not found on {doc_id} pages {pages}")
            elsewhere = sorted({int(r.page_start) for _, r in matching.iterrows()} - set(pages))
            if elsewhere and len(elsewhere) <= 3:
                print(f"  note {qid}: evidence also on {doc_id} p.{elsewhere} ({query})")
        ticker, year = doc_id.split("-FY")
        records.append({
            "id": qid, "query": query,
            "filters": {"companies": [ticker], "fiscal_years": [int(year)]},
            "gold": [{"doc_id": doc_id, "pages": pages}],
            "evidence": evidence, "kind": kind, "style": style, "from": source,
        })
    return records, problems


def main() -> int:
    import lancedb

    settings = load_settings()
    chunks = lancedb.connect(str(settings.index_dir / "lancedb")).open_table("chunks").to_pandas()
    all_problems = []
    for queries, prefix, out in [(QUERIES, "tq", OUT), (blind_queries(), "bq", BLIND_OUT)]:
        records, problems = build(chunks, queries, prefix)
        for p in problems:
            print("PROBLEM", p)
        out.write_text("".join(json.dumps(r) + "\n" for r in records))
        print(f"wrote {len(records)} queries to {out}")
        all_problems += problems
    return 1 if all_problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

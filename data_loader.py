import os
from typing import List, Dict, Optional

import pandas as pd
from dotenv import load_dotenv

import chromadb
from chromadb.api.types import Documents, Embeddings, IDs, Metadatas

from rag_pipeline import get_embedding_function


load_dotenv()


DATA_PATH = os.getenv(
    "STARTUP_DATA_CSV",
    os.path.join(os.path.dirname(__file__), "big_startup_secsees_dataset.csv"),
)

CHROMA_DIR = os.getenv(
    "CHROMA_DB_DIR",
    os.path.join(os.path.dirname(__file__), "chroma_db"),
)

COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "startups")


def _parse_funding(funding_str: str) -> Optional[float]:
    """Parse funding_total_usd to a float, handling '-' or empty as None."""
    funding_str = funding_str.strip()
    if not funding_str or funding_str == "-":
        return None
    try:
        return float(funding_str)
    except ValueError:
        return None


def _row_to_document(row: pd.Series) -> str:
    """Convert a CSV row into a rich startup case study document."""
    name = str(row.get("name", "")).strip() or "Unknown"
    category_list = str(row.get("category_list", "")).strip() or "Unknown"
    funding_raw = str(row.get("funding_total_usd", "")).strip() or "Unknown"
    funding_value = _parse_funding(funding_raw if funding_raw != "Unknown" else "")
    status = str(row.get("status", "")).strip() or "Unknown"
    homepage_url = str(row.get("homepage_url", "")).strip() or "Unknown"

    country = str(row.get("country_code", "")).strip()
    city = str(row.get("city", "")).strip()
    region = str(row.get("region", "")).strip()
    founded_at = str(row.get("founded_at", "")).strip()
    funding_rounds = str(row.get("funding_rounds", "")).strip()

    geo_parts = [p for p in [city, region, country] if p]
    geo = ", ".join(geo_parts) or "Unknown location"

    # Build human-readable funding string
    if funding_value is not None:
        if funding_value >= 1_000_000_000:
            funding_pretty = f"${funding_value/1_000_000_000:.1f}B"
        elif funding_value >= 1_000_000:
            funding_pretty = f"${funding_value/1_000_000:.1f}M"
        elif funding_value >= 1_000:
            funding_pretty = f"${funding_value/1_000:.1f}K"
        else:
            funding_pretty = f"${int(funding_value)}"
    else:
        funding_pretty = funding_raw if funding_raw != "Unknown" else "Not disclosed"

    # Derive heuristic insights
    insights: List[str] = []

    # Funding-level insight
    if funding_value is not None:
        if funding_value >= 100_000_000:
            insights.append(
                "This company raised very large amounts of capital, indicating strong "
                "investor confidence and a proven growth trajectory."
            )
        elif funding_value >= 10_000_000:
            insights.append(
                "This company raised significant venture funding, enabling aggressive "
                "product development and go-to-market execution."
            )
        elif funding_value > 0:
            insights.append(
                "This company raised modest funding, likely focusing on proving "
                "product-market fit before scaling aggressively."
            )
    else:
        insights.append(
            "Funding information is limited, suggesting either bootstrapping or "
            "undisclosed funding rounds."
        )

    # Status insight
    status_lower = status.lower()
    if "acquired" in status_lower:
        insights.append(
            "The company reached an acquisition outcome, showing a successful exit path."
        )
    elif "operating" in status_lower:
        insights.append(
            "The company is still operating, which suggests a sustainable or growing business."
        )
    elif "closed" in status_lower:
        insights.append(
            "The company eventually shut down, which can highlight risks or pitfalls in this space."
        )

    # Industry / category insight
    if category_list and category_list != "Unknown":
        insights.append(
            f"It operates in the {category_list} space, which shapes its growth model "
            f"and go-to-market strategy."
        )

    # Geography insight
    if geo != "Unknown location":
        insights.append(
            f"The company is based in {geo}, which influences hiring, fundraising, "
            f"and market access dynamics."
        )

    # Stage / rounds insight
    try:
        rounds = int(funding_rounds) if funding_rounds else 0
    except ValueError:
        rounds = 0
    if rounds >= 4:
        insights.append(
            "Multiple funding rounds indicate a multi-stage journey from early traction "
            "through scaling."
        )
    elif rounds == 1:
        insights.append(
            "A single funding round suggests the company focused heavily on early "
            "validation before seeking additional capital."
        )

    if founded_at:
        insights.append(
            f"The company was founded around {founded_at}, so its strategy reflects "
            f"market conditions of that period."
        )

    insights_text = "\n".join(f"- {i}" for i in insights) if insights else "- Limited data available."

    document = (
        f"Company: {name}\n"
        f"Industry: {category_list}\n"
        f"Funding: {funding_pretty}\n"
        f"Status: {status}\n"
        f"Location: {geo}\n"
        f"Website: {homepage_url}\n\n"
        f"Possible Startup Insights:\n"
        f"{insights_text}"
    )
    return document


def load_startup_dataframe(
    csv_path: Optional[str] = None, limit: Optional[int] = None
) -> pd.DataFrame:
    """Load the startup CSV into a pandas DataFrame."""
    path = csv_path or DATA_PATH
    df = pd.read_csv(path)
    if limit is not None:
        df = df.head(limit)
    return df


def build_chroma_collection(
    csv_path: Optional[str] = None,
    limit: Optional[int] = None,
    reset: bool = False,
):
    """Read startups CSV and populate ChromaDB with embedded documents.

    Notes:
    - To avoid hitting embedding rate limits on very large CSVs by default,
      you can control how many rows are loaded via the STARTUP_DATA_LIMIT env var.
    """
    # If no explicit limit is passed, optionally read from env.
    if limit is None:
        limit_env = os.getenv("STARTUP_DATA_LIMIT")
        if limit_env:
            try:
                limit = int(limit_env)
            except ValueError:
                limit = None

    df = load_startup_dataframe(csv_path=csv_path, limit=limit)

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    if reset and COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)

    embedding_fn = get_embedding_function()

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )

    existing_count = collection.count()
    if existing_count > 0 and not reset:
        # Assume already populated
        return collection

    documents: Documents = []
    metadatas: Metadatas = []
    ids: IDs = []

    for idx, row in df.iterrows():
        doc = _row_to_document(row)
        documents.append(doc)
        metadatas.append(
            {
                "name": str(row.get("name", "")).strip(),
                "homepage_url": str(row.get("homepage_url", "")).strip(),
                "category_list": str(row.get("category_list", "")).strip(),
                "funding_total_usd": str(row.get("funding_total_usd", "")).strip(),
                "status": str(row.get("status", "")).strip(),
            }
        )
        ids.append(f"startup_{idx}")

    # Chroma recommends batching; simple single batch here
    collection.add(documents=documents, metadatas=metadatas, ids=ids)

    return collection


if __name__ == "__main__":
    build_chroma_collection(reset=False)

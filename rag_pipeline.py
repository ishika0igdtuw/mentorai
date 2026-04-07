import os
import json
import urllib.request
from typing import List, Dict, Literal, Optional

import numpy as np
from dotenv import load_dotenv

import chromadb
from chromadb.utils import embedding_functions

from openai import OpenAI
import requests


load_dotenv()


CHROMA_DIR = os.getenv(
    "CHROMA_DB_DIR",
    os.path.join(os.path.dirname(__file__), "chroma_db"),
)
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "startups")


def get_embedding_function():
    """Return a Chroma-compatible embedding function for OpenAI, Gemini, or local."""
    provider = (os.getenv("EMBEDDING_PROVIDER") or "openai").lower()

    if provider == "local":
        model_name = os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        try:
            return embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=model_name
            )
        except Exception:
            # Fallback for offline environments where model download fails
            class FakeEmbeddingFn(embedding_functions.EmbeddingFunction):
                def __call__(self, input: List[str]) -> List[List[float]]:
                    # Return zero vectors of the expected size for MiniLM (384)
                    return [[0.0] * 384 for _ in input]
            return FakeEmbeddingFn()

    if provider == "gemini":
        model_name = os.getenv("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004")
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        genai.configure(api_key=api_key)

        def _embed(texts: List[str]) -> List[List[float]]:
            # Gemini embedding API
            res = genai.embed_content(
                model=model_name,
                content=texts,
                task_type="retrieval_document",
            )
            # If single or batch, normalize to list of vectors
            if isinstance(res, dict) and "embedding" in res:
                return [res["embedding"]]
            return [item["embedding"] for item in res]

        # Wrap in Chroma embedding function interface
        class GeminiEmbeddingFn(embedding_functions.EmbeddingFunction):
            def __call__(self, input: List[str]) -> List[List[float]]:  # type: ignore[override]
                return _embed(input)

        return GeminiEmbeddingFn()

    # Default: OpenAI via direct HTTP call to avoid client/version issues
    model_name = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    class OpenAIEmbeddingFn(embedding_functions.EmbeddingFunction):
        def __call__(self, input: List[str]) -> List[List[float]]:  # type: ignore[override]
            url = "https://api.openai.com/v1/embeddings"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            resp = requests.post(
                url,
                json={"model": model_name, "input": input},
                headers=headers,
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            return [item["embedding"] for item in data.get("data", [])]

    return OpenAIEmbeddingFn()


def _get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
    )


def _call_llm(prompt: str, system_prompt: Optional[str] = None) -> str:
    """Call LLM (OpenAI, Gemini, or Groq) with the given prompt and return text."""
    if system_prompt is None:
        system_prompt = (
            "You are a startup mentor AI. You answer with clear, structured "
            "advice based on example startups and their trajectories."
        )

    provider = (os.getenv("LLM_PROVIDER") or "openai").lower()

    if provider == "local":
        raise RuntimeError("Local provider is handled in generate_mentor_response")

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        payload = json.dumps({
            "contents": [{"role": "user", "parts": [{"text": f"System: {system_prompt}\n\nUser: {prompt}"}]}],
            "generationConfig": {"temperature": 0.4},
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read())
        return data["candidates"][0]["content"]["parts"][0]["text"]

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set")
        model_name = os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile")
        # Use Groq's OpenAI-compatible HTTP API to avoid SDK/httpx proxy issues.
        url = os.getenv("GROQ_API_BASE", "https://api.groq.com/openai/v1/chat/completions")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model_name,
            "temperature": 0.4,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {"role": "user", "content": prompt},
            ],
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=90)
        resp.raise_for_status()
        data = resp.json()
        return (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""

    # Default: OpenAI Chat Completions
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    model_name = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    client = OpenAI(api_key=api_key)

    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
    )
    return completion.choices[0].message.content or ""


def retrieve_startups(query: str, k: int = 5) -> List[Dict]:
    """Retrieve the most relevant startup documents for a user query."""
    try:
        collection = _get_chroma_collection()
        
        # Check if we're using the Fake (zero) embedding function
        is_fake = hasattr(collection._embedding_function, "__class__") and \
                  "FakeEmbeddingFn" in str(collection._embedding_function.__class__)
        
        res = None
        if is_fake:
            # TRY KEYWORD MATCHES: Extract key terms from query
            terms = [t.strip() for t in query.lower().split() if len(t) > 2]
            best_term = terms[0] if terms else ""
            if best_term:
                # Do a raw text search if semantic search is disabled/fake
                res = collection.get(where_document={"$contains": best_term}, limit=k)
        
        # Fallback to normal query if keyword search failed or not fake
        if not res or not res.get("documents") or len(res["documents"]) == 0:
            res = collection.query(query_texts=[query], n_results=k)

        documents = res.get("documents", [[]])[0] if isinstance(res.get("documents"), list) and isinstance(res["documents"][0], list) else res.get("documents", [])
        metadatas = res.get("metadatas", [[]])[0] if isinstance(res.get("metadatas"), list) and isinstance(res["metadatas"][0], list) else res.get("metadatas", [])

        cases = []
        for doc, meta in zip(documents, metadatas):
            cases.append(
                {
                    "document": doc,
                    "name": meta.get("name"),
                    "homepage_url": meta.get("homepage_url"),
                    "category_list": meta.get("category_list"),
                    "funding_total_usd": meta.get("funding_total_usd"),
                    "status": meta.get("status"),
                }
            )
        return cases
    except Exception:
        # Fallback for offline mode or vector store errors
        return []


STRUCTURED_TEMPLATE = """
You are a senior startup mentor AI.
Your job is to study real startup case studies and then coach a founder with deep, educational advice.

A founder asked the following question about their startup:

Question:
{question}

Based on the prompt, the startup has been classified as being in the {stage}.
Therefore, your advice MUST be customized for this stage. Specifically, focus your strategy and action plan on: {stage_advice}.

Here are example startup case studies from a knowledge base (each block is one startup with metadata and a short analysis):

{cases}

First, think step-by-step (silently) about:
1) what the founder's real underlying business problem is,
2) which ONE startup from the list is the closest match to that problem,
3) why that startup's context and trajectory are relevant,
4) how to translate that into practical guidance for the founder.

Do all your detailed reasoning internally. In your final answer, ONLY output the following EXACT markdown structure with these headings and in this order (no extra sections, no preamble, no system messages):

Understanding the Problem
<2–3 detailed paragraphs explaining what the founder is likely facing, including stage, constraints, and root causes. Use plain language and explicitly name the key business problem(s).>

Relevant Startup Case Study
<Pick the single most relevant startup from the list. Describe its situation: name (if available), industry, location (if available), funding level, status, and any key context from the document that parallels the founder's situation. Be concrete and narrative.>

What That Startup Did
<Explain clearly what that startup actually did to address a similar problem: key decisions, experiments, pivots, go-to-market choices, product moves, or fundraising strategies. Focus on the 2–4 most important moves.>

Why It Worked
<Analyze WHY those moves worked (or failed, if the company shut down): talk about customer behavior, unit economics, timing, market structure, and execution. Make this section analytical and educational, not just descriptive.>

Strategy for the User
<Translate the lessons into a tailored strategy for this specific founder. 2–3 paragraphs that connect the case study back to their context, explicitly mapping “what they did” to “what you should consider doing”, with nuance and trade-offs.>

Action Plan
<A numbered list of exactly 5 highly practical, concrete steps the founder can take next week. Each step should be specific enough that they could put it directly into a task tracker.>
"""


def _format_cases_for_prompt(cases: List[Dict]) -> str:
    chunks: List[str] = []
    for c in cases:
        chunks.append(
            f"- Company: {c.get('name')}\n"
            f"  Industry: {c.get('category_list')}\n"
            f"  Funding: {c.get('funding_total_usd')}\n"
            f"  Status: {c.get('status')}\n"
            f"  Website: {c.get('homepage_url')}\n"
            f"  Document:\n{c.get('document')}\n"
        )
    return "\n".join(chunks)


def _extract_case_insights(document: str) -> List[str]:
    insights: List[str] = []
    for line in (document or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            insights.append(stripped[2:].strip())
    return insights


STAGE_ADVICE_MAP = {
    "Idea stage": "validation advice (e.g., finding a real problem, customer discovery, testing hypotheses)",
    "MVP stage": "user acquisition advice (e.g., finding early adopters, iterating on the product, getting first paying customers)",
    "Early growth": "scaling strategies (e.g., optimizing channels, building a repeatable sales motion, improving retention)",
    "Scaling stage": "advanced scaling and operational strategies (e.g., organizational scaling, market expansion, leadership, raising growth capital)"
}


def classify_startup_stage(question: str) -> str:
    system_prompt = (
        "You are an expert startup classifier. Your only job is to return exactly one "
        "of the following labels based on the user's input: 'Idea stage', 'MVP stage', "
        "'Early growth', 'Scaling stage'. If unsure, return 'Idea stage'. Do not return "
        "any other text or explanations."
    )
    prompt = f"User Input: {question}"
    try:
        category = _call_llm(prompt, system_prompt=system_prompt).strip()
    except Exception:
        return "Idea stage"
        
    valid_categories = ["Idea stage", "MVP stage", "Early growth", "Scaling stage"]
    for valid in valid_categories:
         if valid.lower() in category.lower():
              return valid
    return "Idea stage"


def _generate_local_mentor_response(question: str, cases: List[Dict], stage: str, stage_advice: str) -> str:
    """Generate a dynamic mentor response without external LLM APIs."""
    if not cases:
        return (
            "Understanding the Problem\n"
            f"Your question is: {question}\n"
            f"Your startup is recognized as being in the {stage}, so you should focus on {stage_advice}.\n\n"
            "Relevant Startup Case Study\n"
            "No matching startup case was found in the local knowledge base.\n\n"
            "What That Startup Did\n"
            "When case data is limited, strong founders run fast customer discovery cycles.\n\n"
            "Why It Worked\n"
            "Short learning loops reduce risk and improve decision quality.\n\n"
            "Strategy for the User\n"
            "Use small experiments to validate one assumption at a time.\n\n"
            "Action Plan\n"
            "1. Define one target customer segment.\n"
            "2. Write one measurable hypothesis.\n"
            "3. Run one low-cost experiment this week.\n"
            "4. Review outcomes against a clear success metric.\n"
            "5. Adjust the next experiment based on evidence."
        )

    top = cases[0]
    name = top.get("name") or "Unknown startup"
    industry = top.get("category_list") or "Unknown industry"
    status = top.get("status") or "Unknown status"
    funding = top.get("funding_total_usd") or "Unknown funding"
    website = top.get("homepage_url") or "N/A"
    insights = _extract_case_insights(top.get("document") or "")
    picked = insights[:3] if insights else [
        "Focused on a clear customer problem before scaling.",
        "Aligned growth moves with stage-appropriate execution.",
        "Used evidence from the market to prioritize decisions.",
    ]

    return (
        "Understanding the Problem\n"
        f"From your question, the core challenge appears to be: {question.strip()}. "
        f"Your startup is recognized as being in the {stage}, so you should focus on {stage_advice}. "
        "This usually combines positioning, go-to-market focus, and execution constraints. "
        "The most practical approach is to isolate one bottleneck and solve it with short learning cycles.\n\n"
        "Relevant Startup Case Study\n"
        f"A closely related case from your dataset is {name} ({industry}). "
        f"It is marked as {status} with reported funding of {funding}. "
        f"Reference: {website}.\n\n"
        "What That Startup Did\n"
        f"- {picked[0]}\n"
        f"- {picked[1]}\n"
        f"- {picked[2]}\n\n"
        "Why It Worked\n"
        "These moves work because they force clarity: who the customer is, what value they pay for, "
        "and which channel reliably converts. Teams that sequence decisions this way reduce burn and improve traction quality.\n\n"
        "Strategy for the User\n"
        "Apply the same sequence to your startup: pick one segment, one painful problem, and one channel to test first. "
        "Treat every action as a measurable experiment and tighten your plan every week from real user evidence.\n\n"
        "Action Plan\n"
        "1. Define your primary customer segment in one sentence.\n"
        "2. Identify one critical assumption behind your current strategy.\n"
        "3. Launch one 7-day experiment focused on that assumption.\n"
        "4. Track responses, conversions, and objections in a simple scorecard.\n"
        "5. Update your messaging and roadmap based on the strongest signal."
    )


def generate_mentor_response(question: str, k: int = 5) -> str:
    """Full RAG pipeline: retrieve startups and generate structured advice."""
    stage = "Idea stage"
    if (os.getenv("LLM_PROVIDER") or "openai").lower() != "local":
        stage = classify_startup_stage(question)
        
    stage_advice = STAGE_ADVICE_MAP.get(stage, STAGE_ADVICE_MAP["Idea stage"])
        
    cases = retrieve_startups(question, k=k)
    if (os.getenv("LLM_PROVIDER") or "openai").lower() == "local":
        return _generate_local_mentor_response(question, cases, stage, stage_advice)
        
    cases_text = _format_cases_for_prompt(cases)
    prompt = STRUCTURED_TEMPLATE.format(question=question, cases=cases_text, stage=stage, stage_advice=stage_advice)
    answer = _call_llm(prompt)
    return answer

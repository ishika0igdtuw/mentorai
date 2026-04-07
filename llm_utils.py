import re
import os
import json
import urllib.request
from typing import Optional, Dict
from openai import OpenAI
import requests

def call_llm(prompt: str, system_prompt: Optional[str] = None, image_data: Optional[Dict[str, str]] = None) -> str:
    """Call LLM (OpenAI, Gemini, or Groq) with the given prompt and return text."""
    if system_prompt is None:
        system_prompt = (
            "You are a startup mentor AI. You answer with clear, structured "
            "advice based on example startups and their trajectories."
        )

    provider = (os.getenv("LLM_PROVIDER") or "openai").lower()

    if provider == "local":
        is_hindi = "hindi" in system_prompt.lower() or any(ord(c) > 127 for c in prompt)
        
        # 1. Try to extract stage and case studies from the prompt context
        stage_match = re.search(r"Startup Stage:\s*(.*)", prompt)
        stage = stage_match.group(1).strip() if stage_match else "Idea stage"
        
        # Extract the first company from the case studies block
        company_match = re.search(r"- Company:\s*(.*)\n\s*Industry:\s*(.*)\n\s*Funding:\s*(.*)\n\s*Status:\s*(.*)", prompt)
        company_name = company_match.group(1).strip() if company_match else "a similar startup"
        industry = company_match.group(2).strip() if company_match else "your industry"
        status = company_match.group(4).strip() if company_match else "active"
        
        # Extract a snippet from the "Document" block
        doc_match = re.search(r"Document:\n([\s\S]*?)(?=\n- Company:|\nTask:|$)", prompt)
        doc_text = doc_match.group(1).strip() if doc_match else ""
        insights = [line.strip("- ").strip() for line in doc_text.splitlines() if line.strip().startswith("- ")][:3]
        if not insights:
            insights = ["Focused on customer validation before scaling.", "Iterated based on user feedback.", "Managed resources efficiently."]

        if is_hindi:
            return (
                f"### Understanding the Problem\n"
                f"आपकी स्थिति 'AI startup' और '{stage}' कैटेगरी में आती है। आप मुख्य रूप से अपने मुख्य अनुमानों को मान्य करने और शुरुआती यूज़र्स को खोजने की चुनौती का सामना कर रहे हैं।\n\n"
                f"### Relevant Startup Case Study\n"
                f"हमारे नॉलेज बेस से '{company_name}' ({industry}) एक बेहतरीन उदाहरण है। यह स्टार्टअप '{status}' स्थिति में है और इसने आपके जैसी ही समस्याओं का समाधान किया है।\n\n"
                f"### What That Startup Did\n"
                f"- {insights[0]}\n"
                f"- {insights[1]}\n"
                f"- {insights[2]}\n\n"
                f"### Strategy for the User\n"
                f"'{company_name}' के दृष्टिकोण को अपनाएं। एक छोटे और स्पष्ट यूज़र बेस (niche) पर ध्यान दें। तेज़ी से बदलाव (iteration) करें और हर हफ्ते अपने प्रोडक्ट में सुधार लाएं।\n\n"
                f"### Action Plan\n"
                f"1. अपने पहले 5 संभावित ग्राहकों से बात करें।\n"
                f"2. अपनी समस्या (problem statement) को और सरल बनाएं।\n"
                f"3. एक बुनियादी (MVP) प्रोडक्ट लॉन्च करें।\n"
                f"4. यूज़र फीडबैक को एक स्कोरकार्ड में ट्रैक करें।\n"
                f"5. सबसे मजबूत सिग्नल के आधार पर अगले सप्ताह की योजना बनाएं।"
            )

        return (
            f"### Understanding the Problem\n"
            f"Given your question about an 'AI startup', your challenge at the {stage} is primarily about validating your core value proposition. "
            "You need to bridge the gap between your technical vision and actual user needs.\n\n"
            f"### Relevant Startup Case Study\n"
            f"A closely related case is {company_name}, an entity in the {industry} space. "
            f"This startup reached a status of '{status}' by focusing on solving specific user pain points similar to your current situation.\n\n"
            f"### What That Startup Did\n"
            f"- {insights[0]}\n"
            f"- {insights[1]}\n"
            f"- {insights[2]}\n\n"
            f"### Strategy for the User\n"
            f"Adopt the {company_name} playbook: pick one narrow niche, identify the single most painful problem, and test your solution manually before building complex automation. "
            "Treat every customer interaction as a data point for your next iteration.\n\n"
            f"### Action Plan\n"
            f"1. Talk directly to 5 potential customers this week.\n"
            f"2. Identify the #1 assumption behind your current product.\n"
            f"3. Create a simple landing page or prototype to test that assumption.\n"
            f"4. Record all objections and feedback in a centralized document.\n"
            f"5. Refine your messaging based on what resonates most with users."
        )

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        # Suppress insecure request warnings
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        
        # 1. Discovery Phase: Find which models are actually available for this key
        discovered_model = None
        discovered_version = "v1beta"
        
        for v in ["v1beta", "v1"]:
            discovery_url = f"https://generativelanguage.googleapis.com/{v}/models?key={api_key}"
            try:
                # Try discovery
                d_resp = requests.get(discovery_url, timeout=15, verify=False)
                if d_resp.status_code == 200:
                    d_data = d_resp.json()
                    for m_info in d_data.get("models", []):
                        m_name = m_info.get("name", "") # e.g. "models/gemini-1.5-flash"
                        # Prioritize flash or pro
                        if "gemini" in m_name.lower() and "flash" in m_name.lower():
                            discovered_model = m_name
                            discovered_version = v
                            break
                        if "gemini" in m_name.lower() and "pro" in m_name.lower() and not discovered_model:
                            discovered_model = m_name
                            discovered_version = v
                    if discovered_model: break
            except:
                continue
        
        # Fallback if discovery failed
        final_model = discovered_model if discovered_model else f"models/{model_name}"
        final_version = discovered_version
        
        # 2. Main Call Phase
        main_url = f"https://generativelanguage.googleapis.com/{final_version}/{final_model}:generateContent?key={api_key}"
        
        # Prepare payload
        parts: list = [{"text": f"System Instruction: {system_prompt}\n\nUser Question/Context: {prompt}"}]
        if image_data:
            parts.insert(0, {"inline_data": {"mime_type": image_data["mime_type"], "data": image_data["content"]}})

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.8},
        }

        try:
            resp = requests.post(main_url, json=payload, headers={"Content-Type": "application/json"}, timeout=45, verify=False)
            if resp.status_code == 429:
                import time
                time.sleep(2)
                resp = requests.post(main_url, json=payload, headers={"Content-Type": "application/json"}, timeout=45, verify=False)
            
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except Exception as e:
            raise RuntimeError(f"Gemini Master Discovery failed to reach model {final_model} on {final_version}. Error: {e}")

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set")
        model_name = os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile")
        url = os.getenv("GROQ_API_BASE", "https://api.groq.com/openai/v1/chat/completions")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model_name,
            "temperature": 0.8,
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

    # Default: OpenAI
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    client = OpenAI(api_key=api_key)

    user_content = [{"type": "text", "text": prompt}]
    if image_data:
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{image_data['mime_type']};base64,{image_data['content']}"}
        })

    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {"role": "user", "content": user_content},
        ],
        temperature=0.8,
    )
    return completion.choices[0].message.content or ""

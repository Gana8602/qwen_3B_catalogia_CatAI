import json
import os
import re
import time
import urllib.request
from typing import Any
from urllib.parse import urlparse

import runpod
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
CATALOGIA_API_BASE = os.getenv(
    "CATALOGIA_API_BASE", "https://admin.catalogia-qa.com"
).rstrip("/")
KNOWLEDGE_PATH = os.path.join(os.path.dirname(__file__), "app_knowledge.json")

_CATALOG_CACHE: dict[str, Any] = {
    "ts": 0.0,
    "categories": [],
    "products": [],
    "services": [],
    "category_companies": {},
}
_CACHE_TTL_SECONDS = 300


def load_app_knowledge() -> dict[str, Any]:
    """Loads verified Catalogia app navigation and feature knowledge."""
    if not os.path.exists(KNOWLEDGE_PATH):
        return {"app_name": "Catalogia", "navigation_tabs": [], "features": []}
    with open(KNOWLEDGE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


APP_KNOWLEDGE = load_app_knowledge()


def get_cached_model_path(model_id: str) -> str:
    """Resolves RunPod's pre-cached Hugging Face snapshot path for offline loading."""
    cache_dir = (
        f"/runpod-volume/huggingface-cache/hub/models--{model_id.replace('/', '--')}"
    )
    refs_main = os.path.join(cache_dir, "refs", "main")
    snapshots_dir = os.path.join(cache_dir, "snapshots")

    if os.path.exists(refs_main):
        with open(refs_main, "r", encoding="utf-8") as f:
            commit_hash = f.read().strip()
        candidate = os.path.join(snapshots_dir, commit_hash)
        if os.path.isdir(candidate) and os.path.exists(
            os.path.join(candidate, "model_index.json")
        ):
            return candidate

    if os.path.isdir(snapshots_dir):
        for snap in os.listdir(snapshots_dir):
            candidate = os.path.join(snapshots_dir, snap)
            if os.path.isdir(candidate):
                return candidate

    return model_id


def load_model_and_tokenizer():
    """Loads Qwen model and tokenizer once at startup."""
    model_path = get_cached_model_path(MODEL_ID)
    is_local = model_path != MODEL_ID and os.path.isdir(model_path)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=is_local,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=is_local,
    )
    model.eval()
    return tokenizer, model


if os.getenv("SKIP_MODEL_LOAD") != "1":
    tokenizer, model = load_model_and_tokenizer()
else:
    tokenizer, model = None, None


def normalize_language(raw: Any) -> str:
    """Normalizes language input to 'ar' or 'en'."""
    if not raw:
        return "en"
    val = str(raw).strip().lower()
    if val.startswith("ar") or "arabic" in val or "عرب" in val:
        return "ar"
    return "en"


def _http_get_json(url: str, timeout: int = 10) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "Mozilla/5.0 (Catalogia-CatAI)",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _resolve_media_url(obj: Any) -> str:
    if isinstance(obj, dict):
        raw = obj.get("webp") or obj.get("original") or obj.get("avif") or obj.get("url") or ""
    elif isinstance(obj, str):
        raw = obj
    else:
        raw = ""
    raw = str(raw).strip()
    if not raw or raw == "None":
        return ""
    if raw.startswith(("http://", "https://")):
        return raw
    return f"{CATALOGIA_API_BASE}/{raw.lstrip('/')}"


def _refresh_api_cache() -> None:
    now = time.time()
    if now - _CATALOG_CACHE["ts"] < _CACHE_TTL_SECONDS and _CATALOG_CACHE["products"]:
        return

    try:
        cats_json = _http_get_json(f"{CATALOGIA_API_BASE}/en/api/showCategories")
        cats = cats_json.get("data", [])
        if isinstance(cats, list):
            _CATALOG_CACHE["categories"] = cats
    except Exception:
        pass

    try:
        prods_json = _http_get_json(
            f"{CATALOGIA_API_BASE}/en/api/showProducts?per_page=100"
        )
        prods = prods_json.get("data", {}).get("products", [])
        if isinstance(prods, list):
            _CATALOG_CACHE["products"] = prods
    except Exception:
        pass

    try:
        svcs_json = _http_get_json(
            f"{CATALOGIA_API_BASE}/en/api/showProducts?type=service&per_page=50"
        )
        svcs = svcs_json.get("data", {}).get("products", [])
        if isinstance(svcs, list):
            _CATALOG_CACHE["services"] = svcs
    except Exception:
        pass

    _CATALOG_CACHE["ts"] = now


def _fetch_category_companies(category_id: int) -> list[dict[str, Any]]:
    cached = _CATALOG_CACHE["category_companies"].get(category_id)
    if cached is not None:
        return cached
    try:
        res = _http_get_json(
            f"{CATALOGIA_API_BASE}/en/api/showCategory/{category_id}"
        )
        companies = res.get("data", {}).get("companies", []) or []
        _CATALOG_CACHE["category_companies"][category_id] = companies
        return companies
    except Exception:
        return []


def _extract_search_tokens(message: str) -> list[str]:
    cleaned = re.sub(r"[^\w\s\u0600-\u06FF]", " ", message.lower())
    stop_words = {
        "find", "search", "show", "suggest", "recommend", "give", "me", "please",
        "need", "want", "looking", "for", "the", "a", "an", "in", "of", "any",
        "best", "good", "company", "companies", "shop", "store", "product",
        "products", "service", "services", "price", "cost", "tell", "about",
        "what", "which", "who", "where", "is", "are", "catalogia",
        "how", "to", "use", "does", "work", "can", "i", "my", "do", "you",
        "feature", "features", "button", "page", "screen", "tab", "app",
        "favorite", "favorites", "fav", "replace", "visualize", "regenerate",
        "whatsapp", "request", "order", "view", "open", "tap", "click", "select",
        "with", "from", "on", "at", "and", "or",
        "هل", "كم", "سعر", "ابحث", "عن", "أريد", "اريد", "متوفر", "اقترح", "شركة", "شركات",
        "كيف", "استخدام", "المفضلة", "تبديل", "تغيير",
    }
    return [t for t in cleaned.split() if t not in stop_words and len(t) > 2]


def _token_in_text(token: str, text_lower: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(token)}(?!\w)", text_lower))


def fetch_live_catalog_context(
    message: str, language: str
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Queries live Catalogia APIs (categories, companies, products, services)
    and returns (context_text, matched_companies, matched_products)."""
    tokens = _extract_search_tokens(message)
    msg_lower = message.lower()

    if not tokens:
        return "", [], []

    _refresh_api_cache()

    matched_companies: list[dict[str, Any]] = []
    seen_company_ids: set[int] = set()
    matched_products: list[dict[str, Any]] = []
    seen_product_ids: set[int] = set()

    categories = _CATALOG_CACHE["categories"]
    all_items = _CATALOG_CACHE["products"] + _CATALOG_CACHE["services"]

    # 1. Match categories by title / name_en / name_ar / keyword
    matched_cat_ids: list[tuple[int, str]] = []
    for cat in categories:
        cid = cat.get("id")
        title = str(cat.get("title") or cat.get("name_en") or "").strip()
        name_ar = str(cat.get("name_ar") or "").strip()
        hay = f"{title} {name_ar}".lower()
        if cid and (
            any(_token_in_text(tok, hay) for tok in tokens)
            or (title and title.lower() in msg_lower)
        ):
            matched_cat_ids.append((int(cid), title))

    for cid, cat_title in matched_cat_ids[:3]:
        for comp in _fetch_category_companies(cid):
            comp_id = comp.get("id")
            if comp_id and comp_id not in seen_company_ids:
                seen_company_ids.add(comp_id)
                matched_companies.append(
                    {
                        "id": comp_id,
                        "name": comp.get("name") or comp.get("name_en") or "Company",
                        "logo": _resolve_media_url(comp.get("logo")),
                        "category": cat_title,
                    }
                )

    # 2. Match products & services by keyword in name/company or matched category
    cat_id_set = {cid for cid, _ in matched_cat_ids}
    for item in all_items:
        pid = item.get("id")
        if not pid or pid in seen_product_ids:
            continue
        pname = str(item.get("name") or "")
        comp = item.get("company") or {}
        cname = str(comp.get("name") or "")
        cid = comp.get("id")
        pcat = item.get("category_id")

        hay = f"{pname} {cname}".lower()
        is_match = (pcat in cat_id_set) or any(_token_in_text(tok, hay) for tok in tokens)
        if not is_match:
            continue

        seen_product_ids.add(pid)
        matched_products.append(
            {
                "id": pid,
                "name": pname,
                "price": str(item.get("price") or ""),
                "image": _resolve_media_url(item.get("image") or item.get("main_image")),
                "company_id": cid,
                "company_name": cname,
                "type": str(item.get("type") or "product"),
            }
        )

        if cid and cid not in seen_company_ids:
            seen_company_ids.add(cid)
            matched_companies.append(
                {
                    "id": cid,
                    "name": cname or "Company",
                    "logo": "",
                    "category": matched_cat_ids[0][1] if matched_cat_ids else "",
                }
            )

    company_hints = ("company", "companies", "vendor", "vendors", "shop", "store", "brand", "شركة", "شركات", "متجر", "محل")
    product_hints = ("product", "products", "item", "items", "price", "cost", "buy", "منتج", "منتجات", "سعر", "شراء")
    wants_company_only = (
        any(h in msg_lower for h in company_hints)
        and not any(h in msg_lower for h in product_hints)
        and bool(matched_companies)
    )

    returned_products = [] if wants_company_only else matched_products[:4]

    # Build clean context for the LLM prompt WITHOUT raw image/logo URLs or IDs
    # so the model never prints raw markdown image links in its text reply.
    parts: list[str] = []
    if matched_companies:
        prompt_companies = [
            {
                "name": c["name"],
                "category": c.get("category", ""),
            }
            for c in matched_companies[:6]
        ]
        parts.append(
            "Verified Matching Companies:\n"
            + json.dumps(prompt_companies, ensure_ascii=False)
        )
    if returned_products:
        prompt_products = [
            {
                "name": p["name"],
                "price": f"QAR {p['price']}" if p.get("price") else "Request price",
                "company_name": p.get("company_name", ""),
                "type": p.get("type", "product"),
            }
            for p in returned_products
        ]
        parts.append(
            "Verified Matching Products/Services:\n"
            + json.dumps(prompt_products, ensure_ascii=False)
        )

    return "\n\n".join(parts), matched_companies[:6], returned_products


def match_app_knowledge(message: str, language: str) -> tuple[str, list[str]]:
    """Matches relevant features/screens from app_knowledge.json."""
    msg_lower = message.lower()
    matched_features = []
    matched_paths: list[str] = []

    for feat in APP_KNOWLEDGE.get("features", []):
        keywords = feat.get("keywords", [])
        if any(kw.lower() in msg_lower for kw in keywords):
            matched_features.append(feat)
            for screen in feat.get("screens", []):
                if screen not in matched_paths:
                    matched_paths.append(screen)

    if not matched_features:
        tabs = APP_KNOWLEDGE.get("navigation_tabs", [])
        for tab in tabs:
            scr = tab.get("screen")
            if scr and scr not in matched_paths:
                matched_paths.append(scr)
        lines = [
            f"- {t['screen']}: {t.get('description_' + language, t.get('description_en', ''))}"
            for t in tabs
        ]
        return "App Navigation Tabs:\n" + "\n".join(lines), matched_paths

    sections = []
    step_key = (
        f"steps_{language}"
        if f"steps_{language}" in matched_features[0]
        else "steps_en"
    )
    for feat in matched_features[:3]:
        screens = ", ".join(feat.get("screens", []))
        steps = "\n".join(
            f"  {i + 1}. {s}" for i, s in enumerate(feat.get(step_key, []))
        )
        sections.append(f"Feature ({feat['id']}) [Screens: {screens}]:\n{steps}")

    return "\n\n".join(sections), matched_paths


def build_messages(
    message: str,
    language: str,
    knowledge_context: str,
    live_context: str,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Constructs Qwen chat messages grounded with live Catalogia data."""
    if language == "ar":
        lang_instruction = (
            "Respond naturally in clear, concise Arabic plain text (no markdown syntax like ** or ![]()). "
            "When verified companies or products are provided in Live Catalog Context, "
            "list their names briefly and tell the user they can tap the cards below to open the company or product page. "
            "NEVER output URLs, image links, or logo paths."
        )
    else:
        lang_instruction = (
            "Respond in clear, concise, helpful English plain text (no markdown syntax like ** or ![]()). "
            "When verified companies or products are provided in Live Catalog Context, "
            "name them directly and tell the user to tap any card below to open its page. "
            "Do NOT tell the user to manually search if verified companies/products are already found. "
            "NEVER output raw URLs, image links, markdown images, or logo lines."
        )

    system_prompt = (
        "You are CatAI, the official in-app assistant for Catalogia "
        "(Qatar's home products, furniture, lighting, carpentry, and home services marketplace).\n"
        f"{lang_instruction}\n"
        "Only cite companies, products, screens, and features present in the provided context. "
        "Never invent company names, IDs, or prices.\n\n"
        f"=== App Knowledge ===\n{knowledge_context}"
    )

    if live_context:
        system_prompt += f"\n\n=== Live Catalog Context ===\n{live_context}"

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    if history:
        for turn in history[-8:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": str(content)})

    messages.append({"role": "user", "content": message})
    return messages


def _clean_reply_text(reply: str) -> str:
    """Removes raw markdown image syntax, logo URL lines, and bold markers."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", reply)
    text = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    lines: list[str] = []
    for line in text.splitlines():
        if re.match(r"^\s*[-*]?\s*(logo|image|photo|url)\s*:\s*$", line, re.I):
            continue
        lines.append(line.replace("**", "").rstrip())
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def handler(job: dict[str, Any]) -> dict[str, Any]:
    job_input = job.get("input", {}) or {}
    raw_message = job_input.get("message") or job_input.get("prompt")
    if not raw_message or not str(raw_message).strip():
        return {"error": "'message' (or 'prompt') is required."}

    message = str(raw_message).strip()
    language = normalize_language(job_input.get("language"))
    history = job_input.get("history")
    max_tokens = int(job_input.get("max_tokens", 512))
    temperature = float(job_input.get("temperature", 0.3))

    knowledge_context, matched_paths = match_app_knowledge(message, language)
    live_context, matched_companies, matched_products = fetch_live_catalog_context(
        message, language
    )

    messages = build_messages(
        message=message,
        language=language,
        knowledge_context=knowledge_context,
        live_context=live_context,
        history=history if isinstance(history, list) else None,
    )

    if model is None or tokenizer is None:
        return {"error": "Model is not loaded."}

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
        )

    output_ids = generated_ids[0][inputs["input_ids"].shape[1] :]
    reply = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
    reply = _clean_reply_text(reply)

    return {
        "reply": reply,
        "language": language,
        "matched_paths": matched_paths,
        "companies": matched_companies,
        "products": matched_products,
    }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})

import json
import os
import re
from typing import Any
from urllib.parse import urlparse

import runpod
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
KNOWLEDGE_PATH = os.path.join(os.path.dirname(__file__), "app_knowledge.json")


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
        if os.path.exists(candidate):
            return candidate

    if os.path.exists(snapshots_dir):
        snapshots = os.listdir(snapshots_dir)
        if snapshots:
            return os.path.join(snapshots_dir, snapshots[0])

    return model_id


def load_model_and_tokenizer():
    """Loads Qwen model and tokenizer once at startup."""
    model_path = get_cached_model_path(MODEL_ID)
    local_only = os.path.exists(model_path)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=local_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=local_only,
    )
    model.eval()
    return tokenizer, model


# Skip model download when imported in local unit/smoke tests.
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
        # Include top-level navigation tabs as baseline context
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
    step_key = f"steps_{language}" if f"steps_{language}" in matched_features[0] else "steps_en"
    for feat in matched_features[:3]:
        screens = ", ".join(feat.get("screens", []))
        steps = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(feat.get(step_key, [])))
        sections.append(f"Feature ({feat['id']}) [Screens: {screens}]:\n{steps}")

    return "\n\n".join(sections), matched_paths


def _get_db_connection():
    """Creates a read-only PostgreSQL or MySQL connection if env vars are configured."""
    db_url = os.getenv("DATABASE_URL", "").strip()
    driver = os.getenv("DB_DRIVER", "").strip().lower()

    if db_url:
        parsed = urlparse(db_url)
        scheme = parsed.scheme.lower()
        if "postgres" in scheme:
            import psycopg2

            sslmode = os.getenv("DB_SSLMODE", "prefer")
            conn = psycopg2.connect(
                db_url,
                connect_timeout=5,
                sslmode=sslmode,
                options="-c default_transaction_read_only=on -c statement_timeout=4000",
            )
            return "postgres", conn
        if "mysql" in scheme:
            import pymysql

            conn = pymysql.connect(
                host=parsed.hostname,
                port=parsed.port or 3306,
                user=parsed.username,
                password=parsed.password,
                database=parsed.path.lstrip("/"),
                connect_timeout=5,
                read_timeout=5,
                cursorclass=pymysql.cursors.DictCursor,
            )
            return "mysql", conn
    # DB_CONNECTION=mysql
    # DB_HOST=localhost
    # DB_PORT=3306
    # DB_DATABASE=awuzxute_dev
    # DB_USERNAME=awuzxute_dev
    # DB_PASSWORD="1we3wq!WE#WQ"
    host = os.getenv("DB_HOST", "192.254.224.172").strip()
    name = os.getenv("DB_NAME", "awuzxute_dev").strip()
    user = os.getenv("DB_USER", "awuzxute_dev").strip()
    password = os.getenv("DB_PASSWORD", "1we3wq!WE#WQ")
    if not (host and name and user):
        return None, None

    if driver in ("postgres", "postgresql", "pg"):
        import psycopg2

        port = int(os.getenv("DB_PORT", "5432"))
        sslmode = os.getenv("DB_SSLMODE", "prefer")
        conn = psycopg2.connect(
            host=host,
            port=port,
            dbname=name,
            user=user,
            password=password,
            connect_timeout=5,
            sslmode=sslmode,
            options="-c default_transaction_read_only=on -c statement_timeout=4000",
        )
        return "postgres", conn

    # Default to MySQL when DB_HOST is set without postgres driver
    import pymysql

    port = int(os.getenv("DB_PORT", "3306"))
    conn = pymysql.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        database=name,
        connect_timeout=5,
        read_timeout=5,
        cursorclass=pymysql.cursors.DictCursor,
    )
    return "mysql", conn


def _run_readonly_select(sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Executes a strictly read-only SELECT query with row limit enforcement."""
    normalized = sql.strip().upper()
    if not normalized.startswith("SELECT"):
        raise ValueError("Only SELECT queries are permitted.")

    db_type, conn = _get_db_connection()
    if not conn:
        return []

    try:
        if db_type == "postgres":
            import psycopg2.extras

            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql, params)
                return [dict(row) for row in cur.fetchmany(5)]
        else:
            with conn.cursor() as cur:
                cur.execute("SET SESSION TRANSACTION READ ONLY")
                cur.execute(sql, params)
                return [dict(row) for row in cur.fetchmany(5)]
    finally:
        conn.close()


def _extract_search_terms(message: str) -> str:
    """Extracts a clean keyword term for LIKE queries."""
    cleaned = re.sub(r"[^\w\s\u0600-\u06FF]", " ", message)
    stop_words = {
        "find", "search", "show", "price", "cost", "stock", "available",
        "book", "need", "want", "looking", "for", "the", "a", "an", "in",
        "هل", "كم", "سعر", "ابحث", "عن", "أريد", "اريد", "متوفر",
    }
    tokens = [t for t in cleaned.split() if t.lower() not in stop_words and len(t) > 1]
    return tokens[0] if tokens else ""


def fetch_db_context(message: str, user_id: Any = None) -> str:
    """Queries live catalog/service/order context if DB is configured and reachable."""
    msg_lower = message.lower()
    results: list[str] = []

    try:
        term = _extract_search_terms(message)
        like_term = f"%{term}%" if term else "%"

        # 1. Product / service search intent
        if any(
            kw in msg_lower
            for kw in (
                "product", "price", "stock", "buy", "service", "painting",
                "decoration", "plumbing", "منتج", "سعر", "متوفر", "خدمة",
                "دهان", "ديكور", "سباكة",
            )
        ):
            rows = _run_readonly_select(
                "SELECT id, name_en, name_ar, price, type "
                "FROM products "
                "WHERE name_en LIKE %s OR name_ar LIKE %s "
                "LIMIT 5",
                (like_term, like_term),
            )
            if rows:
                results.append(f"Matching Catalog Items:\n{json.dumps(rows, default=str, ensure_ascii=False)}")

        # 2. User-scoped order/booking lookup when user_id is provided
        if user_id is not None and any(
            kw in msg_lower
            for kw in ("order", "booking", "status", "track", "طلب", "حجز", "حالة")
        ):
            rows = _run_readonly_select(
                "SELECT id, status, total, created_at "
                "FROM orders "
                "WHERE user_id = %s "
                "ORDER BY created_at DESC "
                "LIMIT 5",
                (user_id,),
            )
            if rows:
                results.append(f"Recent User Orders:\n{json.dumps(rows, default=str, ensure_ascii=False)}")
    except Exception:
        # Gracefully degrade to app_knowledge.json if DB is unset, unreachable, or schema differs
        return ""

    return "\n\n".join(results)


def build_messages(
    message: str,
    language: str,
    knowledge_context: str,
    db_context: str,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Constructs Qwen chat messages with bilingual instructions and grounded context."""
    if language == "ar":
        lang_instruction = (
            "Respond naturally in clear, helpful Arabic. "
            "Use Arabic for explanations and UI actions, while keeping exact screen/class names "
            "(such as ProfileScreen, SettingsPage, FavoriteScreen, ProductViewPage) clear so users can locate them."
        )
    else:
        lang_instruction = (
            "Respond in clear, concise, helpful English, referencing exact screen names and navigation steps."
        )

    system_prompt = (
        "You are CatAI, the official in-app assistant for Catalogia "
        "(an e-commerce app for products and home services such as painting, decoration, and plumbing).\n"
        f"{lang_instruction}\n"
        "Only cite screens, menus, and features present in the provided App Knowledge or Database Context. "
        "Do not invent routes or features that are not provided.\n\n"
        f"=== App Knowledge ===\n{knowledge_context}"
    )

    if db_context:
        system_prompt += f"\n\n=== Live Database Context ===\n{db_context}"

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    if history:
        for turn in history[-8:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": str(content)})

    messages.append({"role": "user", "content": message})
    return messages


def handler(job: dict[str, Any]) -> dict[str, Any]:
    job_input = job.get("input", {}) or {}
    raw_message = job_input.get("message") or job_input.get("prompt")
    if not raw_message or not str(raw_message).strip():
        return {"error": "'message' (or 'prompt') is required."}

    message = str(raw_message).strip()
    language = normalize_language(job_input.get("language"))
    user_id = job_input.get("user_id")
    history = job_input.get("history")
    max_tokens = int(job_input.get("max_tokens", 512))
    temperature = float(job_input.get("temperature", 0.3))

    knowledge_context, matched_paths = match_app_knowledge(message, language)
    db_context = fetch_db_context(message, user_id=user_id)
    messages = build_messages(
        message=message,
        language=language,
        knowledge_context=knowledge_context,
        db_context=db_context,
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

    return {
        "reply": reply,
        "language": language,
        "matched_paths": matched_paths,
    }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})

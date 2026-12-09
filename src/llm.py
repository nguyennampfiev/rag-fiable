"""Appel unique à l'API Mistral, avec coût, latence et cache.

Pourquoi un module à part :
  - CHAQUE appel enregistre tokens, coût ($) et latence -> le tableau des coûts
    vient de mesures, pas d'estimations (logs/llm_calls.jsonl) ;
  - cache disque : relancer une éval identique ne coûte rien et redonne
    exactement les mêmes réponses (reproductibilité) ;
  - les modèles « à raisonnement » (Large 4) renvoient des blocs thinking + text :
    on ne garde que le text, mais on paie les tokens de réflexion (comptés).
"""
import hashlib
import json
import os
import time

import requests

from config import ROOT

API = "https://api.mistral.ai/v1/chat/completions"

# Prix officiels Standard, USD par million de tokens (docs.mistral.ai/inference/pricing, relevé le 9/12/2026).
PRICES_USD_PER_M = {
    "mistral-small-2603": (0.15, 0.60),   # Mistral Small 4
    "mistral-large-4-0": (0.70, 2.10),    # Mistral Large 4 (raisonnement, tokens de réflexion facturés en sortie)
}

# Garde-fou budgétaire : on refuse tout nouvel appel au-delà de ce total (USD, tous appels loggés).
# Sous le plafond de 10 €/mois de la clé Mistral, avec une marge.
BUDGET_USD = float(os.getenv("LLM_BUDGET_USD", "8"))

CACHE = ROOT / "data" / "llm_cache.jsonl"
LOG = ROOT / "logs" / "llm_calls.jsonl"
_cache: dict | None = None


def _load_cache() -> dict:
    global _cache
    if _cache is None:
        _cache = {}
        if CACHE.exists():
            for line in open(CACHE, encoding="utf-8"):
                r = json.loads(line)
                _cache[r["key"]] = r["resp"]
    return _cache


def total_spent_usd() -> float:
    if not LOG.exists():
        return 0.0
    return sum(json.loads(l)["cost_usd"] for l in open(LOG, encoding="utf-8"))


def cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    pin, pout = PRICES_USD_PER_M[model]
    return (tokens_in * pin + tokens_out * pout) / 1e6


def chat(messages: list[dict], model: str, *, temperature: float = 0.0, max_tokens: int = 800,
         json_mode: bool = False, reasoning_effort: str | None = None, tag: str = "",
         use_cache: bool = True) -> dict:
    """Renvoie {text, tokens_in, tokens_out, cost_usd, latency_ms, cached}."""
    body = {"model": model, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, "random_seed": 42}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    key = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    cache = _load_cache()
    if use_cache and key in cache:
        return {**cache[key], "cached": True}

    spent = total_spent_usd()
    if spent >= BUDGET_USD:
        raise RuntimeError(f"Budget LLM atteint : {spent:.2f} $ >= {BUDGET_USD} $ (LLM_BUDGET_USD)")

    headers = {"Authorization": f"Bearer {os.environ['MISTRAL_API_KEY']}"}
    for attempt in range(6):
        t0 = time.time()
        r = requests.post(API, json=body, headers=headers, timeout=180)
        latency = (time.time() - t0) * 1000
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt)   # backoff exponentiel (limites de débit)
            continue
        r.raise_for_status()
        break
    else:
        raise RuntimeError(f"Mistral indisponible après 6 essais : {r.status_code} {r.text[:200]}")

    d = r.json()
    content = d["choices"][0]["message"]["content"]
    if isinstance(content, list):   # modèle à raisonnement : [thinking, text]
        content = "".join(b.get("text", "") for b in content if b.get("type") == "text")
    u = d["usage"]
    resp = dict(text=content.strip(), tokens_in=u["prompt_tokens"], tokens_out=u["completion_tokens"],
                cost_usd=cost_usd(model, u["prompt_tokens"], u["completion_tokens"]),
                latency_ms=round(latency), model=model,
                finish_reason=d["choices"][0].get("finish_reason"))

    cache[key] = resp
    CACHE.parent.mkdir(exist_ok=True)
    LOG.parent.mkdir(exist_ok=True)
    with open(CACHE, "a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "resp": resp}, ensure_ascii=False) + "\n")
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.time(), "tag": tag, **resp}, ensure_ascii=False) + "\n")
    return {**resp, "cached": False}


def chat_json(messages, model, **kw) -> tuple[dict, dict]:
    """Comme chat() mais parse la sortie JSON. Renvoie (objet, méta)."""
    resp = chat(messages, model, json_mode=True, **kw)
    if resp["finish_reason"] == "length":
        # Piège des modèles à raisonnement : tout le budget passe en « réflexion », texte vide.
        raise RuntimeError(f"{model} : max_tokens atteint avant la réponse ({resp['tokens_out']} tokens) — augmenter max_tokens")
    txt = resp["text"]
    if txt.startswith("```"):
        txt = txt.strip("`").removeprefix("json").strip()
    return json.loads(txt), resp

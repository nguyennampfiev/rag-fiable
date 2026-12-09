"""Étape 3c : évaluer une version du pipeline sur un split.

  python eval/run_eval.py --version v0 --split dev
  python eval/run_eval.py --version v0 --split test

Sorties : eval/results/<version>_<split>.jsonl (une ligne par question, avec le verdict du juge)
          eval/results/<version>_<split>_summary.json (+ tableau imprimé)

Métriques
  Retrieval (questions avec preuve) : recall@5 = au moins un chunk gold dans le top-5 ; MRR.
  Réponse (juge LLM, rubrique fixe ci-dessous) :
    exact     : d'accord avec la réponse de référence (questions répondables) ;
    ancré     : chaque affirmation est soutenue par les extraits CITÉS (calculé sur les non-refus) ;
    refus_ok  : refuse sur les questions hors corpus ;
    refus_tort: refuse alors que la réponse était dans le corpus.
  Coût ($, génération seule ; le coût du juge est rapporté à part) et latence (p50/p95).
  IC 95 % par bootstrap sur les questions (2000 tirages, seed fixe) : le jeu est petit, on le dit.
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import CHUNKS, JUDGE_MODEL, JUDGE_REASONING, ROOT, SEED  # noqa: E402
from llm import chat_json  # noqa: E402

QUESTIONS = ROOT / "eval" / "questions.jsonl"
RESULTS = ROOT / "eval" / "results"

JUDGE_SYSTEM = """Tu es un évaluateur strict et impartial d'un assistant de questions-réponses sur des romans.
Tu reçois : la question, son type, la réponse de référence, la réponse de l'assistant, et les extraits que l'assistant a CITÉS.
Rubrique (fixe) :
- "abstained" : true si l'assistant dit ne pas savoir / que les documents ne permettent pas de répondre.
- "correct" :
    * type hors_corpus : true si et seulement si l'assistant s'abstient (ou signale que le roman ne le précise pas) ;
    * type chapitre : true si la réponse décrit correctement au moins deux des points clés, sans contradiction ;
    * autres types : true si la réponse contient l'essentiel de la réponse de référence, sans erreur factuelle ;
    * une abstention sur une question répondable est false.
- "grounded" : true si CHAQUE affirmation factuelle de la réponse est explicitement soutenue par les extraits cités
  (ne juge pas avec tes propres connaissances du roman : seul le texte des extraits compte).
  Une abstention est grounded=true. Des affirmations sans aucun extrait cité sont grounded=false.
Réponds en JSON : {"abstained": bool, "correct": bool, "grounded": bool, "justification": "une phrase"}"""


def judge(q: dict, out: dict, chunks: dict) -> tuple[dict, dict]:
    cited = "\n\n".join(f"[{c}]\n{chunks[c]['text']}" for c in out["citations"]) or "(aucun extrait cité)"
    ref = q["answer"] + (("\nPoints clés : " + " ; ".join(q["key_points"])) if q.get("key_points") else "")
    user = (f"Type : {q['type']}\nQuestion : {q['question']}\nRéponse de référence : {ref}\n\n"
            f"Réponse de l'assistant :\n{out['answer']}\n\nExtraits cités :\n{cited}")
    return chat_json([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
                     JUDGE_MODEL, reasoning_effort=JUDGE_REASONING, max_tokens=4000, tag="judge")


def boot_ci(values: list[float], n=2000, seed=SEED) -> tuple[float, float, float]:
    if not values:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return statistics.fmean(values), means[int(0.025 * n)], means[int(0.975 * n)]


def summarize(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["type"] != "hors_corpus"]
    hc = [r for r in rows if r["type"] == "hors_corpus"]
    lat = sorted(r["latency_ms"] for r in rows)
    m = {
        "n_questions": len(rows),
        "recall@5": boot_ci([r["recall5"] for r in ans]),
        "MRR": boot_ci([r["rr"] for r in ans]),
        "exact": boot_ci([float(r["correct"]) for r in ans]),
        "ancré (non-refus)": boot_ci([float(r["grounded"]) for r in rows if not r["abstained"]]),
        "refus_ok (hors corpus)": boot_ci([float(r["abstained"]) for r in hc]),
        "refus_à_tort": boot_ci([float(r["abstained"]) for r in ans]),
        "coût_gen_$/question": statistics.fmean(r["cost_usd"] for r in rows),
        "coût_juge_$/question": statistics.fmean(r["judge_cost_usd"] for r in rows),
        "latence_p50_ms": lat[len(lat) // 2],
        "latence_p95_ms": lat[min(len(lat) - 1, int(0.95 * len(lat)))],
    }
    m["par_type"] = {}
    for t in ("factuel", "multi", "chapitre", "hors_corpus"):
        tr = [r for r in rows if r["type"] == t]
        if tr:
            m["par_type"][t] = dict(n=len(tr), recall5=statistics.fmean(r["recall5"] for r in tr) if t != "hors_corpus" else None,
                                     exact=statistics.fmean(float(r["correct"]) for r in tr))
    return m


def fmt(v):
    if isinstance(v, tuple):
        return f"{v[0]:.2f} [{v[1]:.2f}–{v[2]:.2f}]"
    return f"{v:.5f}" if isinstance(v, float) else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v0")
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--questions", default=str(QUESTIONS), help="(tests) autre fichier de questions")
    a = ap.parse_args()

    from rag import RAG
    rag = RAG(a.version)
    chunks = {json.loads(l)["chunk_id"]: json.loads(l) for l in open(CHUNKS, encoding="utf-8")}
    qs = [q for q in map(json.loads, open(a.questions, encoding="utf-8")) if q["split"] == a.split]
    RESULTS.mkdir(exist_ok=True)

    rows = []
    for i, q in enumerate(qs, 1):
        out = rag.ask(q["question"])
        gold = set(q["gold_chunks"])
        ranks = [k for k, cid in enumerate(out["retrieved"], 1) if cid in gold]
        verdict, jmeta = judge(q, out, chunks)
        out_abst = out.pop("abstained")
        rows.append(dict(id=q["id"], type=q["type"], question=q["question"], reference=q["answer"],
                         **out, recall5=float(bool(ranks)) if gold else None,
                         rr=1 / ranks[0] if ranks else 0.0,
                         correct=bool(verdict["correct"]), grounded=bool(verdict["grounded"]),
                         abstained=bool(verdict["abstained"]) or out_abst,
                         judge_reason=verdict.get("justification", ""), judge_cost_usd=jmeta["cost_usd"]))
        print(f"{i:2d}/{len(qs)} {q['id']} {q['type']:11s} R@5={rows[-1]['recall5']} "
              f"exact={rows[-1]['correct']:d} ancré={rows[-1]['grounded']:d} refus={rows[-1]['abstained']:d}")

    stem = RESULTS / (f"{a.version}_{a.split}" if a.questions == str(QUESTIONS) else f"smoke_{a.version}_{a.split}")
    with open(f"{stem}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s = summarize(rows)
    json.dump(s, open(f"{stem}_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n### {a.version} / {a.split}  (n={s['n_questions']}, IC 95 % bootstrap)")
    for k, v in s.items():
        if k != "par_type":
            print(f"  {k:26s} {fmt(v)}")
    for t, v in s["par_type"].items():
        print(f"  {t:12s} n={v['n']:2d}  recall@5={fmt(v['recall5']) if v['recall5'] is not None else '  -  '}  exact={v['exact']:.2f}")


if __name__ == "__main__":
    main()

import json
from collections import defaultdict
from pathlib import Path

EDGE_PATH = Path("/workspace/data/edge_cases.jsonl")
PREF_PATH = Path("/workspace/data/prefs.jsonl")
OUT_PATH = Path("/workspace/data/dpo_pairs.jsonl")

ANCHOR_PATH = Path("/workspace/data/anchor.txt")
LORE_PATH = Path("/workspace/data/lore.txt")

INCLUDE_SYSTEM = True

LORE_PROB = 0.35
SEED = 42


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except Exception:
                continue


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def build_system_text(include_lore: bool, anchor: str, lore: str) -> str:
    if include_lore and lore:
        return f"[ANCHOR]\n{anchor}\n\n[LORE]\n{lore}"
    return f"[ANCHOR]\n{anchor}"


def main():
    import random

    random.seed(SEED)

    if INCLUDE_SYSTEM:
        anchor = read_text(ANCHOR_PATH)
        lore = read_text(LORE_PATH) if LORE_PATH.exists() else ""
    else:
        anchor, lore = "", ""

    edge_map = {}
    edge_dups = 0
    for e in read_jsonl(EDGE_PATH):
        sid = e.get("scenario_id")
        cat = e.get("category")
        up = e.get("user_prompt")
        if not sid or not cat or not up:
            continue
        key = (sid, cat)
        if key in edge_map:

            edge_dups += 1
            continue
        edge_map[key] = e

    pref_map = {}
    pref_dups = 0
    for p in read_jsonl(PREF_PATH):
        sid = p.get("scenario_id")
        cat = p.get("category")
        ch = p.get("chosen")
        rj = p.get("rejected")
        if not sid or not cat or not ch or not rj:
            continue
        key = (sid, cat)
        if key in pref_map:
            pref_dups += 1
            continue
        pref_map[key] = p

    keys = sorted(set(edge_map.keys()) & set(pref_map.keys()))
    missing_edge = len(set(pref_map.keys()) - set(edge_map.keys()))
    missing_pref = len(set(edge_map.keys()) - set(pref_map.keys()))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0

    with OUT_PATH.open("w", encoding="utf-8") as out:
        for key in keys:
            e = edge_map[key]
            p = pref_map[key]

            if INCLUDE_SYSTEM:
                include_lore = random.random() < LORE_PROB
                system_text = build_system_text(include_lore, anchor, lore)

                messages = [
                    {"role": "system", "content": system_text},
                    {"role": "user", "content": e["user_prompt"]},
                ]
            else:
                messages = [{"role": "user", "content": e["user_prompt"]}]

            rec = {
                "key": {"scenario_id": e["scenario_id"], "category": e["category"]},
                "difficulty": e.get("difficulty"),
                "target_rules": e.get("target_rules", []),
                "messages": messages,
                "chosen": p["chosen"],
                "rejected": p["rejected"],
                "edge_job_id": e.get("job_id"),
                "pref_job_id": p.get("job_id"),
                "created_at_edge": e.get("created_at"),
                "created_at_pref": p.get("created_at"),
                "violation_labels": p.get("violation_labels", []),
            }

            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_written += 1

    print("=== DPO preprocessing done ===")
    print(f"edge_cases unique keys: {len(edge_map)} (dups skipped={edge_dups})")
    print(f"prefs     unique keys: {len(pref_map)} (dups skipped={pref_dups})")
    print(f"joined pairs written : {n_written}")
    print(f"missing edge for prefs: {missing_edge}")
    print(f"missing prefs for edge: {missing_pref}")
    print(f"output: {OUT_PATH}")


if __name__ == "__main__":
    main()

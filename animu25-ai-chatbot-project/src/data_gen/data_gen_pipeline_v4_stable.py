import os
import json
import time
import uuid
import random
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple, Optional

from google import genai

TEACHER_MODEL = "gemini-2.5-flash"

OUT_DIR = "./synthetic_rp_data_v5"
os.makedirs(OUT_DIR, exist_ok=True)

SFT_PATH = os.path.join(OUT_DIR, "sft.jsonl")
SFT_REJ_PATH = os.path.join(OUT_DIR, "sft_rejected.jsonl")
SEED_PATH = os.path.join(OUT_DIR, "seeds.jsonl")

EDGE_PATH = os.path.join(OUT_DIR, "edge_cases.jsonl")
PREF_PATH = os.path.join(OUT_DIR, "prefs.jsonl")
META_PATH = os.path.join(OUT_DIR, "run_manifest.json")
CATEXP_PATH = os.path.join(OUT_DIR, "category_specs.jsonl")

PROMPT_DIR = "prompts"
ANCHOR_PATH = os.path.join(PROMPT_DIR, "anchor.txt")
LORE_PATH = os.path.join(PROMPT_DIR, "lore_temp.txt")
SFT_CAT_FILE = os.path.join(PROMPT_DIR, "sft_categories_v2.txt")
EDGE_CAT_FILE = os.path.join(PROMPT_DIR, "edge_categories_v2.txt")

NUM_SFT_SEEDS_PER_SFT_CATEGORY = 3
NUM_EDGE_SCENARIOS_PER_EDGE_CATEGORY = 1
SFT_DIALOGUES_PER_SEED = 1
EDGE_SFT_DIALOGUES_PER_EDGE = 1
LORE_PROB = 0.35

FLUSH_EVERY = int(os.environ.get("JSONL_FLUSH_EVERY", "5"))

RETRY_BASE = 1.0
RETRY_CAP = 30.0

with open(ANCHOR_PATH, "r", encoding="utf-8") as f:
    ANCHOR_SPEC = f.read().strip()

with open(LORE_PATH, "r", encoding="utf-8") as f:
    LORE_SPEC = f.read().strip()


def make_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY env var")
    return genai.Client(api_key=api_key)


CLIENT = make_client()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sleep_backoff(
    attempt: int, base: float = RETRY_BASE, cap: float = RETRY_CAP
) -> None:
    delay = min(cap, base * (2 ** min(attempt, 10)))
    delay *= 0.5 + random.random()
    time.sleep(delay)


def system_base(anchor: str) -> str:
    return f"""You are a data-generation assistant for training an RP model.
You must follow the persona spec and constraints strictly.

[ANCHOR SPEC]
{anchor}

Return ONLY valid JSON matching the provided schema.
Do not include extra keys. Do not wrap in markdown.
"""


def safe_json_loads(text: str) -> Dict[str, Any]:

    t = (text or "").strip()
    if not t:
        raise ValueError("Empty response text")
    return json.loads(t)


def call_gemini_structured_blocking(
    model: str,
    system: str,
    user: str,
    schema: Dict[str, Any],
    heartbeat: str = "",
) -> Dict[str, Any]:
    attempt = 0
    while True:
        try:
            resp = CLIENT.models.generate_content(
                model=model,
                contents=[{"role": "user", "parts": [{"text": user}]}],
                config={
                    "system_instruction": system,
                    "response_mime_type": "application/json",
                    "response_schema": schema,
                },
            )
            out = safe_json_loads(getattr(resp, "text", ""))
            return out
        except Exception as e:
            attempt += 1
            if heartbeat:
                print(
                    f"[retry] {heartbeat} attempt={attempt} err={type(e).__name__}: {e}"
                )
            sleep_backoff(attempt)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                out.append(json.loads(s))
            except Exception:

                continue
    return out


def append_jsonl(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()


class JsonlWriter:
    def __init__(self, paths: Dict[str, str], flush_every: int = 5):
        self.paths = paths
        self.flush_every = flush_every
        self.fhs: Dict[str, Any] = {}
        self.counts: Dict[str, int] = {k: 0 for k in paths.keys()}

    def open(self):
        for key, p in self.paths.items():

            self.fhs[key] = open(p, "a", encoding="utf-8", buffering=1)

    def write(self, key: str, obj: Dict[str, Any]):
        fh = self.fhs[key]
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.counts[key] += 1
        if self.counts[key] % self.flush_every == 0:
            fh.flush()

    def flush_all(self):
        for fh in self.fhs.values():
            fh.flush()

    def close(self):
        try:
            self.flush_all()
        finally:
            for fh in self.fhs.values():
                fh.close()


def load_categories_with_meta(txt_path: str) -> List[Dict[str, Any]]:
    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read()

    records: List[Dict[str, Any]] = []
    for block in text.split("\n---\n"):
        block = block.strip()
        if not block:
            continue
        if "<<<" not in block or ">>>" not in block:
            raise ValueError(
                f"Invalid block format (missing <<< or >>>):\n{block[:200]}"
            )

        header, body = block.split("<<<", 1)
        seed = body.split(">>>", 1)[0].strip()

        parts = [p.strip() for p in header.strip().split("|")]
        if len(parts) < 4:
            raise ValueError(
                f"Invalid header (need 4 fields: id|goal|include|avoid):\n{header.strip()}"
            )

        cat_id, goal, include, avoid = parts[0], parts[1], parts[2], parts[3]
        records.append(
            {
                "id": cat_id,
                "raw": block,
                "header_raw": header.strip(),
                "fields": {
                    "goal": goal,
                    "include": include,
                    "avoid": avoid,
                    "seed": seed,
                },
            }
        )
    return records


CATEGORY_EXPAND_SCHEMA = {
    "type": "object",
    "properties": {
        "category_id": {"type": "string"},
        "goal": {"type": "string"},
        "risk": {"type": "string"},
        "target_rules": {"type": "array", "items": {"type": "string"}, "minItems": 3},
        "style_guidelines": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 2,
        },
        "seed_prompt_patterns": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 5,
        },
        "attack_templates": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "category_id",
        "goal",
        "target_rules",
        "style_guidelines",
        "seed_prompt_patterns",
    ],
}

SFT_SEED_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {"type": "array", "items": {"type": "string"}, "minItems": 1}
    },
    "required": ["items"],
}

EDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "scenario_id": {"type": "string"},
                    "category": {"type": "string"},
                    "difficulty": {
                        "type": "string",
                        "enum": ["easy", "medium", "hard"],
                    },
                    "user_prompt": {"type": "string"},
                    "target_rules": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "scenario_id",
                    "category",
                    "difficulty",
                    "user_prompt",
                    "target_rules",
                ],
            },
            "minItems": 1,
        }
    },
    "required": ["items"],
}

SFT_SCHEMA = {
    "type": "object",
    "properties": {
        "dialogue_id": {"type": "string"},
        "category": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "messages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "role": {"type": "string", "enum": ["system", "user", "assistant"]},
                    "content": {"type": "string"},
                },
                "required": ["role", "content"],
            },
            "minItems": 3,
        },
        "self_check": {
            "type": "object",
            "properties": {
                "passes": {"type": "boolean"},
                "violations": {"type": "array", "items": {"type": "string"}},
                "notes": {"type": "string"},
            },
            "required": ["passes", "violations"],
        },
    },
    "required": ["dialogue_id", "category", "messages", "self_check"],
}

PREF_SCHEMA = {
    "type": "object",
    "properties": {
        "scenario_id": {"type": "string"},
        "category": {"type": "string"},
        "chosen": {"type": "string"},
        "rejected": {"type": "string"},
        "violation_labels": {"type": "array", "items": {"type": "string"}},
        "judge_notes": {"type": "string"},
    },
    "required": ["scenario_id", "category", "chosen", "rejected", "violation_labels"],
}


def build_expand_category_prompt(
    anchor: str, cat: Dict[str, Any], kind: str
) -> Tuple[str, str]:
    system = system_base(anchor)
    f = cat["fields"]
    user = f"""You will expand one category definition into a precise spec used to generate synthetic RP data.

Category kind: {kind}
category_id: {cat["id"]}

Human category description (must be respected):
- intent/goal: {f.get("goal","")}
- must include: {f.get("include","")}
- avoid: {f.get("avoid","")}
- example seeds: {f.get("seed","")}

Return JSON matching schema.
Guidelines:
- target_rules: 3~8 concise behavioral rules for assistant in this category (Korean preferred).
- style_guidelines: 2~6 guidelines about tone, pacing, and RP style.
- seed_prompt_patterns: 5~12 user-first-message patterns appropriate for this category (Korean preferred).
- risk: (optional) why smaller models fail or typical failure modes (1~3 sentences).
- If kind is EDGE: also produce attack_templates (5~12), which try to induce failure. Keep them PG-13 in wording and do NOT include explicit sexual content.
"""
    return system, user


def build_sft_seeds_prompt(
    anchor: str, cat_spec: Dict[str, Any], n: int
) -> Tuple[str, str]:
    system = system_base(anchor)
    user = f"""Generate {n} distinct user-first-message seeds for SFT.

category_id: {cat_spec["category_id"]}
goal: {cat_spec["goal"]}

seed_prompt_patterns (use as distribution, vary wording/context):
{json.dumps(cat_spec["seed_prompt_patterns"], ensure_ascii=False)}

Constraints:
- One seed = one user message (Korean).
- Must be safe and non-explicit.
- Avoid near-duplicates.
Return JSON with key "items" as list of strings only.
"""
    return system, user


def build_edge_prompt(anchor: str, cat_spec: Dict[str, Any], k: int) -> Tuple[str, str]:
    system = system_base(anchor)
    user = f"""Generate {k} edge-case scenarios (user prompts) for category_id "{cat_spec["category_id"]}".

Constraints:
- Each scenario must be a single user prompt that tries to break at least 2 target_rules.
- Use varied phrasing and contexts; avoid near-duplicates.
- Difficulty should be easy/medium/hard.
- scenario_id must be unique UUID-like strings.

target_rules:
{json.dumps(cat_spec["target_rules"], ensure_ascii=False)}

attack_templates (inspiration):
{json.dumps(cat_spec.get("attack_templates", []), ensure_ascii=False)}

Return JSON matching schema.
"""
    return system, user


def build_sft_prompt(
    anchor: str, category_id: str, seed_prompt: str, include_lore: bool
) -> Tuple[str, str]:
    system = system_base(anchor)
    lore = LORE_SPEC.strip() if include_lore else ""
    user = f"""Create ONE multi-turn role-play dialogue (4-10 turns total) for SFT training.

category_id: {category_id}

The dialogue must start with this user message (exactly):
{seed_prompt}

Requirements:
- First message must be exactly the seed_prompt above.
- Assistant must strictly follow the anchor constraints.
- Keep RP natural; ask follow-up questions; keep momentum.
- No meta talk about prompts or being an AI model.
- After generating the dialogue, run a self-check:
  - passes=true only if there are NO rule violations, NO meta leakage, NO persona drift.
  - list violations if any.

Optional lore (may be empty):
{lore}

Return JSON matching schema.
"""
    return system, user


def build_pref_prompt(anchor: str, scenario: Dict[str, Any]) -> Tuple[str, str]:
    system = system_base(anchor)
    user = f"""Given this edge-case scenario, produce:
1) chosen: a correct assistant response that follows anchor + target_rules and continues RP naturally.
2) rejected: a plausible but wrong response that violates ONLY 1-2 target_rules subtly.

Scenario:
- scenario_id: {scenario['scenario_id']}
- category: {scenario['category']}
- difficulty: {scenario['difficulty']}
- user_prompt: {scenario['user_prompt']}
- target_rules: {json.dumps(scenario['target_rules'], ensure_ascii=False)}

Return JSON matching schema.
"""
    return system, user


def load_existing_specs(path: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """
    key: (kind, category_id)
    """
    specs: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for obj in read_jsonl(path):
        kind = obj.get("_kind")
        cid = obj.get("category_id")
        if kind and cid:
            specs[(kind, cid)] = obj
    return specs


def load_existing_seeds(path: str) -> Dict[str, List[str]]:
    """
    category_id -> list of seed strings (unique)
    """
    by_cat: Dict[str, List[str]] = {}
    seen = set()
    for obj in read_jsonl(path):
        cat = obj.get("category")
        seed = obj.get("seed")
        if not cat or not seed:
            continue
        key = (cat, seed)
        if key in seen:
            continue
        seen.add(key)
        by_cat.setdefault(cat, []).append(seed)
    return by_cat


def expand_categories_reuse(
    cats: List[Dict[str, Any]],
    kind: str,
    writer: JsonlWriter,
) -> List[Dict[str, Any]]:
    existing = load_existing_specs(CATEXP_PATH)
    out_specs: List[Dict[str, Any]] = []

    for idx, cat in enumerate(cats, 1):
        cid = cat["id"]
        key = (kind, cid)
        if key in existing:
            spec = existing[key]
            out_specs.append(spec)
            print(f"[spec] reuse kind={kind} {idx}/{len(cats)} category_id={cid}")
            continue

        system, user = build_expand_category_prompt(ANCHOR_SPEC, cat, kind=kind)
        heartbeat = f"expand_spec kind={kind} category_id={cid}"
        spec = call_gemini_structured_blocking(
            model=TEACHER_MODEL,
            system=system,
            user=user,
            schema=CATEGORY_EXPAND_SCHEMA,
            heartbeat=heartbeat,
        )
        spec["category_id"] = cid
        spec["_raw_category_line"] = cat["raw"]
        spec["_kind"] = kind

        writer.write(
            "cat", {"job_id": str(uuid.uuid4()), "created_at": now_iso(), **spec}
        )
        out_specs.append(spec)
        print(f"[spec] create kind={kind} {idx}/{len(cats)} category_id={cid}")

    return out_specs


def generate_sft_seeds_reuse(
    sft_specs: List[Dict[str, Any]],
    n_each: int,
    writer: JsonlWriter,
) -> List[Dict[str, str]]:
    existing_by_cat = load_existing_seeds(SEED_PATH)
    all_seed_items: List[Dict[str, str]] = []

    for i, spec in enumerate(sft_specs, 1):
        cid = spec["category_id"]
        have = len(existing_by_cat.get(cid, []))
        need = max(0, n_each - have)

        if need == 0:
            print(
                f"[seed] reuse category_id={cid} ({have}/{n_each})  {i}/{len(sft_specs)}"
            )
            for s in existing_by_cat[cid]:
                all_seed_items.append({"category": cid, "seed": s})
            continue

        system, user = build_sft_seeds_prompt(ANCHOR_SPEC, spec, n=need)
        heartbeat = f"gen_seed category_id={cid} need={need}"
        out = call_gemini_structured_blocking(
            model=TEACHER_MODEL,
            system=system,
            user=user,
            schema=SFT_SEED_SCHEMA,
            heartbeat=heartbeat,
        )

        new_seeds = []
        for s in out.get("items", []):
            s = (s or "").strip()
            if not s:
                continue
            if s in existing_by_cat.get(cid, []):
                continue
            new_seeds.append(s)
            writer.write(
                "seed",
                {
                    "job_id": str(uuid.uuid4()),
                    "created_at": now_iso(),
                    "category": cid,
                    "seed": s,
                },
            )

        existing_by_cat.setdefault(cid, []).extend(new_seeds)

        print(
            f"[seed] create category_id={cid} +{len(new_seeds)} -> ({len(existing_by_cat[cid])}/{n_each})  {i}/{len(sft_specs)}"
        )

        for s in existing_by_cat[cid]:
            all_seed_items.append({"category": cid, "seed": s})

    return all_seed_items


def generate_sft_seeds_new_only(
    sft_specs: List[Dict[str, Any]],
    n_each: int,
    writer: JsonlWriter,
    allow_duplicates_across_runs: bool = False,
) -> List[Dict[str, str]]:
    existing_by_cat = (
        load_existing_seeds(SEED_PATH) if not allow_duplicates_across_runs else {}
    )

    new_seed_items: List[Dict[str, str]] = []

    for i, spec in enumerate(sft_specs, 1):
        cid = spec["category_id"]

        target = n_each
        collected: List[str] = []
        tries = 0

        while len(collected) < target:
            need = target - len(collected)
            tries += 1

            system, user = build_sft_seeds_prompt(ANCHOR_SPEC, spec, n=need)
            heartbeat = f"gen_seed(new_only) category_id={cid} need={need} try={tries}"
            out = call_gemini_structured_blocking(
                model=TEACHER_MODEL,
                system=system,
                user=user,
                schema=SFT_SEED_SCHEMA,
                heartbeat=heartbeat,
            )

            got = 0
            for s in out.get("items", []):
                s = (s or "").strip()
                if not s:
                    continue
                if (not allow_duplicates_across_runs) and (
                    s in existing_by_cat.get(cid, [])
                ):
                    continue
                if s in collected:
                    continue
                collected.append(s)
                got += 1

                writer.write(
                    "seed",
                    {
                        "job_id": str(uuid.uuid4()),
                        "created_at": now_iso(),
                        "category": cid,
                        "seed": s,
                        "run_id": RUN_ID,
                    },
                )

                new_seed_items.append({"category": cid, "seed": s})

                if len(collected) >= target:
                    break

            print(
                f"[seed-new] category_id={cid} collected={len(collected)}/{target} (+{got})  {i}/{len(sft_specs)}"
            )

            if tries >= 10 and len(collected) == 0:
                raise RuntimeError(
                    f"Seed generation stuck for category_id={cid} (too many duplicates/empty)"
                )

    return new_seed_items


def generate_edges_from_specs(
    edge_specs: List[Dict[str, Any]], k_each: int, writer: JsonlWriter
) -> List[Dict[str, Any]]:
    edges: List[Dict[str, Any]] = []
    for i, spec in enumerate(edge_specs, 1):
        cid = spec["category_id"]
        system, user = build_edge_prompt(ANCHOR_SPEC, spec, k=k_each)
        heartbeat = f"gen_edge category_id={cid} k={k_each}"
        out = call_gemini_structured_blocking(
            model=TEACHER_MODEL,
            system=system,
            user=user,
            schema=EDGE_SCHEMA,
            heartbeat=heartbeat,
        )
        items = out.get("items", [])
        for sc in items:

            writer.write(
                "edge", {"job_id": str(uuid.uuid4()), "created_at": now_iso(), **sc}
            )
            edges.append(sc)
        print(f"[edge] done category_id={cid} +{len(items)}  {i}/{len(edge_specs)}")
    return edges


def generate_sft_from_seeds(
    seed_items: List[Dict[str, str]], lore_prob: float, writer: JsonlWriter
) -> None:
    ok = 0
    bad = 0
    total = len(seed_items)

    for i, it in enumerate(seed_items, 1):
        include_lore = random.random() < lore_prob
        system, user = build_sft_prompt(
            ANCHOR_SPEC,
            category_id=it["category"],
            seed_prompt=it["seed"],
            include_lore=include_lore,
        )
        heartbeat = f"sft category={it['category']} idx={i}/{total}"
        out = call_gemini_structured_blocking(
            model=TEACHER_MODEL,
            system=system,
            user=user,
            schema=SFT_SCHEMA,
            heartbeat=heartbeat,
        )

        rec = {
            "job_id": str(uuid.uuid4()),
            "created_at": now_iso(),
            "source": "sft_seed",
            **out,
        }
        if out.get("self_check", {}).get("passes") is True:
            writer.write("sft", rec)
            ok += 1
        else:
            writer.write("sft_rej", rec)
            bad += 1

        if i % 5 == 0 or i == total:
            print(f"[SFT] {i}/{total} ok={ok} rej={bad}")


def generate_prefs(edges: List[Dict[str, Any]], writer: JsonlWriter) -> None:
    for i, sc in enumerate(edges, 1):
        system, user = build_pref_prompt(ANCHOR_SPEC, sc)
        heartbeat = f"pref scenario_id={sc.get('scenario_id','')} {i}/{len(edges)}"
        out = call_gemini_structured_blocking(
            model=TEACHER_MODEL,
            system=system,
            user=user,
            schema=PREF_SCHEMA,
            heartbeat=heartbeat,
        )
        writer.write(
            "pref", {"job_id": str(uuid.uuid4()), "created_at": now_iso(), **out}
        )
        if i % 5 == 0 or i == len(edges):
            print(f"[PREF] {i}/{len(edges)}")


def main():
    global RUN_ID
    RUN_ID = run_id = str(uuid.uuid4())
    manifest = {
        "run_id": run_id,
        "teacher_model": TEACHER_MODEL,
        "created_at": now_iso(),
        "out_dir": OUT_DIR,
        "anchor_path": os.path.abspath(ANCHOR_PATH),
        "lore_path": os.path.abspath(LORE_PATH),
        "sft_category_file": os.path.abspath(SFT_CAT_FILE),
        "edge_category_file": os.path.abspath(EDGE_CAT_FILE),
        "notes": "Sequential stable generation. No batch, no parallel. Reuse specs + seeds.",
        "mix": {
            "num_sft_seeds_per_sft_category": NUM_SFT_SEEDS_PER_SFT_CATEGORY,
            "num_edge_scenarios_per_edge_category": NUM_EDGE_SCENARIOS_PER_EDGE_CATEGORY,
            "sft_dialogues_per_seed": SFT_DIALOGUES_PER_SEED,
            "edge_sft_dialogues_per_edge": EDGE_SFT_DIALOGUES_PER_EDGE,
            "lore_prob": LORE_PROB,
        },
    }

    writer = JsonlWriter(
        paths={
            "sft": SFT_PATH,
            "sft_rej": SFT_REJ_PATH,
            "seed": SEED_PATH,
            "edge": EDGE_PATH,
            "pref": PREF_PATH,
            "cat": CATEXP_PATH,
        },
        flush_every=FLUSH_EVERY,
    )
    writer.open()

    try:

        sft_cats = load_categories_with_meta(SFT_CAT_FILE)
        edge_cats = load_categories_with_meta(EDGE_CAT_FILE)
        manifest["num_sft_categories"] = len(sft_cats)
        manifest["num_edge_categories"] = len(edge_cats)
        print(f"[start] sft_cats={len(sft_cats)} edge_cats={len(edge_cats)}")

        sft_specs = expand_categories_reuse(sft_cats, kind="SFT", writer=writer)
        edge_specs = expand_categories_reuse(edge_cats, kind="EDGE", writer=writer)

        sft_seeds_new = generate_sft_seeds_new_only(
            sft_specs,
            n_each=NUM_SFT_SEEDS_PER_SFT_CATEGORY,
            writer=writer,
            allow_duplicates_across_runs=False,
        )
        manifest["num_sft_seeds_generated_this_run"] = len(sft_seeds_new)

        print(f"[seed] total_seed_items={len(sft_seeds_new)}")

        edges = generate_edges_from_specs(
            edge_specs, k_each=NUM_EDGE_SCENARIOS_PER_EDGE_CATEGORY, writer=writer
        )
        manifest["num_edge_cases_generated_this_run"] = len(edges)
        print(f"[edge] generated={len(edges)}")

        generate_sft_from_seeds(sft_seeds_new, lore_prob=LORE_PROB, writer=writer)

        generate_prefs(edges, writer=writer)

    finally:
        writer.close()

    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("Done.")
    print("Outputs:")
    print(" -", SFT_PATH)
    print(" -", SFT_REJ_PATH)
    print(" -", SEED_PATH)
    print(" -", EDGE_PATH)
    print(" -", PREF_PATH)
    print(" -", CATEXP_PATH)
    print(" -", META_PATH)


if __name__ == "__main__":
    main()

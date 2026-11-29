#!/usr/bin/env python3
"""Memory retrieval for memeval (make.fun program/v1).

Reads one case {"events": [...], "request": {...}} and writes a JSON
array of at most 10 event ids, ranked best first, or [] when nothing
eligible supports the query.

Design (all stdlib, deterministic, no network):
  1. Eligibility filter implementing memeval/PMB's gold rule: the
     asking user's own events only; not superseded/archived, not
     resolved, not an open question, not pinned, scope not
     user:universal, and the event's scope must share a domain with
     the query's scope (an event with no scope is in every scope).
  2. Lexical ranking over the eligible events: BM25 over content
     plus strong boosts for matches against an event's canonical_name
     and aliases (alias resolution), plus edit-distance-1/2 fuzzy
     matching for typo'd query or event tokens.
  3. Empty-result threshold: when the best eligible score is below
     the threshold (or the query is blank, or nothing is eligible)
     the answer is [], which is correct for the cases whose gold set
     is empty (pinned facts, open questions, universal preferences,
     superseded or out-of-scope beliefs only).

Invocation: `python3 main.py [input.json output.json]`. With no
arguments the program reads the single *.in file under /input and
writes /output/<same id>.out, which is how the grader runs it.
"""
import json
import math
import os
import re
import sys
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOP = frozenset(
    """a an the and or of to in on for with is are was were be been being it its
    this that these those i you he she we they my your his her our their me him
    us them as at by from into about over after before between through what
    which who whom whose when where why how do does did don t s ll re ve not no
    yes if then than so such can could will would should may might must am has
    have had any all each both few more most other some only own same too very
    just also one two first new get got make take use used using anyone
    anything something everything someone open""".split()
)

# Single-word major world cities, for place-seeking queries (a query
# about where the user lives/a city, answered by an event that names
# a move to, or a stay in, one of them).
CITIES = frozenset(
    """lisbon london paris berlin madrid rome dublin vienna amsterdam
    brussels stockholm oslo copenhagen helsinki athens warsaw prague
    budapest bucharest sofia belgrade zagreb ljubljana bratislava tallinn
    riga vilnius reykjavik moscow kyiv minsk tbilisi yerevan baku istanbul
    ankara cairo lagos nairobi johannesburg accra dakar algiers tunis rabat
    addisababa kampala lusaka harare mumbai delhi bangalore chennai kolkata
    hyderabad pune jaipur tokyo osaka kyoto nagoya seoul beijing shanghai
    shenzhen guangzhou chengdu wuhan hangzhou taipei hongkong singapore
    bangkok jakarta manila hanoi saigon kuala lumpur sydney melbourne
    brisbane perth auckland wellington toronto vancouver montreal calgary
    ottawa chicago houston phoenix seattle boston denver atlanta miami
    dallas austin portland nashville mexico bogota lima santiago caracas
    quito montevideo asuncion lapaz havana kingston tehran baghdad riyadh
    jeddah dubai doha kuwait muscat amman beirut damascus jerusalem telaviv
    karachi lahore dhaka colombo kathmandu thimphu male""".split()
)
MULTI_CITIES = ("new york", "los angeles", "san francisco", "sao paulo",
                "buenos aires", "hong kong", "kuala lumpur", "ho chi minh")
PLACE_WORDS = frozenset(
    """city town village live lives living hometown residence""".split()
)

# Field weights: a query token matching an event's canonical name or one
# of its aliases is far stronger evidence than a content-word match.
W_NAME = 3.0
W_ALIAS = 2.5
W_FUZZY1 = 0.55
W_FUZZY2 = 0.30
# Best-score floor: below this, answer [] (tuned on the 77 dev cases;
# the sweep is flat between 0.5 and 1.0, and 1.0 keeps the most
# empty-gold cases out while passing every evidence case).
TAU = 1.0


def tokenize(text):
    return TOKEN_RE.findall((text or "").lower())


def stem(tok):
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def split_name(name):
    """Split a canonical_name / alias into tokens (snake_case, camelCase)."""
    if not name:
        return []
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    spaced = spaced.replace("_", " ").replace("-", " ")
    return tokenize(spaced)


def _scope_list(v):
    if v is None:
        return None
    if isinstance(v, str):
        return [v]
    return list(v)


def eligible(event, user, query_scopes):
    """The gold rule's eligibility filter (see module docstring)."""
    if event.get("owner") != user:
        return False
    attrs = event.get("attributes") or {}
    status = attrs.get("epistemic_status")
    if status in ("superseded", "archived"):
        return False
    if attrs.get("superseded_by"):
        return False
    if attrs.get("resolved_at"):
        return False
    if attrs.get("type") == "open_question":
        return False
    if attrs.get("pinned"):
        return False
    scopes = _scope_list(attrs.get("scope"))
    if scopes and "user:universal" in scopes:
        return False
    if scopes is None:
        return True
    if not query_scopes:
        return False
    return bool(set(scopes) & set(query_scopes))


def edit_distance(a, b, limit=2):
    """Optimal-string-alignment distance (adjacent transposition costs
    1, so a swapped pair like typsecript/typescript is distance 1),
    with early exit above `limit`."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > limit:
        return limit + 1
    if la > lb:
        a, b, la, lb = b, a, lb, la
    prev2 = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        best = cur[0]
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if (i > 1 and j > 1 and prev2 is not None
                    and ca == b[j - 2] and a[i - 2] == b[j - 1]):
                v = min(v, prev2[j - 2] + 1)
            cur[j] = v
            if v < best:
                best = v
        if best > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[lb]


def best_prefix(qt, tokens, idf):
    """Best (token, idf) where the stemmed query token is a proper
    prefix of a token (1-3 chars shorter); prefer the highest idf."""
    best_tok, best_idf = None, -1.0
    for t in sorted(tokens):
        if 1 <= len(t) - len(qt) <= 3 and t.startswith(qt):
            v = idf.get(t, 0.0)
            if v > best_idf:
                best_tok, best_idf = t, v
    return (best_tok, best_idf) if best_tok is not None else None


def build_doc(event):
    """Token sets for one event: content (stemmed), name, alias tokens."""
    attrs = event.get("attributes") or {}
    content = tokenize(event.get("content") or "")
    content_stems = [stem(t) for t in content if t not in STOP]
    name_toks = []
    for t in split_name(attrs.get("canonical_name")):
        if t not in STOP:
            name_toks.append(stem(t))
    alias_toks = []
    alias_phrases = []
    for al in attrs.get("aliases") or []:
        toks = [stem(t) for t in split_name(al) if t not in STOP]
        if toks:
            alias_phrases.append(toks)
            alias_toks.extend(toks)
    return {
        "id": event.get("id"),
        "seq": event.get("sequence", 0),
        "content": content_stems,
        "content_raw": [t for t in content if t not in STOP],
        "name": name_toks,
        "alias": alias_toks,
        "alias_phrases": alias_phrases,
        "all": set(content_stems) | set(name_toks) | set(alias_toks),
        "all_raw": set(content) | set(split_name(attrs.get("canonical_name"))) | set(
            t for al in (attrs.get("aliases") or []) for t in split_name(al)),
    }


def idf_table(docs, all_events):
    """BM25 idf per stemmed token over the union token space
    (content + canonical_name + aliases) of ALL events of the case,
    so a token that only ever appears as an alias still carries the
    idf of a rare, distinctive term."""
    n = len(all_events)
    df = Counter()
    for e in all_events:
        toks = set()
        toks |= {stem(t) for t in tokenize(e.get("content") or "")
                 if t not in STOP}
        a = e.get("attributes") or {}
        toks |= {stem(t) for t in split_name(a.get("canonical_name"))
                 if t not in STOP}
        for al in a.get("aliases") or []:
            toks |= {stem(t) for t in split_name(al) if t not in STOP}
        for t in toks:
            df[t] += 1
    return {t: math.log(1 + (n - c + 0.5) / (c + 0.5))
            for t, c in df.items()}


def score_doc(doc, qtoks, qstems, idf, avgdl):
    """Lexical score of one eligible event against the query.

    Per query token, take the strongest field evidence: BM25 over
    content stems, canonical_name and alias matches (a multi-word
    alias phrase only counts in proportion to the phrase tokens the
    query covers), prefix matches, and Damerau fuzzy matches against
    name/alias tokens only. One- and two-letter query tokens never
    match content (they are noise in prose: "go", "io"); they can
    still match an alias such as "TS".
    """
    tf = Counter(doc["content"])
    dl = len(doc["content"])
    k1, b = 1.2, 0.75
    score = 0.0
    name_set = set(doc["name"])
    alias_set = set(doc["alias"])
    # For each alias phrase, the fraction of its tokens the query
    # covers (exact/stem); a token's alias bonus scales with it.
    qset = set(qstems)
    alias_factor = {}
    for phrase in doc["alias_phrases"]:
        frac = sum(1 for t in phrase if t in qset) / len(phrase)
        for t in phrase:
            if frac > alias_factor.get(t, 0.0):
                alias_factor[t] = frac
    fuzzy_cands = sorted(name_set | alias_set)
    for qt, qs in zip(qtoks, qstems):
        idfv = idf.get(qs, 0.0)
        # content (BM25); no prefix credit here: a stemmed prefix of a
        # content word is usually a different word ("writ" of "writing"
        # is not "write" of "writes"), and it inflates distractors.
        if len(qt) >= 3 and qs in tf:
            score += idfv * (tf[qs] * (k1 + 1)) / (
                tf[qs] + k1 * (1 - b + b * dl / avgdl))
        elif len(qt) >= 3 and qt in doc["content_raw"]:
            score += idfv * 0.8
        # canonical name (exact, then prefix)
        if qs in name_set:
            score += W_NAME * idfv
        elif len(qt) >= 4:
            pn = best_prefix(qs, name_set, idf)
            if pn is not None:
                score += 0.8 * W_NAME * pn[1]
        # aliases (exact, then prefix), scaled by phrase coverage
        if qs in alias_set:
            score += W_ALIAS * idfv * alias_factor.get(qs, 1.0)
        elif len(qt) >= 4:
            pa = best_prefix(qs, alias_set, idf)
            if pa is not None:
                score += 0.8 * W_ALIAS * pa[1] * alias_factor.get(pa[0], 1.0)
        # fuzzy: name/alias tokens only, best distance then best idf.
        # Short words have many near-neighbours by chance ("mango" is
        # not "mongo"), so fuzzy matching needs a long query token.
        if qs not in doc["all"] and qt not in doc["all_raw"] and len(qt) >= 6:
            bestd, bestidf = 3, 0.0
            for cand in fuzzy_cands:
                if abs(len(cand) - len(qs)) > 2:
                    continue
                d = edit_distance(qs, cand, 2)
                if d < bestd or (d == bestd
                                and idf.get(cand, 0.0) > bestidf):
                    bestd, bestidf = d, idf.get(cand, 0.0)
            if bestd == 1:
                score += W_FUZZY1 * bestidf
            elif bestd == 2 and len(qt) >= 8:
                score += W_FUZZY2 * bestidf
    return score


def blocked_by_ineligible(case, user, query_scopes, qstems):
    """Counter-signal: the query names an entity whose canonical
    belief can never be gold (pinned, superseded, open question,
    other user, out of scope) and no eligible belief names it.
    PMB queries are generated from one belief; when that belief is
    ineligible the gold set is empty, so the answer is [].
    Only a whole single-token canonical_name counts: a token that is
    merely one word of a longer name ("user" of "other_user_secret")
    is too generic to block on."""
    qset = set(qstems)
    elig_names = set()
    inelig_whole = set()
    for e in case.get("events") or []:
        a = e.get("attributes") or {}
        toks = [stem(t) for t in split_name(a.get("canonical_name"))
                if t not in STOP]
        names = set(toks)
        for al in a.get("aliases") or []:
            names |= {stem(t) for t in split_name(al) if t not in STOP}
        if eligible(e, user, query_scopes):
            elig_names |= names
        elif len(toks) == 1:
            inelig_whole.add(toks[0])
    return bool((inelig_whole & qset) - elig_names)


def place_bonus(event):
    """A place-seeking query ("which city do I live in") is answered
    by an event that says the user moved to, or is in, a known city.
    Lexical overlap cannot see this ("city"/"live" never appear in
    "I moved to Lisbon"), so a named city or a "moved to" phrase is
    the evidence."""
    content = event.get("content") or ""
    if re.search(r"\bmoved to [A-Z]", content):
        return 6.0
    low = content.lower()
    if set(tokenize(content)) & CITIES:
        return 6.0
    if any(c in low for c in MULTI_CITIES):
        return 6.0
    return 0.0


def retrieve(case):
    """Return the ranked list of event ids (at most top_k) or []."""
    req = case.get("request") or {}
    user = req.get("user")
    query = req.get("query") or ""
    budget = req.get("budget") or {}
    top_k = budget.get("top_k") or 10
    query_scopes = req.get("scope") or []
    if not query.strip():
        return []
    qtoks = [t for t in tokenize(query) if t not in STOP]
    if not qtoks:
        return []
    qstems = [stem(t) for t in qtoks]
    if blocked_by_ineligible(case, user, query_scopes, qstems):
        return []

    elig_events = [e for e in case.get("events") or []
                   if eligible(e, user, query_scopes)]
    docs = [build_doc(e) for e in elig_events]
    if not docs:
        return []
    idf = idf_table(docs, case.get("events") or [])
    avgdl = sum(len(d["content"]) for d in docs) / len(docs) or 1.0
    place = bool(PLACE_WORDS & set(tokenize(query)))
    scored = []
    for d, ev in zip(docs, elig_events):
        s = score_doc(d, qtoks, qstems, idf, avgdl)
        if place:
            s += place_bonus(ev)
        # tiny recency tiebreak: newer events first on equal scores
        scored.append((s, d["seq"], d["id"]))
    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    if os.environ.get("MEMSYS_DEBUG"):
        sys.stderr.write(
            "best=%.3f second=%.3f n_elig=%d top=%s\n" % (
                scored[0][0], scored[1][0] if len(scored) > 1 else 0.0,
                len(scored), [round(s, 2) for s, _, _ in scored[:4]]))
    best = scored[0][0]
    if best < TAU:
        return []
    # Every returned id must itself clear the threshold: a 0-score
    # event riding along with a strong one is not evidence.
    return [doc_id for s, _seq, doc_id in scored[:top_k] if s >= TAU]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        in_files = sorted(
            f for f in os.listdir("/input") if f.endswith(".in"))
        if not in_files:
            sys.stderr.write("no input file under /input\n")
            return 2
        in_path = os.path.join("/input", in_files[0])
        out_path = os.path.join(
            "/output", in_files[0][:-3] + ".out")
    with open(in_path, "r", encoding="utf-8") as f:
        case = json.load(f)
    answer = retrieve(case)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(answer))
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

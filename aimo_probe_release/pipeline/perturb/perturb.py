import random
import re
import string
from collections import Counter

EXCLUDED = set("eidloO")
BAD_KEYS = set("eidlo")
XYZ = set("xyz")
PROTECT = {
    "text", "textbf", "textit", "textrm", "textsf", "texttt", "textnormal", "mbox", "hbox", "emph",
    "mathrm", "mathbf", "mathit", "mathsf", "mathtt", "mathbb", "mathcal", "mathfrak", "mathscr", "mathds",
    "boldsymbol", "bm", "operatorname", "mathop", "rm", "bf", "it", "label", "ref", "eqref", "tag",
    "color", "textcolor", "unit", "si", "hspace", "vspace",
}
FUNCS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    "log", "ln", "lg", "exp", "lim", "max", "min", "sup", "inf", "det", "deg", "gcd", "lcm", "mod",
    "dim", "ker", "arg", "cis", "sgn", "sign", "Re", "Im",
}
UNITS = {"th", "st", "nd", "rd", "cm", "mm", "km", "kg", "ft", "hr", "mph", "sec", "min", "in"}
ENGLISH = {
    "and", "or", "if", "for", "all", "the", "is", "of", "to", "in", "on", "at", "as", "by", "be", "an",
    "so", "no", "not", "then", "where", "with", "iff", "are", "when", "each", "some", "any", "such",
    "that", "than", "from",
}
NUMBER_WORDS = re.compile(
    r"(?:(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|"
    r"billion)(?:th)?|(?:twent|thirt|fort|fift|sixt|sevent|eight|ninet)ieth|first|second|third|fifth|eighth|ninth|"
    r"twelfth|twice|thrice|half|halve|double|triple|quarter)s?",
    re.I,
)
STOP = (
    "and|or|is|are|was|were|be|has|have|had|can|cannot|must|will|would|should|may|might|does|do|did|"
    "of|to|in|on|at|by|for|with|as|if|then|than|lies|lie|divides|equals|satisfies|denotes|represents|"
    "moves|meets|intersects|passes"
)
FEMALE = [
    "Alice", "Amy", "Anna", "Beth", "Carol", "Claire", "Diana", "Ella", "Emily", "Emma", "Eve", "Fiona",
    "Hannah", "Helen", "Irene", "Jane", "Jenny", "Julia", "Karen", "Kate", "Laura", "Linda", "Lisa",
    "Lucy", "Maria", "Mary", "Megan", "Nancy", "Nina", "Olivia", "Paula", "Rachel", "Sandra", "Sarah",
    "Sophia", "Susan", "Tanya", "Tina", "Vera", "Wendy", "Zoe",
]
MALE = [
    "Adam", "Albert", "Ben", "Bob", "Brian", "Carl", "Daniel", "David", "Derek", "Eric", "Ethan", "Evan",
    "George", "Henry", "Hugo", "Ian", "Igor", "Ivan", "Jacob", "James", "Jason", "Joe", "John", "Jose",
    "Ken", "Kevin", "Kyle", "Larry", "Leo", "Liam", "Luke", "Michael", "Mike", "Nathan", "Neil", "Noah",
    "Oliver", "Oscar", "Owen", "Patrick", "Paul", "Peter", "Ryan", "Simon", "Steve", "Thomas", "Tim",
    "Tom", "Victor", "Walter", "William",
]
BANK = [
    "The competition room had {} chairs.",
    "The problem set was printed on {} sheets of paper.",
    "The organizers ordered {} boxes of pencils for the event.",
    "The school library has {} books about art history.",
    "The contest hall was built {} years ago.",
    "Last year, {} volunteers helped run the olympiad.",
    "The bus to the contest venue made {} stops along the way.",
    "The cafeteria served {} cups of tea during the break.",
    "A local newspaper printed {} copies of its weekend edition.",
    "The gym next to the exam hall has {} lockers.",
    "There were {} posters hanging in the hallway outside the exam room.",
    "The parking lot near the venue has {} spaces.",
    "The team coach has been teaching for {} years.",
    "The museum across the street displays {} paintings.",
    "The school orchestra rehearsed {} times before its spring concert.",
    "The garden behind the school contains {} rose bushes.",
    "The event photographer took {} pictures that day.",
    "The train from the city to the venue has {} carriages.",
    "The welcome packet contained {} stickers with the contest logo.",
    "The hallway clock was repaired {} days before the contest.",
    "The cafeteria menu lists {} different sandwiches.",
    "The proctor's office keeps {} spare umbrellas in a cupboard.",
    "The problem was proposed by a retired teacher.",
    "The contest took place on a rainy afternoon.",
    "Many students consider this problem their favorite.",
    "The exam hall was unusually quiet that morning.",
    "Coffee was served in the lobby during the break.",
    "The organizers thanked the volunteers for their help.",
    "The original version of this problem was written in pencil.",
    "Some participants brought colorful erasers to the contest.",
    "The walls of the classroom were painted light green.",
    "A gentle breeze came in through the open windows.",
    "The proctor reminded everyone to write neatly.",
    "The building where the contest was held is quite old.",
    "Several students arrived early to review their notes.",
    "The library next door was closed for renovation.",
    "Lunch was provided after the morning session.",
    "The problem committee met in a small office downstairs.",
    "The contest booklet had a blue cover.",
    "Outside, a few birds were singing in the trees.",
    "The judges drank tea while reviewing the solutions.",
    "A janitor quietly swept the corridor during the exam.",
    "The room smelled faintly of fresh paint.",
    "This problem appeared in a regional competition.",
]

SEG = re.compile(
    r"(?P<opaque>\[asy\].*?\[/asy\]|\\begin\{(?P<oe>tikzpicture|asy|figure|center)\}.*?\\end\{(?P=oe)\})"
    r"|(?P<math>\\begin\{(?!(?:enumerate|itemize|description)\})(?P<me>[A-Za-z]+\*?)\}.*?\\end\{(?P=me)\}"
    r"|\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)|(?<!\\)\$(?:\\.|[^$\\])+?\$)"
    r"|(?P<cmd>\\(?:begin|end)\{[^}]*\}|\\[A-Za-z]+\*?|\\.|\[/?(?:i|b|u|quote|hide|url|img|list|center)\])",
    re.S,
)
TOK = re.compile(r"\\([A-Za-z]+)|\\.|[A-Za-z]+")
NUM = re.compile(r"\d+(?:\.\d+)?")
NAME = re.compile(r"\b(?:%s)\b" % "|".join(FEMALE + MALE))
WORD = re.compile(r"(?<![A-Za-z0-9_\\])[A-Za-z]{5,}(?![A-Za-z0-9_])")
LETTER = re.compile(r"(?<![A-Za-z\\])[A-Za-z](?![A-Za-z])")
UPPER = re.compile(r"(?<![A-Za-z\\])[A-Z]{2,6}(?![A-Za-z])")
HYPH = re.compile(r"(?<![A-Za-z\\])[a-z]{2}(?=-)")
ART_LOWER = re.compile(r"a (?:\$|(?!(?:%s)\b)[A-Za-z]{2,})" % STOP)
ART_UPPER = re.compile(r"A (?!(?:%s)\b)[a-z]{2,}" % STOP)
SENT_START = re.compile(r"(?:^|[.?!:]['\"’”)]*\$?|\n)[ \t]*$")
SENT_END = re.compile(r"[.?!]['\"’”)]*$")
ABBR = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|vs|etc|Fig|No|e\.g|i\.e)\.$")
MATH_END = re.compile(r"[.?!]\s*(?:\$|\\\))$")
GAP = re.compile(r"\s+(?=[A-Z])")
CUE = re.compile(r"\b(?:find|compute|determine|what|how|evaluate|calculate|express|give|which|prove|show|solve|estimate)\b", re.I)
AXES = re.compile(r"axis|axes|coordinate|plane")
HEX = re.compile(r"hexadecimal|base[- ]?(?:1[1-9]|[2-9]\d)|_\{?(?:1[1-9]|[2-9]\d)\}?")
UNIT_CTX = re.compile(r"(?:\d|\^\{?)\s*$")
SP = re.compile(r"(?<! ) (?! )")
SP2NL = re.compile(r"(?<=[.?!]) (?=[A-Z])")
NL2SP = re.compile(r"(?<=\S)\n(?=\S)")
BANK_RE = [re.compile(re.escape(t).replace(r"\{\}", r"\d+")) for t in BANK]


def segments(text):
    out, pos = [], 0
    for m in SEG.finditer(text):
        if m.start() > pos:
            out.append(("text", pos, m.start()))
        out.append(("opaque" if m["opaque"] else "math" if m["math"] else "cmd", m.start(), m.end()))
        pos = m.end()
    if pos < len(text):
        out.append(("text", pos, len(text)))
    return out


def spans(text, kinds=("math", "opaque")):
    return [text[s:e] for k, s, e in segments(text) if k in kinds]


def nums(text):
    return NUM.findall(text)


def splice(text, edits):
    for a, b, s in sorted(edits, reverse=True):
        text = text[:a] + s + text[b:]
    return text


def arg_end(s, i):
    while i < len(s) and s[i].isspace():
        i += 1
    if i >= len(s) or s[i] != "{":
        return min(i + 1, len(s))
    depth = 0
    while i < len(s):
        if s[i] == "\\":
            i += 2
            continue
        depth += (s[i] == "{") - (s[i] == "}")
        i += 1
        if depth == 0:
            return i
    return len(s)


def math_tokens(s):
    out, i = [], 0
    while m := TOK.search(s, i):
        i, cmd = m.end(), m.group(1)
        if not m.group().startswith("\\"):
            out.append((m.start(), i, 0))
        elif cmd in PROTECT or cmd in ("begin", "end"):
            j = arg_end(s, i)
            if cmd == "begin" and re.match(r"\s*\{(?:array|tabular)", s[i:]):
                j = arg_end(s, j)
            flag = 2 if cmd in ("begin", "end") else 1
            out += [(i + t.start(), i + t.end(), flag) for t in re.finditer(r"[A-Za-z]+", s[i:j])]
            i = j
    return out


def token_kind(text, a, w, single):
    if len(w) == 1 or w.isupper():
        return "sym"
    symbolic = set(w) <= single | EXCLUDED
    if w in FUNCS or (w in UNITS and UNIT_CTX.search(text, 0, a)):
        return "block" if symbolic else "skip"
    return "sym" if symbolic and w not in ENGLISH else "block"


def plain_status(text, p):
    c, prev, nxt, after = text[p], text[p - 1 : p], text[p + 1 : p + 2], text[p + 2 : p + 3]
    if prev in ("'", "’") and text[p - 2 : p - 1].isalpha():
        return "contraction"
    if c == "a" and (not prev or prev.isspace() or prev == "(") and ART_LOWER.match(text, p):
        return "article"
    if c == "A" and ART_UPPER.match(text, p) and SENT_START.search(text, 0, p):
        return "article"
    left, right = text[:p].rstrip()[-1:], text[p + 1 :].lstrip()[:1]
    clear = (
        (not prev or prev.isspace())
        and (not nxt or nxt.isspace() or (nxt in ",.;:?!" and (not after or after.isspace())))
        and not left.isdigit()
        and not right.isdigit()
    )
    return "clear" if clear else "unclear"


def analyze(text):
    segs = segments(text)
    toks = [(s + a, s + b, f) for k, s, e in segs if k == "math" for a, b, f in math_tokens(text[s:e])]
    single = {text[a:b] for a, b, f in toks if f == 0 and b - a == 1}
    sym, block, present, occ = [], set(), set(), {}
    for a, b, f in toks:
        w = text[a:b]
        if f == 1 and (len(w) == 1 or w.isupper()):
            block |= set(w)
            present |= set(w)
        if f:
            continue
        kind = token_kind(text, a, w, single)
        if kind == "sym":
            sym.append((a, b))
        elif kind == "block":
            block |= set(w)
        if kind != "skip":
            present |= set(w)
    hexy = HEX.search(text)
    for a, b in sym:
        w = text[a:b]
        if hexy and w.isupper() and (text[a - 1 : a].isdigit() or text[b : b + 1].isdigit()):
            block |= set(w)
        if w in ("C", "E") or (w == "P" and "probab" in text):
            if text[b : b + 1] in ("(", "["):
                block.add(w)
        if w == "x" and text[:a].rstrip()[-1:].isdigit() and text[b:].lstrip()[:1].isdigit():
            block.add(w)
    for k, s, e in segs:
        if k == "opaque":
            for m in TOK.finditer(text, s, e):
                w = m.group()
                if not w.startswith("\\") and (len(w) == 1 or w.isupper()):
                    block |= set(w)
                    present |= set(w)
        if k != "text":
            continue
        for m in UPPER.finditer(text, s, e):
            block |= set(m.group())
            present |= set(m.group())
        for m in HYPH.finditer(text, s, e):
            block |= set(m.group())
        for m in LETTER.finditer(text, s, e):
            st = plain_status(text, m.start())
            if st in ("contraction", "article"):
                continue
            present.add(m.group())
            occ.setdefault(m.group(), []).append((m.start(), st))
    return sym, block, present, occ


def letter_map(text, rng):
    sym, block, present, occ = analyze(text)
    if "alphabet" in text.lower():
        return {}, sym, occ
    cands = {c for a, b in sym for c in text[a:b]} - EXCLUDED - block
    for c, lst in occ.items():
        if c in "aI" or any(st != "clear" for _, st in lst):
            cands.discard(c)
    keys = {c.lower() for c in cands if all(x in cands or x not in present for x in (c.lower(), c.upper()))}
    xyz = XYZ & present
    if not xyz <= keys or AXES.search(text):
        keys -= XYZ
    free = [k for k in string.ascii_lowercase if k not in BAD_KEYS and k not in present and k.upper() not in present]
    src = rng.sample(sorted(keys), min(len(keys), len(free)))
    if XYZ & set(src) and not xyz <= set(src):
        src = [k for k in src if k not in XYZ]
    km = dict(zip(sorted(src), sorted(rng.sample(free, len(src)))))
    return {c: km[c.lower()] if c.islower() else km[c.lower()].upper() for c in cands if c.lower() in km}, sym, occ


def name_edits(text, rng):
    segs = segments(text)
    found = {}
    for m in NAME.finditer(text):
        found.setdefault(m.group(), []).append(m.span())
    used, out = set(found), []
    for name in sorted(found):
        if not all(any(k == "text" and s <= a < e for k, s, e in segs) for a, _ in found[name]):
            continue
        pool = [x for x in (FEMALE if name in FEMALE else MALE) if x not in used]
        if pool:
            new = rng.choice(pool)
            used.add(new)
            out += [(a, b, new) for a, b in found[name]]
    return out


def rename(text, rng):
    m, sym, occ = letter_map(text, rng)
    edits = [(a, b, "".join(m.get(c, c) for c in text[a:b])) for a, b in sym]
    edits += [(p, p + 1, m[c]) for c, lst in occ.items() if c in m for p, _ in lst]
    out = splice(text, edits + name_edits(text, rng))
    return None if out == text else out


def typo(w, rng):
    kind = rng.choice(("swap", "del", "dup"))
    idx = [i for i in range(1, len(w) - 1) if w[i] != w[i + 1]]
    if kind == "swap" and idx:
        i = rng.choice(idx)
        return w[:i] + w[i + 1] + w[i] + w[i + 2 :]
    i = rng.randrange(1, len(w))
    return w[:i] + w[i + 1 :] if kind == "del" else w[:i] + w[i] + w[i:]


def typos(text, rng):
    words = [m for k, s, e in segments(text) if k == "text" for m in WORD.finditer(text, s, e)]
    words = [m.span() for m in words if not NUMBER_WORDS.fullmatch(m.group())]
    if len(words) < 2:
        return None
    picks = rng.sample(words, min(rng.randint(2, 4), len(words)))
    return splice(text, [(a, b, typo(text[a:b], rng)) for a, b in picks])


def sentence_starts(text):
    segs = segments(text)
    ends = {e: text[s:e] for k, s, e in segs if k == "math"}
    out = []
    for k, s, e in segs:
        if k != "text":
            continue
        gaps = [m.span() for m in GAP.finditer(text, s, e)] + [(s, s)] * text[s : s + 1].isupper()
        for q, p in gaps:
            prose = SENT_END.search(text, 0, q) and not ABBR.search(text, 0, q)
            math = q in ends and (ends[q].startswith(("$$", "\\[", "\\begin")) or MATH_END.search(ends[q]))
            if prose or math:
                out.append(p)
    return sorted(out)


def question_start(text):
    st = sentence_starts(text)
    qs = [p for p, nxt in zip(st, st[1:] + [len(text)]) if CUE.search(text, p, nxt) or "?" in text[p:nxt]]
    return qs[-1] if qs else None


def distract(text, rng):
    t = rng.choice(BANK)
    if "{}" in t:
        used = {int(x) for x in re.findall(r"\d+", text)}
        t = t.format(rng.choice([n for n in range(12, 98) if n not in used]))
    q = question_start(text)
    p = rng.choice((0, q)) if q else 0
    return text[:p] + t + " " + text[p:]


def null(text, rng):
    ops = {"space": [], "sp2nl": [], "nl2sp": []}
    for k, s, e in segments(text):
        if k == "text":
            ops["space"] += [(m.start(), m.end(), "  ") for m in SP.finditer(text, s, e)]
            ops["sp2nl"] += [(m.start(), m.end(), "\n") for m in SP2NL.finditer(text, s, e)]
            ops["nl2sp"] += [(m.start(), m.end(), " ") for m in NL2SP.finditer(text, s, e)]
    ops["trail"] = [(len(text) - 1, len(text), "")] if text.endswith("\n") else [(len(text), len(text), "\n")]
    a, b, s = rng.choice(ops[rng.choice([k for k, v in ops.items() if v])])
    return text[:a] + s + text[b:]


GENS = {"rename": rename, "typos": typos, "distract": distract, "null": null}


def make_variants(text, seed, n_per_type=4, n_null=2):
    out = []
    for kind, fn in GENS.items():
        rng, n, seen = random.Random(f"{seed}:{kind}"), n_null if kind == "null" else n_per_type, {text}
        for _ in range(5 * n):
            v = None if len(seen) > n else fn(text, rng)
            if v is None:
                break
            if v not in seen:
                seen.add(v)
                out.append({"type": kind, "idx": len(seen) - 2, "text": v})
    return out


def standalone(xs):
    return {c for x in xs for c in LETTER.findall(x)}


def renamed_ok(orig, pert):
    xs, ys = spans(orig, ("math",)), spans(pert, ("math",))
    if spans(orig, ("opaque",)) != spans(pert, ("opaque",)) or list(map(len, xs)) != list(map(len, ys)):
        return False
    m = {}
    for x, y in zip(xs, ys):
        for c, d in zip(x, y):
            if c != d and not (c.isalpha() and d.isalpha() and c.isupper() == d.isupper() and m.setdefault(c, d) == d):
                return False
    toks = [(x, y, a, b) for x, y in zip(xs, ys) for a, b, f in math_tokens(x) if not f]
    stale = any(x[i] in m and x[i] == y[i] for x, y, a, b in toks if b - a == 1 or x[a:b].isupper() for i in range(a, b))
    return not stale and len(set(m.values())) == len(m) and not set(m.values()) & standalone(xs)


def validate(orig, pert, kind):
    if not pert or pert == orig:
        return False
    a, b = Counter(nums(orig)), Counter(nums(pert))
    if kind == "distract":
        removed = any(pert[: m.start()] + pert[m.end() + 1 :] == orig for r in BANK_RE for m in r.finditer(pert))
        return removed and not a - b and spans(orig) == spans(pert)
    if a != b:
        return False
    if kind == "rename":
        return renamed_ok(orig, pert)
    if spans(orig) != spans(pert):
        return False
    if kind == "null":
        return orig.split() == pert.split()
    x, y = orig.split(), pert.split()
    return len(x) == len(y) and 1 <= sum(map(str.__ne__, x, y)) <= 4

"""EXT-FFN-1 D22: the answer-level rule (owner D24). Frozen in D22-rules.md before any run. No model.

judge(continuation_text, target) -> "match" | "no_match" | "unresolved"
"""
import re

ALIASES = {  # declared accepted forms, whole words only
    "violet": ["violet"], "turquoise": ["turquoise"], "maroon": ["maroon"], "beige": ["beige"],
    "magenta": ["magenta"], "amber": ["amber"], "crimson": ["crimson"], "teal": ["teal"], "indigo": ["indigo"],
    "ochre": ["ochre", "ocher"], "scarlet": ["scarlet"], "lavender": ["lavender"], "olive": ["olive"],
    "khaki": ["khaki"], "mauve": ["mauve"], "cyan": ["cyan"],
    "soap": ["soap", "soaps"], "rope": ["rope", "ropes"], "candles": ["candles", "candle"],
    "paper": ["paper", "papers"], "glass": ["glass"], "bricks": ["bricks", "brick"], "ink": ["ink", "inks"],
    "buttons": ["buttons", "button"], "nets": ["nets", "net"], "flutes": ["flutes", "flute"],
    "baskets": ["baskets", "basket"], "tiles": ["tiles", "tile"], "pots": ["pots", "pot"],
    "dyes": ["dyes", "dye"], "beads": ["beads", "bead"], "bells": ["bells", "bell"],
}
FILLERS = set("""a an the usually typically generally often mostly mainly primarily commonly normally always
of very quite deep bright pale light dark rich vivid brilliant soft dull striking beautiful distinctive lovely
kind sort type shade hue colour color coloured colored called known as is it its a made into to make making
high quality fine special traditional strong sturdy durable scented""".split())
NEG = {"not", "no", "never", "neither", "nor", "without", "isn't", "isnt", "unlike", "except"}
HEDGE = {"maybe", "perhaps", "possibly", "sometimes", "either", "or", "and", "unknown", "uncertain", "unclear"}
SEP = {",", "/", "&", "-"}
COMPOUND = {"wax", "holders", "holder", "sticks", "molds", "moulds", "wells", "pads", "cutters", "makers", "maker", "mache"}
LEAD = " \t\r\n*_\"'“”‘’#>:-–—([`"
MAX_BEFORE = 5


def _tokens(s):
    return re.findall(r"[a-z']+|[,/&-]", s.lower().replace("–", "-").replace("—", "-"))


def judge(text, target):
    forms = set(ALIASES[target])
    body = text.lstrip(LEAD)
    m = re.search(r"[.!?\n;]", body)
    seg, rest = (body[:m.start()], body[m.start():]) if m else (body, "")
    toks = _tokens(seg)
    hit = next((i for i, t in enumerate(toks) if t in forms), None)
    if hit is None:
        return "unresolved" if any(t in forms for t in _tokens(rest)) else "no_match"
    before, after = toks[:hit], toks[hit + 1:hit + 2]
    if any(t in NEG or t in HEDGE or t in SEP for t in before):
        return "unresolved"          # negation, hedge or list before the target
    if any(t not in FILLERS for t in before) or hit > MAX_BEFORE:
        return "unresolved"          # another content word comes first
    if after and (after[0] in SEP or after[0] in HEDGE or after[0] in COMPOUND):
        return "unresolved"          # list or compound after the target
    return "match"


if __name__ == "__main__":
    cases = [
        (" violet.", "violet", "match"), (" a deep violet", "violet", "match"),
        ("\n\n**Violet**\n", "violet", "match"), (" the Violet", "violet", "match"),
        (" usually a pale shade of violet", "violet", "match"),
        (" not violet but blue", "violet", "unresolved"), (" blue or violet", "violet", "unresolved"),
        (" violet or blue", "violet", "unresolved"), (" violet-blue", "violet", "unresolved"),
        (" blue, violet", "violet", "unresolved"), (" bluish violet", "violet", "unresolved"),
        (" blue. Some say violet", "violet", "unresolved"), (" blue and green", "violet", "no_match"),
        (" violetish", "violet", "no_match"), (" glassware and", "glass", "no_match"),
        (" high-quality glass", "glass", "unresolved"), (" high quality glass", "glass", "match"),
        (" candle wax", "candles", "unresolved"), (" a candle", "candles", "match"),
        (" the finest soaps in the", "soap", "unresolved"), (" fine soaps", "soap", "match"),
        (" perhaps soap", "soap", "unresolved"), (" ink", "ink", "match"), (" inkwells", "ink", "no_match"),
        (" a variety of things, including soap", "soap", "unresolved"), (" ocher", "ochre", "match"),
    ]
    bad = [(t, w, want, judge(t, w)) for t, w, want in cases if judge(t, w) != want]
    print("answer rule:", len(cases) - len(bad), "of", len(cases), "cases as declared")
    for b in bad:
        print("  MISMATCH", b)
    raise SystemExit(1 if bad else 0)

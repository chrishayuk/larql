"""GW-RELSPEC-1 model-free domain comparison: airports vs languages vs sports teams.

    gwrelspec_domains.py OUT_DIR

Tokenizer only. No model is loaded, no prompt is run, no entity is screened, and no split is assigned.

For each domain it records, against one frozen go/no-go rule (GO_RULE):
- the three relations and whether each phrase gives a 4-token A2/A3 window (2-token phrase) differing at
  slots 2-3 from the others;
- per relation: ground-truth source, single-token share, first-token distinctness (entity-unique vs shared),
  maximum answer-class share (base rate) and subject echo;
- the token-feasible pool after the frozen exclusions, against the minimum pool required.

Sources:
- airports: OurAirports (output/gw-relspec-1/feasibility-02, sha recorded there);
- languages: Unicode CLDR via babel (version recorded);
- sports teams: an authored list of the 124 NFL/NBA/MLB/NHL franchises and common abbreviations (recorded
  in the output as data). It is unverified and adequate only for a feasibility decision, never as ground truth.
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwtemplate_baseline_plan as bp  # noqa: E402

PHRASINGS = {"A2": "For {x}, the {rel} is", "A3": "{x}'s {rel} is"}

# Frozen go/no-go rule (written before the comparison was run).
GO_RULE = {
    "eligible_needed": {"fit": 45, "development": 15, "confirmation": 30},
    "conservative_eligibility_all_three_correct": 0.30,
    "min_token_feasible_pool": 300,  # (45+15+30)/0.30
    "per_relation": {
        "phrase_two_tokens": True,
        "recorded_ground_truth": True,
        "max_answer_class_share": 0.15,   # base rate for shared-answer relations
        "max_subject_echo_share": 0.10,   # after exclusions, the remaining echo must be below this
    },
    "at_least_one_target_entity_unique_first_token": True,
    "note": "A domain is ACCEPTED only if the pool after exclusions >= min_token_feasible_pool AND every relation "
            "meets the per-relation rules AND one target has entity-unique first tokens.",
}

TEAMS = {  # league: [(team full name, city as commonly named, abbreviation)]
    "NFL": [("Arizona Cardinals", "Glendale", "ARI"), ("Atlanta Falcons", "Atlanta", "ATL"), ("Baltimore Ravens", "Baltimore", "BAL"),
            ("Buffalo Bills", "Orchard Park", "BUF"), ("Carolina Panthers", "Charlotte", "CAR"), ("Chicago Bears", "Chicago", "CHI"),
            ("Cincinnati Bengals", "Cincinnati", "CIN"), ("Cleveland Browns", "Cleveland", "CLE"), ("Dallas Cowboys", "Arlington", "DAL"),
            ("Denver Broncos", "Denver", "DEN"), ("Detroit Lions", "Detroit", "DET"), ("Green Bay Packers", "Green Bay", "GB"),
            ("Houston Texans", "Houston", "HOU"), ("Indianapolis Colts", "Indianapolis", "IND"), ("Jacksonville Jaguars", "Jacksonville", "JAX"),
            ("Kansas City Chiefs", "Kansas City", "KC"), ("Las Vegas Raiders", "Las Vegas", "LV"), ("Los Angeles Chargers", "Inglewood", "LAC"),
            ("Los Angeles Rams", "Inglewood", "LAR"), ("Miami Dolphins", "Miami Gardens", "MIA"), ("Minnesota Vikings", "Minneapolis", "MIN"),
            ("New England Patriots", "Foxborough", "NE"), ("New Orleans Saints", "New Orleans", "NO"), ("New York Giants", "East Rutherford", "NYG"),
            ("New York Jets", "East Rutherford", "NYJ"), ("Philadelphia Eagles", "Philadelphia", "PHI"), ("Pittsburgh Steelers", "Pittsburgh", "PIT"),
            ("San Francisco 49ers", "Santa Clara", "SF"), ("Seattle Seahawks", "Seattle", "SEA"), ("Tampa Bay Buccaneers", "Tampa", "TB"),
            ("Tennessee Titans", "Nashville", "TEN"), ("Washington Commanders", "Landover", "WAS")],
    "NBA": [("Atlanta Hawks", "Atlanta", "ATL"), ("Boston Celtics", "Boston", "BOS"), ("Brooklyn Nets", "Brooklyn", "BKN"),
            ("Charlotte Hornets", "Charlotte", "CHA"), ("Chicago Bulls", "Chicago", "CHI"), ("Cleveland Cavaliers", "Cleveland", "CLE"),
            ("Dallas Mavericks", "Dallas", "DAL"), ("Denver Nuggets", "Denver", "DEN"), ("Detroit Pistons", "Detroit", "DET"),
            ("Golden State Warriors", "San Francisco", "GSW"), ("Houston Rockets", "Houston", "HOU"), ("Indiana Pacers", "Indianapolis", "IND"),
            ("Los Angeles Clippers", "Inglewood", "LAC"), ("Los Angeles Lakers", "Los Angeles", "LAL"), ("Memphis Grizzlies", "Memphis", "MEM"),
            ("Miami Heat", "Miami", "MIA"), ("Milwaukee Bucks", "Milwaukee", "MIL"), ("Minnesota Timberwolves", "Minneapolis", "MIN"),
            ("New Orleans Pelicans", "New Orleans", "NOP"), ("New York Knicks", "New York", "NYK"), ("Oklahoma City Thunder", "Oklahoma City", "OKC"),
            ("Orlando Magic", "Orlando", "ORL"), ("Philadelphia 76ers", "Philadelphia", "PHI"), ("Phoenix Suns", "Phoenix", "PHX"),
            ("Portland Trail Blazers", "Portland", "POR"), ("Sacramento Kings", "Sacramento", "SAC"), ("San Antonio Spurs", "San Antonio", "SAS"),
            ("Toronto Raptors", "Toronto", "TOR"), ("Utah Jazz", "Salt Lake City", "UTA"), ("Washington Wizards", "Washington", "WAS")],
    "MLB": [("Arizona Diamondbacks", "Phoenix", "ARI"), ("Atlanta Braves", "Atlanta", "ATL"), ("Baltimore Orioles", "Baltimore", "BAL"),
            ("Boston Red Sox", "Boston", "BOS"), ("Chicago Cubs", "Chicago", "CHC"), ("Chicago White Sox", "Chicago", "CWS"),
            ("Cincinnati Reds", "Cincinnati", "CIN"), ("Cleveland Guardians", "Cleveland", "CLE"), ("Colorado Rockies", "Denver", "COL"),
            ("Detroit Tigers", "Detroit", "DET"), ("Houston Astros", "Houston", "HOU"), ("Kansas City Royals", "Kansas City", "KC"),
            ("Los Angeles Angels", "Anaheim", "LAA"), ("Los Angeles Dodgers", "Los Angeles", "LAD"), ("Miami Marlins", "Miami", "MIA"),
            ("Milwaukee Brewers", "Milwaukee", "MIL"), ("Minnesota Twins", "Minneapolis", "MIN"), ("New York Mets", "New York", "NYM"),
            ("New York Yankees", "New York", "NYY"), ("Oakland Athletics", "Sacramento", "OAK"), ("Philadelphia Phillies", "Philadelphia", "PHI"),
            ("Pittsburgh Pirates", "Pittsburgh", "PIT"), ("San Diego Padres", "San Diego", "SD"), ("San Francisco Giants", "San Francisco", "SF"),
            ("Seattle Mariners", "Seattle", "SEA"), ("St. Louis Cardinals", "St. Louis", "STL"), ("Tampa Bay Rays", "St. Petersburg", "TB"),
            ("Texas Rangers", "Arlington", "TEX"), ("Toronto Blue Jays", "Toronto", "TOR"), ("Washington Nationals", "Washington", "WSH")],
    "NHL": [("Anaheim Ducks", "Anaheim", "ANA"), ("Boston Bruins", "Boston", "BOS"), ("Buffalo Sabres", "Buffalo", "BUF"),
            ("Calgary Flames", "Calgary", "CGY"), ("Carolina Hurricanes", "Raleigh", "CAR"), ("Chicago Blackhawks", "Chicago", "CHI"),
            ("Colorado Avalanche", "Denver", "COL"), ("Columbus Blue Jackets", "Columbus", "CBJ"), ("Dallas Stars", "Dallas", "DAL"),
            ("Detroit Red Wings", "Detroit", "DET"), ("Edmonton Oilers", "Edmonton", "EDM"), ("Florida Panthers", "Sunrise", "FLA"),
            ("Los Angeles Kings", "Los Angeles", "LAK"), ("Minnesota Wild", "Saint Paul", "MIN"), ("Montreal Canadiens", "Montreal", "MTL"),
            ("Nashville Predators", "Nashville", "NSH"), ("New Jersey Devils", "Newark", "NJD"), ("New York Islanders", "Elmont", "NYI"),
            ("New York Rangers", "New York", "NYR"), ("Ottawa Senators", "Ottawa", "OTT"), ("Philadelphia Flyers", "Philadelphia", "PHI"),
            ("Pittsburgh Penguins", "Pittsburgh", "PIT"), ("San Jose Sharks", "San Jose", "SJS"), ("Seattle Kraken", "Seattle", "SEA"),
            ("St. Louis Blues", "St. Louis", "STL"), ("Tampa Bay Lightning", "Tampa", "TBL"), ("Toronto Maple Leafs", "Toronto", "TOR"),
            ("Utah Hockey Club", "Salt Lake City", "UTA"), ("Vancouver Canucks", "Vancouver", "VAN"), ("Vegas Golden Knights", "Paradise", "VGK"),
            ("Washington Capitals", "Washington", "WSH"), ("Winnipeg Jets", "Winnipeg", "WPG")],
}


def main(out: Path) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists")
    tok = bp.tokenizer()

    def toks(s):
        return [tok.id_to_token(i) for i in tok.encode(s, add_special_tokens=False).ids]

    def phrase_check(phrases):
        t = {k: toks(v) for k, v in phrases.items()}
        two = {k: len(v) == 2 for k, v in t.items()}
        ks = list(t)
        pair = {f"{a}|{b}": (t[a][0] != t[b][0] and t[a][-1] != t[b][-1])
                for i, a in enumerate(ks) for b in ks[i + 1:] if two[a] and two[b]}
        return {"tokens": t, "two_tokens": two, "slots_2_3_differ_pairwise": pair}

    def subj_tokens(name):
        return {ph: set(toks(PHRASINGS[ph].split("{x}")[0] + name)) for ph in PHRASINGS}

    def relation_stats(ents, key):
        answers = [e[key] for e in ents if e.get(key)]
        first = [toks(" " + a)[0] for a in answers]
        cnt = collections.Counter(first)
        n = len(ents)
        echo = sum(1 for e in ents if e.get(key) and any(toks(" " + e[key])[0] in s for s in e["_subj"].values()))
        return {"with_ground_truth": len(answers), "single_token": sum(len(toks(" " + a)) == 1 for a in answers),
                "first_token_classes": len(cnt), "entity_unique_first_token": sum(1 for f in first if cnt[f] == 1),
                "max_answer_class_share": round(max(cnt.values()) / n, 3) if n else None,
                "top_classes": cnt.most_common(4), "subject_echo": echo, "subject_echo_share": round(echo / n, 3) if n else None}

    rep = {"schema": "larql.gwrelspec.domains.v1", "model_free": True, "go_rule": GO_RULE,
           "tokenizer_sha256": "sha256:" + bp.feas.TOKENIZER_SHA, "domains": {}}

    # ── airports (from feasibility-02) ──
    f2 = ROOT / "output/gw-relspec-1/feasibility-02"
    ap = [json.loads(line) for line in open(f2 / "entities.jsonl", encoding="utf-8")]
    pool = [e for e in ap if len(e["code_tokens"]) == 1 and not any(v["code"] or v["country"] for v in e["echo"].values())]
    for e in pool:
        e["_subj"] = subj_tokens(e["name"])
    city_ok = [e for e in pool if not any(v["city"] for v in e["echo"].values())]
    rep["domains"]["airports"] = {
        "source": json.loads((f2 / "feasibility.json").read_text())["source"],
        "relations": {"code": "OurAirports iata_code", "country": "OurAirports iso_country -> countries.csv name",
                      "city_served": "OurAirports municipality (often a suburb or the airport's own municipality; ambiguous)",
                      "opening_year": "no recorded ground truth"},
        "phrases": phrase_check({"code": " airport code", "country": " host country", "city_served": " city served",
                                 "opening_year": " opening year"}),
        "pool_single_token_code_no_code_or_country_echo": len(pool),
        "pool_derivability": dict(collections.Counter(e["derivability"] for e in pool)),
        "code": relation_stats(pool, "iata"),
        "country": relation_stats(pool, "country"),
        "city_served": relation_stats(pool, "city"),
        "pool_if_city_relation_used_no_city_echo": len(city_ok),
    }

    # ── languages (CLDR via babel) ──
    import babel
    from babel import Locale
    import babel.languages as BL
    en = Locale("en")
    codes = sorted(c for c in en.languages if len(c) == 2 and c.isalpha() and c.islower())
    terr_codes = [t for t in en.territories if t.isalpha() and len(t) == 2]
    official = collections.defaultdict(list)
    for t in terr_codes:
        for lang, info in BL.get_territory_language_info(t).items():
            if info.get("official_status") in ("official", "de_facto_official") and info.get("population_percent", 0) >= 50:
                official[lang].append(t)
    langs = []
    for c in codes:
        name = en.languages[c]
        terrs = official.get(c, [])
        country = en.territories[terrs[0]] if len(terrs) == 1 else None
        langs.append({"code": c, "name": name, "principal_country": country, "official_majority_territories": len(terrs),
                      "_subj": subj_tokens(name),
                      "code_prefix_of_name": re.sub("[^a-z]", "", name.lower()).startswith(c)})
    common_words = {"an", "as", "at", "be", "by", "do", "go", "he", "hi", "if", "in", "is", "it", "me", "my", "no", "of",
                    "oh", "ok", "on", "or", "so", "to", "up", "us", "we", "am", "id", "ha", "la", "ma", "pa", "na", "ne", "ta"}
    rep["domains"]["languages"] = {
        "source": {"cldr_via_babel": babel.__version__},
        "relations": {"iso_code": "CLDR ISO 639-1 (2-letter)", "principal_country": "unique territory where it is official with >=50% speakers (else none)",
                      "family": "NOT in CLDR: no recorded ground truth here"},
        "phrases": phrase_check({"iso_code": " language code", "principal_country": " main country", "family": " language family"}),
        "entities": len(langs),
        "iso_code": relation_stats(langs, "code"),
        "principal_country": relation_stats(langs, "principal_country"),
        "principal_country_unambiguous": sum(1 for e in langs if e["principal_country"]),
        "code_is_common_english_word": sum(1 for e in langs if e["code"] in common_words),
        "code_prefix_of_name": sum(e["code_prefix_of_name"] for e in langs),
    }

    # ── sports teams (authored) ──
    teams = []
    for lg, rows in TEAMS.items():
        for name, city, ab in rows:
            teams.append({"name": name, "city": city, "abbr": ab, "league": lg, "_subj": subj_tokens(name)})
    rep["domains"]["sports_teams"] = {
        "source": "authored list in this script (unverified)", "teams": {lg: [r[0] for r in rows] for lg, rows in TEAMS.items()},
        "relations": {"abbreviation": "authored", "home_city": "authored (stadium city where it differs)", "league": "authored"},
        "phrases": phrase_check({"abbreviation": " team abbreviation", "home_city": " home city", "league": " sports league"}),
        "entities": len(teams),
        "abbreviation": relation_stats(teams, "abbr"),
        "home_city": relation_stats(teams, "city"),
        "league": relation_stats(teams, "league"),
        "abbreviation_shared_across_leagues": sum(c > 1 for c in collections.Counter(t["abbr"] for t in teams).values()),
    }

    # ── apply the go rule ──
    def verdict(d, pool_n, rels, unique_target):
        why = []
        if pool_n < GO_RULE["min_token_feasible_pool"]:
            why.append(f"pool {pool_n} < {GO_RULE['min_token_feasible_pool']}")
        for r in rels:
            st = d.get(r)
            if not d["phrases"]["two_tokens"].get(r, False):
                why.append(f"{r}: phrase not 2 tokens")
            if st is None:
                why.append(f"{r}: no recorded ground truth")
                continue
            if st["max_answer_class_share"] is not None and st["max_answer_class_share"] > GO_RULE["per_relation"]["max_answer_class_share"] and r != unique_target:
                why.append(f"{r}: base rate {st['max_answer_class_share']} > {GO_RULE['per_relation']['max_answer_class_share']}")
            if st["subject_echo_share"] is not None and st["subject_echo_share"] > GO_RULE["per_relation"]["max_subject_echo_share"]:
                why.append(f"{r}: subject echo {st['subject_echo_share']}")
        u = d.get(unique_target)
        if not u or u["entity_unique_first_token"] < GO_RULE["min_token_feasible_pool"]:
            why.append(f"{unique_target}: entity-unique first tokens {u and u['entity_unique_first_token']}")
        return {"accepted": not why, "reasons": why}

    a = rep["domains"]["airports"]
    a["verdict_code_country_city"] = verdict(a, len(pool), ["code", "country", "city_served"], "code")
    a["verdict_code_country_city_no_city_echo_subset"] = verdict(a, len(city_ok), ["code", "country"], "code") | {
        "note": "city relation stats on the full pool are echo-dominated; on the no-echo subset the pool size decides"}
    lg = rep["domains"]["languages"]
    lg["verdict"] = verdict(lg, lg["entities"], ["iso_code", "principal_country", "family"], "iso_code")
    st = rep["domains"]["sports_teams"]
    st["verdict"] = verdict(st, st["entities"], ["abbreviation", "home_city", "league"], "abbreviation")
    out.mkdir(parents=True)
    for d in (pool, langs, teams):
        for e in d:
            e.pop("_subj", None)
    (out / "domains.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=list) + "\n")
    print(json.dumps({k: {kk: v for kk, v in d.items() if kk.startswith("verdict")} for k, d in rep["domains"].items()}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

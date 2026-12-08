#!/usr/bin/env python3
"""GRAPH-ADDR-0 G7: annotation-only snapshot of a candidate people domain from Wikidata.

Reads public annotations only. Runs no model and reads no activation or experiment file.
Writes snapshot.json (people, and their values for a fixed property list) beside this script.
"""
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = "domain-feasibility-check/0.1 (research script)"
MIN_SITELINKS = 60
PEOPLE_PER_OCCUPATION = 60
BATCH = 60
PAUSE_SECONDS = 2.0
RETRIES = 4

# Broad, well-separated occupations; deceased people only (date of death present).
OCCUPATIONS = {
    "Q169470": "physicist", "Q170790": "mathematician", "Q593644": "chemist",
    "Q11063": "astronomer", "Q36834": "composer", "Q1028181": "painter",
    "Q6625963": "novelist", "Q49757": "poet", "Q4964182": "philosopher",
    "Q42973": "architect", "Q1281618": "sculptor", "Q214917": "playwright",
    "Q11900058": "explorer", "Q188094": "economist", "Q39631": "physician",
    "Q864503": "biologist",
}
# Candidate relations with a person as subject. Sensitive attributes are deliberately absent.
PROPERTIES = {
    "P106": "occupation", "P27": "citizenship", "P19": "birthplace", "P20": "deathplace",
    "P569": "birth_date", "P570": "death_date", "P1412": "language", "P103": "native_language",
    "P101": "field", "P69": "educated_at", "P108": "employer", "P166": "award",
    "P135": "movement", "P119": "burial_place", "P800": "notable_work", "P737": "influenced_by",
}


def sparql(query):
    url = ENDPOINT + "?" + urllib.parse.urlencode({"query": query})
    request = urllib.request.Request(
        url, headers={"Accept": "application/sparql-results+json", "User-Agent": USER_AGENT})
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.load(response)["results"]["bindings"]
        except Exception as error:  # service is rate limited and sometimes returns 502
            print(f"  retry {attempt + 1}: {error}", file=sys.stderr)
            time.sleep(PAUSE_SECONDS * (attempt + 2))
    raise SystemExit("query failed after retries")


def main():
    people = {}
    for qid, name in OCCUPATIONS.items():
        rows = sparql(f"""
SELECT ?p ?pLabel ?sl WHERE {{
  ?p wdt:P106 wd:{qid}; wdt:P31 wd:Q5; wdt:P570 ?dod; wikibase:sitelinks ?sl .
  FILTER(?sl >= {MIN_SITELINKS})
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}} ORDER BY DESC(?sl) LIMIT {PEOPLE_PER_OCCUPATION}""")
        for row in rows:
            pid = row["p"]["value"].rsplit("/", 1)[1]
            people.setdefault(pid, {"label": row["pLabel"]["value"],
                                    "sitelinks": int(row["sl"]["value"]), "selected_via": []})
            people[pid]["selected_via"].append(name)
        print(f"{name}: {len(rows)} (total {len(people)})", file=sys.stderr)
        time.sleep(PAUSE_SECONDS)

    ids = sorted(people)
    props = " ".join(f"wdt:{p}" for p in PROPERTIES)
    for start in range(0, len(ids), BATCH):
        chunk = " ".join(f"wd:{i}" for i in ids[start:start + BATCH])
        rows = sparql(f"""
SELECT ?p ?prop ?v ?vLabel WHERE {{
  VALUES ?p {{ {chunk} }} VALUES ?prop {{ {props} }}
  ?p ?prop ?v .
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}""")
        for row in rows:
            pid = row["p"]["value"].rsplit("/", 1)[1]
            prop = PROPERTIES[row["prop"]["value"].rsplit("/", 1)[1]]
            value = row["v"]["value"].rsplit("/", 1)[-1]
            label = row.get("vLabel", {}).get("value", value)
            people[pid].setdefault("values", {}).setdefault(prop, {})[value] = label
        print(f"values {start + len(ids[start:start + BATCH])}/{len(ids)}", file=sys.stderr)
        time.sleep(PAUSE_SECONDS)

    snapshot = {"source": ENDPOINT, "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "min_sitelinks": MIN_SITELINKS, "occupations": OCCUPATIONS,
                "properties": PROPERTIES, "people": people}
    body = json.dumps(snapshot, sort_keys=True, ensure_ascii=False, indent=1).encode()
    out = Path(__file__).with_name("snapshot.json")
    out.write_bytes(body)
    print(f"{out.name} people={len(people)} sha256={hashlib.sha256(body).hexdigest()}")


if __name__ == "__main__":
    main()

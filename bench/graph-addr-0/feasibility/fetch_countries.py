#!/usr/bin/env python3
"""GRAPH-ADDR-0 annotation-only snapshot of the country domain from Wikidata.

Reads public annotations only. Runs no model and reads no activation or experiment file.
Writes countries_snapshot.json (countries, and their values for a fixed property list) beside this script.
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
BATCH = 60
PAUSE_SECONDS = 2.0
RETRIES = 4

# Candidate relations with a country as subject. Office holders are left out: they are living people
# and change over time. Religion and ethnic group are left out deliberately.
PROPERTIES = {
    "P36": "capital", "P38": "currency", "P37": "official_language", "P30": "continent",
    "P122": "government_form", "P85": "anthem", "P78": "internet_domain", "P474": "calling_code",
    "P1622": "driving_side", "P421": "time_zone", "P47": "borders", "P610": "highest_point",
    "P1589": "lowest_point", "P194": "legislature", "P1304": "central_bank", "P2853": "plug_type",
    "P463": "member_of", "P571": "inception", "P209": "highest_court", "P2936": "language_used",
    "P206": "body_of_water", "P163": "flag", "P237": "coat_of_arms", "P832": "public_holiday",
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
    rows = sparql("""
SELECT ?p ?pLabel ?sl WHERE {
  ?p wdt:P31 wd:Q3624078; wikibase:sitelinks ?sl .
  FILTER NOT EXISTS { ?p wdt:P576 ?end }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}""")
    people = {}
    for row in rows:
        pid = row["p"]["value"].rsplit("/", 1)[1]
        people[pid] = {"label": row["pLabel"]["value"], "sitelinks": int(row["sl"]["value"])}
    print(f"countries: {len(people)}", file=sys.stderr)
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
                "properties": PROPERTIES, "countries": people}
    body = json.dumps(snapshot, sort_keys=True, ensure_ascii=False, indent=1).encode()
    out = Path(__file__).with_name("countries_snapshot.json")
    out.write_bytes(body)
    print(f"{out.name} countries={len(people)} sha256={hashlib.sha256(body).hexdigest()}")


if __name__ == "__main__":
    main()

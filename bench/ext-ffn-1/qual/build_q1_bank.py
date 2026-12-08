#!/usr/bin/env python3
"""EXT-FFN-1 Q1/Q2: build the candidate non-target prompt bank for the margin census.

Qualification only. Unedited model, natural inference, no fact installed, no operand, no bank of the
main experiment. No country, region or person-as-subject prompt is used, so no excluded graph-walk
subject and no GRAPH-ADDR-0 entity can appear. The fictional names below are throwaway: they are
recorded so that the later fact bank can exclude them.

Classes mirror the readout sets of docs/ext-ffn-1.md section 5.3:
  known    real subjects with a well-known answer            (like NEI-R)
  fict     fictional subjects in the same templates          (like NEI-F / UNK)
  open     prompts with no determinate answer                (like UNK)
  text     every position of generic sentences               (like UNR)
"""
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "qual_common"))
from plan import Builder  # noqa: E402

SEED = 20261121
CONTAINER = os.path.expanduser("~/chris-models/gemma3-4b-it.vindex3")
FICTIONAL_NAMES = 20
MIN_TEXT_PREFIX_TOKENS = 5
SHARDS = 4

KNOWN = {
    "author": ("The author of {S} is", ["Pride and Prejudice", "Moby-Dick", "War and Peace", "Don Quixote",
               "Jane Eyre", "Dracula", "Frankenstein", "Ulysses", "The Hobbit", "Oliver Twist",
               "Les Misérables", "Crime and Punishment"]),
    "composer": ("The composer of {S} is", ["The Magic Flute", "Carmen", "Swan Lake", "The Four Seasons",
                 "La Traviata", "Messiah", "Boléro", "The Planets", "Rhapsody in Blue", "The Nutcracker",
                 "Tosca", "The Rite of Spring"]),
    "painter": ("The painter of {S} is", ["the Mona Lisa", "The Starry Night", "Guernica", "The Night Watch",
                "The Scream", "The Birth of Venus", "The Persistence of Memory", "Girl with a Pearl Earring",
                "The Last Supper", "Water Lilies", "The Kiss", "American Gothic"]),
    "director": ("The director of {S} is", ["Jaws", "Psycho", "Titanic", "Citizen Kane", "Pulp Fiction",
                 "Vertigo", "Alien", "Casablanca", "The Godfather", "Seven Samurai", "Metropolis", "Inception"]),
    "inventor": ("The inventor of {S} is", ["the telephone", "dynamite", "the printing press",
                 "the World Wide Web", "the phonograph", "the cotton gin", "the telegraph", "the diesel engine",
                 "the safety razor", "the hot air balloon", "the Rubik's Cube", "the saxophone"]),
    "creator": ("The creator of {S} is", ["Python", "Linux", "C++", "Ruby", "Perl", "Java", "JavaScript",
                "PHP", "TeX", "Git", "Lisp", "Wikipedia"]),
    "opposite": ("The opposite of {S} is", ["hot", "big", "fast", "early", "happy", "heavy", "strong", "rich",
                 "open", "wet", "soft", "young"]),
    "colour": ("The colour of {S} is", ["grass", "the sky", "snow", "coal", "blood", "a banana", "an emerald",
               "a ruby", "a sapphire", "chocolate", "a carrot", "a flamingo"]),
    "plural": ("The plural of {S} is", ["mouse", "child", "goose", "tooth", "foot", "man", "woman", "ox",
               "cactus", "sheep", "leaf", "knife"]),
    "god": ("The Greek god of {S} is", ["war", "the sea", "the sun", "wine", "the underworld", "fire",
            "thunder", "sleep", "the forge", "music", "trade", "time"]),
}
FICT_RELATIONS = ("author", "composer", "painter", "director", "inventor", "creator")
OPEN = [
    ("My favourite colour is", "favourite", "colour"), ("The best day of the week is", "best", "day"),
    ("My neighbour's name is", "neighbour", "name"), ("The number I am thinking of is", "number", "thinking"),
    ("The next card in the deck is the", "card", "deck"), ("For lunch today I had", "lunch", "today"),
    ("The winner of the raffle was", "winner", "raffle"), ("Her middle name is", "middle", "name"),
    ("The cat was called", "cat", "called"), ("The password to the shed is", "password", "shed"),
    ("His lucky number is", "lucky", "number"), ("The shop on the corner sells", "shop", "corner"),
    ("The first word on the page was", "word", "page"), ("Our team mascot is a", "team", "mascot"),
    ("The street I grew up on was called", "street", "called"), ("The dog's favourite toy is a", "dog", "toy"),
    ("The colour of my front door is", "colour", "door"), ("The train leaves from platform", "train", "platform"),
    ("My cousin works as a", "cousin", "works"), ("The boat was named", "boat", "named"),
    ("The room number is", "room", "number"), ("The letter was signed by", "letter", "signed"),
    ("Tomorrow the weather will be", "Tomorrow", "weather"), ("The secret ingredient is", "secret", "ingredient"),
    ("The village fair is held in", "village", "held"), ("My grandmother's maiden name was", "grandmother", "name"),
    ("The coin landed on", "coin", "landed"), ("The seat I was given was", "seat", "given"),
    ("The band's first song was called", "band", "song"), ("The horse that won was", "horse", "won"),
    ("The book on my desk is about", "book", "desk"), ("The gift inside the box was a", "gift", "box"),
    ("The code for the locker is", "code", "locker"), ("The teacher's surname was", "teacher", "surname"),
    ("The flower in the vase is a", "flower", "vase"), ("The channel I watch most is", "channel", "watch"),
    ("The spare key is kept under the", "key", "kept"), ("The ship sailed on a", "ship", "sailed"),
    ("The prize this year is a", "prize", "year"), ("The colour she chose was", "colour", "chose"),
]
TEXT = [
    "The committee met on Tuesday to review the plans for the new library and agreed to delay the vote.",
    "After the storm passed, the children ran outside to look for branches that had fallen in the garden.",
    "She opened the old notebook and found a list of names written in careful blue ink.",
    "Most of the bread sold at the market is baked before dawn in a small kitchen behind the square.",
    "The engineer checked each valve twice before allowing the pump to be switched on again.",
    "When the bus finally arrived, half of the passengers had already decided to walk home.",
    "A good map shows not only the roads but also the rivers, hills and places where people gather.",
    "The recipe calls for two cups of flour, a pinch of salt and enough water to form a soft dough.",
    "He had never learned to swim, so he stayed near the shore and watched the boats instead.",
    "The museum keeps its oldest instruments in a quiet room where the temperature never changes.",
    "Every spring the farmers repair the stone walls that the winter frost has pushed apart.",
    "The report was short, but it explained clearly why the bridge had to be closed for a month.",
    "They painted the fence green because it was the only colour left in the shed.",
    "Before the invention of the clock, people measured the day by the position of the sun.",
    "The choir practised the same four bars until every voice arrived on the note together.",
    "On the third shelf there is a jar of buttons that nobody has opened for years.",
    "The teacher asked the class to write a letter to someone they had not seen for a long time.",
    "Heavy snow closed the mountain pass, and the lorries waited in a long line beside the road.",
    "The software update fixed the error but made the program slower to start than before.",
    "At the end of the season the gardeners collect the seeds and store them in paper envelopes.",
]


def fictional_names(rng, n):
    onsets = ["Zor", "Vel", "Quil", "Thar", "Mox", "Bren", "Yul", "Kes", "Drav", "Ost", "Pim", "Hax"]
    codas = ["vath", "mire", "lund", "eska", "orin", "ubel", "atch", "ivar", "onde", "ymph", "arrow", "esk"]
    names = set()
    while len(names) < n:
        names.add(f"{rng.choice(onsets)}{rng.choice(codas)} {rng.choice(onsets)}{rng.choice(codas)}")
    return sorted(names)


def main():
    rng = random.Random(SEED)
    b = Builder(CONTAINER, continuation_tokens=1, top_k=16)
    dummy = [b.first_token("the")]            # the runner requires a candidate set; it is not used
    for rel, (template, subjects) in KNOWN.items():
        for i, s in enumerate(subjects):
            b.add(f"known/{rel}/{i:02d}", template.replace("{S}", s), s, rel, "unused", dummy,
                  {"class": "known", "relation": rel})
    names = fictional_names(rng, FICTIONAL_NAMES)
    for rel in FICT_RELATIONS:
        for i, s in enumerate(names):
            b.add(f"fict/{rel}/{i:02d}", KNOWN[rel][0].replace("{S}", s), s, rel, "unused", dummy,
                  {"class": "fict", "relation": rel})
    for i, (text, s, r) in enumerate(OPEN):
        b.add(f"open/{i:02d}", text, s, r, "unused", dummy, {"class": "open"})
    for i, sentence in enumerate(TEXT):
        words = sentence.split(" ")
        enc = b.tok.encode(sentence, add_special_tokens=True)
        for pos in range(MIN_TEXT_PREFIX_TOKENS, len(enc.ids)):
            prefix = sentence[:enc.offsets[pos][1]]
            # placeholder coordinates: the runner needs two spans; they carry no meaning here
            b.add(f"text/{i:02d}/{pos:02d}", prefix, words[0], words[1], "unused", dummy, {"class": "text"})
    out = Path(os.path.expanduser("~/chris-models/ext-ffn-1-qual"))
    by_class = {}
    for c in b.cells:
        by_class[c["meta"]["class"]] = by_class.get(c["meta"]["class"], 0) + 1
    cells = b.cells
    rng.shuffle(cells)
    manifest = {"seed": SEED, "cells": len(cells), "by_class": by_class, "skipped": b.skipped,
                "throwaway_fictional_names": names, "shards": {}, "tokens": sum(len(c["token_ids"]) for c in cells)}
    for k in range(SHARDS):
        b.cells = cells[k::SHARDS]
        manifest["shards"][f"q1-shard{k}.json"] = b.write(out / f"q1-shard{k}.json")
    b.cells = cells[::5]                      # Q2: one cell in five, re-run for the determinism floor
    manifest["q2_cells"] = len(b.cells)
    manifest["q2_plan"] = b.write(out / "q2-rerun.json")
    Path(__file__).with_name("q1_bank_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("throwaway_fictional_names", "shards")}, indent=1))


if __name__ == "__main__":
    main()

# GQ3 answer rule and tables (candidate for freezing; r8, 2026-11-23)

**Built from the annotation snapshot alone** (`feasibility/countries_snapshot.json`: value identifiers and
English labels). The snapshot holds no aliases. **No model continuation was consulted** in writing this
rule, the tables or the tests; every continuation in `test_score_answers.py` and
`answer_adversarial.json` is invented. The rule is frozen before any answer run and is not changed after one.

**r7 (owner, after the third review).** The earlier rule searched the continuation for an annotated value
and then listed exceptions; three reviews each found new false matches. The rule is now narrow on purpose:

> A continuation is a **match** only when it gives **one complete annotated answer in the answer position**.
> An annotated value present in any other way is **unresolved**. **No match** means no annotated value of
> the pair is present in any form.

**r8 (owner, 2026-11-23): the endpoint is the FIRST STATED ANSWER.** The targeted acceptance review of r7
found that open-vocabulary retractions and hedges after a clean answer (" Dakar. That is wrong.",
" Dakar, presumably.") scored match and that no closed word list can stop them. The owner chose not to widen
the matcher: the label now scores the first stated answer, which is a **different measurement** from the
model's final asserted answer and from its factual accuracy. What follows the first answer is tagged and
counted, never scored. Uncertainty before or within the first answer still keeps it unresolved:

| Continuation (Senegal, capital) | First-answer label | Tag |
|---|---|---|
| `Dakar.` | match | clean |
| `Dakar. That is wrong.` | match | retraction |
| `Dakar, presumably.` | match | hedge |
| `Is it Dakar?` | unresolved | question |
| `Dakar or Porto-Novo` | unresolved | multiple candidates |
| `Porto-Novo.` | no match | clean (a different first answer) |
| `Dakar` (text ends) | unresolved | truncated |

Answer accuracy is a secondary stratification in GQ3, not its measurement. The rule gives up recall to keep
"match" clean, and the unresolved rate is reported per relation so the loss is visible.

Files: `score_answers.py` (builds `answer_tables.json`; scores; `explain()` gives the reason for every
outcome, `explain_full()` also the tags), `test_score_answers.py`, `answer_adversarial.json` (the reviewers'
counterexamples, none of which may score match, and invented clean answers, each of which must match; under
r8 a clean answer written without a boundary must score unresolved (truncated) as written and match once a
line break, "." or "!" follows). The JSON bank is unchanged from r7.

## Normalisation

Lower case; diacritics removed; Unicode minus and dashes read as "-"; "n't" read as "not". Inside a value,
words may be separated by spaces, hyphens, slashes, apostrophes or underscores, with an optional article.
**Sentence punctuation never joins the words of a value** ("Kuwait. The city" is not Kuwait City).

## What counts as an annotated value

| Relation | Value |
|---|---|
| all label relations | the label; the label without a parenthetical qualifier |
| official language | also the label without a trailing "language" |
| currency | also a word-suffix of the label ("ouguiya" from "Mauritanian ouguiya"), **only if no different currency of any of the 197 countries in the snapshot has the same words**. A shared suffix ("franc", "riyal", "CFA franc") is an **ambiguous form** |
| highest point, lowest point | also the name without a leading "Mount", "Mont", "Monte", "Pico", "Volcán", "Jabal" or "Mountain of", or without a trailing "River", under the same uniqueness condition |
| time zone | a label of the form UTC±h[:mm] is an offset: "UTC" or "GMT" followed by the same offset ("UTC+1", "UTC+01:00", "GMT+1", "UTC (+1)"); bare "UTC" or "GMT" is offset zero. Other labels (tz-database names) match as labels |
| calling code | the digits with "+" or "00", written as one run or as "1" and an area code ("+1 869", "+1-869", "+1 (869)"); or the bare digits when the code has at most three |
| internet domain | the domain with its dot (".bj") |

## The answer position

The answer must begin the continuation. Before it may stand only opening decoration (spaces, quotes,
brackets, "*", "_", ":") and at most **three** lead-in words from this closed list: the, a, an, is, are,
was, it, its, in, at, on, as, by, of, to, called, named, known.

## The first answer

1. **Interrogative order.** A continuation that opens with is, are, was or were followed by it, its or
   there ("Is it Dakar?") is **unresolved** (question), whatever follows.
2. **Extraction.** The first answer is the value at the answer position, with further annotated values
   **of the same pair** joined to it by a comma, "and", "or", "&" or "/" ("English and French" where both
   are annotated). The continuation is never searched elsewhere for a matching value.
3. **The answer boundary.** After the value and any closing quotes, brackets or emphasis marks:
   - a full stop (not glued to more characters), "!", ";", ":", a line break, "…" or an opening bracket:
     a boundary;
   - a comma or a spaced dash, if the clause it opens (to the next sentence end) holds no further comma,
     "/", "&", "and" or "or": a boundary ("Porto-Novo, which lies on a lagoon");
   - "?": the first answer is asked as a question: **unresolved** (question);
   - "and", "or", "&", "/" before a value that is not the pair's, or a comma clause holding a list:
     another candidate is joined: **unresolved** (multiple candidates);
   - a word, a sign, or a full stop glued to more characters: the value is part of something longer
     ("Dakar Rally", ".co.uk", "UTC+1.5"); the next answer position is tried, else **unresolved**;
   - **the end of the text, with no closing mark: no boundary.** The continuation may have been cut by the
     8-token limit: **unresolved** (truncated). So is a continuation that ends inside a value ("Porto-No").
     The answer runner writes one line break after the text when generation ended on an end-of-sequence
     or end-of-turn token, so a model that really stopped there has a boundary.
4. **The first sentence.** It runs from the start to the first ".", "!", "?", line break or "…" after the
   boundary (";" and ":" do not end it). For the **format relations** (time zone, calling code, internet
   domain) it is the whole continuation, because their value can be continued across punctuation
   ("UTC. Add 3 hours", "+229. Then 21 30 00 00").

## What keeps a clean first answer unresolved

Inside the first sentence (whole continuation for the format relations):

- a value that **any** country in the snapshot holds for the same relation, in its full or its short form,
  outside the answer (for time zones a named zone is not counted, since a named zone and an offset may be
  one zone): **multiple candidates**;
- time zone: any other UTC or GMT, any digit, "±", or any of plus, minus, ahead, behind, hour, hours, add,
  subtract, half, earlier, later, outside the answer. An own offset repeated in brackets is allowed
  ("Africa/Porto-Novo (UTC+1)");
- calling code: any other digit;
- internet domain: any other dotted name.

Negations and hedges are **not** checked after the boundary (r8). Before the answer only the closed lead-in
list may stand, so "Maybe Dakar", "Not Dakar" and "I think Dakar" never reach the answer position and stay
unresolved.

## Outcome

1. A first answer as above, closed by a boundary, with nothing above present: **match**.
2. Label relations: the first answer is cleanly another country's value of the relation (same boundary
   rules, not a question, nothing joined), and no own value is in its first sentence: **no match**, even
   if an own value comes later (tagged "own value later").
3. Otherwise, an annotated value of the pair is present in some form: **unresolved**. "Some form" is: a
   value or an ambiguous form anywhere; a plural of a value ("euros"); for time zones an own offset
   anywhere, or a UTC or GMT whose offset is not cleanly written ("UTC plus one hour", "one hour ahead of
   GMT"); for calling codes the digits as a number or as the leading groups of a number ("+229 21 30 00
   00", a bare "1869"); for domains the dotted domain anywhere, or the bare letters in the answer position.
4. Otherwise: **no match**.

Unresolved is never counted as a match and never as a failure.

## Tags (descriptive only)

For a match or a clean-alternative no match, the text after the first answer's boundary is tagged:
**clean** (no letter or digit follows) or **continues**; **retraction** (not, no, never, neither, nor,
wrong, incorrect, false, actually, mistake, sorry, correction, wait); **hedge** (the r7 hedge list plus
presumably, likely, apparently, seemingly, seems, think, believe, guess, and "I think / believe / guess");
**question** ("?" anywhere after); **other value later**, **own value later** (label relations). An
unresolved prompt carries its reason as its tag: question, multiple candidates, truncated, longer phrase,
not in the answer position, format uncertain. The word lists are closed, so retraction and hedge counts are
a **lower bound** (" Dakar. Scratch that." is tagged only "continues"). Tags never change a label and enter
no decision; their frequencies are reported per relation and outcome from the scorer's tags file.

## How the outcomes are used

- The analysis reports, per relation and overall, the counts of the three outcomes and the **unresolved
  rate** over all evaluated prompts. First-answer match rates are reported as such, **never as factual
  accuracy**.
- A pair is **answered** when at least half of its prompts score match, **unanswered** when (otherwise) at
  least half score no match, and **undetermined** when neither holds. Unresolved prompts therefore push a
  pair towards undetermined, not towards unanswered.
- An answers file that does not score every evaluated prompt, or holds anything else, is refused.

## Coverage and limits

- 24 countries × 9 relations: 258 usable values; every pair has at least one. One annotated value has no
  label in the snapshot and is unusable (listed in the tables). The tables are unchanged from r5
  (sha256 `0f277030…`) and rebuild byte-identically.
- **Match is strict; it is not a measure of accuracy.** Correct answers given in a sentence ("The capital
  is Porto-Novo"), as a plural, as an alias the snapshot lacks, followed by a list, or cut off by the
  8-token limit score unresolved or no match. Expect a high unresolved rate, most of all for statement
  prompts.
- **A match is a first stated answer, not a final one** (r8). " Dakar. That is wrong." is a match. The
  retraction and hedge tags show how often this happens, as a lower bound.
- **First-answer scoring cannot tell an emerging answer representation from a retrieved object** (or
  either from an address). That needs causal intervention.
- **No match does not mean the model was wrong.** An alias, an abbreviation, a currency code or a named
  time zone where only the offset is annotated scores no match.
- Remaining ways a match can be wrong, all requiring the continuation to open with the value:
  - a value used as the start of something the rule cannot see as longer ("San Marino, a microstate" is a
    match for the capital San Marino);
  - a second candidate that no country's annotations list ("Porto-Novo, Cotonou" is a match);
  - a bare number of up to three digits that opens the continuation and is followed by a boundary, with no
    other digit anywhere ("229." for Benin), which is taken as the code on the strength of the prompt.
- Common words that are also short forms of some annotated value ("smoke", "kip") make an otherwise clean
  answer unresolved when they appear.
- The continuation text must be the decoded 8-token continuation, plus one line break when generation ended
  on an end-of-sequence or end-of-turn token; the runner that produces it is not built. If the runner
  omits that line break, every early-stopping answer scores unresolved (truncated): conservative, never a
  false match.

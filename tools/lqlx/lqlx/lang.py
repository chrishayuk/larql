"""The experimental statement grammar.

Statements are one of two kinds, and the executor keeps them apart:

- observational: read the model and captures, produce evidence artifacts
  (`DEFINE FEATURE`, `DEFINE DIRECTION`, `COMPARE`, `FIND WRITERS`, `MEASURE`,
  `MEASURE CHANGE`, `DESCRIBE`, `SHOW`);
- transformational: produce or check an executable model
  (`BEGIN PATCH`, `REMOVE DIRECTION`, `COMPILE`, `END PATCH`, `VERIFY`).

The parser refuses anything it does not recognise, including an unknown
clause inside a known statement. Nothing is ignored.
"""

import re

OBSERVATIONAL = "observational"
TRANSFORMATIONAL = "transformational"

_TOKEN = re.compile(
    r"\s*(?:(?P<comment>--[^\n]*)|(?P<string>'[^']*')|(?P<number>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
    r"|(?P<word>[A-Za-z_][A-Za-z0-9_.]*)|(?P<punct>[;,()=]))"
)


class ParseError(Exception):
    pass


def tokenize(text):
    tokens, position = [], 0
    while position < len(text):
        if text[position:].strip() == "":
            break
        match = _TOKEN.match(text, position)
        if not match:
            raise ParseError(f"cannot read the input at: {text[position:position + 30]!r}")
        position = match.end()
        if match.group("comment"):
            continue
        for kind in ("string", "number", "word", "punct"):
            value = match.group(kind)
            if value is not None:
                tokens.append((kind, value[1:-1] if kind == "string" else value))
    return tokens


class _Cursor:
    def __init__(self, tokens, dialect=None):
        self.tokens = tokens
        self.at = 0
        self.grouped_measures = dialect != DIALECT_LAB2
        self.planning = dialect in PLANNING or dialect is None

    def peek(self):
        return self.tokens[self.at] if self.at < len(self.tokens) else (None, None)

    def done(self):
        return self.at >= len(self.tokens)

    def is_word(self, *words):
        kind, value = self.peek()
        return kind == "word" and value.upper() in words

    def take_word(self, *words):
        if self.is_word(*words):
            self.at += 1
            return self.tokens[self.at - 1][1].upper()
        return None

    def expect_words(self, *words):
        for word in words:
            if not self.take_word(word):
                raise ParseError(f"expected {word}, found {self._found()}")

    def expect(self, kind, what):
        found_kind, value = self.peek()
        if found_kind != kind:
            raise ParseError(f"expected {what}, found {self._found()}")
        self.at += 1
        return value

    def expect_punct(self, mark):
        kind, value = self.peek()
        if kind != "punct" or value != mark:
            raise ParseError(f"expected {mark!r}, found {self._found()}")
        self.at += 1

    def _found(self):
        kind, value = self.peek()
        return "the end of the statement" if kind is None else repr(value)

    def integer(self, what):
        text = self.expect("number", what)
        if not re.fullmatch(r"\d+", text):
            raise ParseError(f"{what} must be a non-negative integer, found {text!r}")
        return int(text)

    def end(self):
        if not self.done():
            raise ParseError(f"unexpected {self._found()}")


NOUNS = ("FEATURE", "DIRECTION")
#: Language versions. A lab root is pinned to one; an older dialect does not
#: know the clauses added after it and refuses them like any unknown clause.
DIALECT_LAB2 = "lab2"
DIALECT_LAB3 = "lab3"
DIALECT_LAB4 = "lab4"
DIALECT_LAB5 = "lab5"
DIALECTS = (DIALECT_LAB2, DIALECT_LAB3, DIALECT_LAB4, DIALECT_LAB5)
LATEST = DIALECT_LAB5
#: Dialects whose patches may hold several ops on one tensor (disjoint columns).
MULTI_OP = (DIALECT_LAB4, DIALECT_LAB5)
#: Dialects with the planning statements: MEASURE EXPERIMENT, PREVIEW, ROLLBACK PATCH.
PLANNING = (DIALECT_LAB5,)
METRICS = {
    "compare": ("COSINE", "PROJECTION"),
    "change": ("TARGET", "ORTHOGONAL_NORM", "TOTAL_NORM"),
}


def _named(cursor):
    """`FEATURE '<name>'` or `DIRECTION '<name>'`: the noun is checked against the artifact."""
    noun = cursor.take_word(*NOUNS)
    if noun is None:
        raise ParseError(f"expected FEATURE or DIRECTION, found {cursor._found()}")
    return {"noun": noun, "name": cursor.expect("string", "a name")}


def _metrics(cursor, family):
    cursor.expect_words("METRICS")
    allowed = METRICS[family]
    chosen = []
    while True:
        metric = cursor.take_word(*allowed)
        if metric is None:
            raise ParseError(f"expected one of {', '.join(allowed)}, found {cursor._found()}")
        if metric in chosen:
            raise ParseError(f"metric {metric} is listed twice")
        chosen.append(metric)
        if cursor.peek() != ("punct", ","):
            return chosen
        cursor.at += 1


def _model_ref(cursor):
    """`VINDEX '<name>'` or `MODEL '<name>'`: either names a base model or a compiled vindex."""
    if not cursor.take_word("VINDEX", "MODEL"):
        raise ParseError(f"expected VINDEX or MODEL, found {cursor._found()}")
    return cursor.expect("string", "a model or vindex name")


def _predicate(cursor):
    cursor.expect_words("WHERE")
    field = cursor.expect("word", "a field name")
    cursor.expect_punct("=")
    return [field, cursor.expect("string", "a quoted value")]


def _tensor_site(cursor):
    """`<tensor> AT LAYER <n>`."""
    tensor = cursor.expect("word", "a tensor name")
    cursor.expect_words("AT", "LAYER")
    return tensor, cursor.integer("a layer number")


def _define_feature(cursor):
    cursor.expect_words("FEATURE")
    stmt = {"op": "define_feature", "kind": OBSERVATIONAL, "name": cursor.expect("string", "a feature name")}
    cursor.expect_words("FROM", "CAPTURE")
    stmt["capture"] = cursor.expect("string", "a capture name")
    stmt["plane"] = cursor.expect("word", "a plane name") if cursor.take_word("PLANE") else None
    cursor.expect_words("POSITIVE")
    stmt["positive"] = _predicate(cursor)
    cursor.expect_words("NEGATIVE")
    stmt["negative"] = _predicate(cursor)
    cursor.expect_words("ESTIMATOR")
    stmt["estimator"] = cursor.expect("word", "an estimator").upper()
    stmt["control"] = None
    stmt["shuffle_seed"] = None
    if cursor.take_word("CONTROL"):
        cursor.expect_words("FOR")
        stmt["control"] = cursor.expect("word", "a control field")
    if cursor.take_word("SHUFFLE"):
        cursor.expect_words("LABELS", "SEED")
        stmt["shuffle_seed"] = cursor.integer("a seed")
    cursor.expect_words("PRECISION")
    stmt["precision"] = cursor.expect("word", "a precision").upper()
    return stmt


def _define_direction(cursor):
    cursor.expect_words("DIRECTION")
    stmt = {"op": "define_direction", "kind": OBSERVATIONAL, "name": cursor.expect("string", "a direction name")}
    cursor.expect_words("RANDOM", "SEED")
    stmt["seed"] = cursor.integer("a seed")
    cursor.expect_words("DIM")
    stmt["dim"] = cursor.integer("a dimension")
    stmt["orthogonal_to"] = None
    if cursor.take_word("ORTHOGONAL"):
        cursor.expect_words("TO")
        stmt["orthogonal_to"] = _named(cursor)
    return stmt


def _compare(cursor):
    stmt = {"op": "compare", "kind": OBSERVATIONAL, "left": _named(cursor)}
    cursor.expect_words("WITH")
    stmt["right"] = _named(cursor)
    stmt["tensor"], stmt["layer"] = None, None
    if cursor.take_word("IN"):
        stmt["tensor"], stmt["layer"] = _tensor_site(cursor)
    stmt["metrics"] = _metrics(cursor, "compare")
    return stmt


def _measure_change(cursor):
    cursor.expect_words("OF")
    stmt = {"op": "measure_change", "kind": OBSERVATIONAL}
    stmt["tensor"], stmt["layer"] = _tensor_site(cursor)
    cursor.expect_words("BETWEEN")
    stmt["before"] = _model_ref(cursor)
    cursor.expect_words("AND")
    stmt["after"] = _model_ref(cursor)
    cursor.expect_words("ON", "CAPTURE")
    stmt["capture"] = cursor.expect("string", "a capture name")
    stmt["along"] = None
    if cursor.take_word("ALONG"):
        stmt["along"] = _named(cursor)
    stmt["group_by"] = None
    if cursor.take_word("GROUP"):
        cursor.expect_words("BY")
        stmt["group_by"] = cursor.expect("word", "a field name")
    stmt["metrics"] = _metrics(cursor, "change")
    return stmt


def _find_writers(cursor):
    cursor.expect_words("WRITERS", "OF")
    stmt = {"op": "find_writers", "kind": OBSERVATIONAL, "feature": _named(cursor)}
    cursor.expect_words("IN")
    stmt["tensor"], stmt["layer"] = _tensor_site(cursor)
    cursor.expect_words("TOP")
    stmt["top"] = cursor.integer("a count")
    stmt["by"], stmt["capture"] = "PROJECTION", None
    if cursor.take_word("BY"):
        stmt["by"] = cursor.take_word("PROJECTION", "CONTRIBUTION")
        if stmt["by"] is None:
            raise ParseError(f"expected PROJECTION or CONTRIBUTION, found {cursor._found()}")
        if stmt["by"] == "CONTRIBUTION":
            cursor.expect_words("ON", "CAPTURE")
            stmt["capture"] = cursor.expect("string", "a capture name")
    stmt["group_by"] = None
    if stmt["by"] == "CONTRIBUTION" and cursor.grouped_measures and cursor.take_word("GROUP"):
        cursor.expect_words("BY")
        stmt["group_by"] = cursor.expect("word", "a field name")
    return stmt


def _remove_direction(cursor):
    cursor.expect_words("DIRECTION")
    stmt = {"op": "remove_direction", "kind": TRANSFORMATIONAL, "feature": cursor.expect("string", "a feature name")}
    cursor.expect_words("FROM")
    stmt["tensor"], stmt["layer"] = _tensor_site(cursor)
    stmt["top"], stmt["columns"], stmt["by"], stmt["capture"] = None, None, "PROJECTION", None
    if cursor.take_word("TOP"):
        stmt["top"] = cursor.integer("a count")
        cursor.expect_words("WRITERS")
        if cursor.take_word("BY"):
            stmt["by"] = cursor.take_word("PROJECTION", "CONTRIBUTION")
            if stmt["by"] is None:
                raise ParseError(f"expected PROJECTION or CONTRIBUTION, found {cursor._found()}")
            if stmt["by"] == "CONTRIBUTION":
                cursor.expect_words("ON", "CAPTURE")
                stmt["capture"] = cursor.expect("string", "a capture name")
    elif cursor.take_word("COLUMNS"):
        cursor.expect_punct("(")
        columns = [cursor.integer("a column")]
        while cursor.peek() == ("punct", ","):
            cursor.at += 1
            columns.append(cursor.integer("a column"))
        cursor.expect_punct(")")
        stmt["columns"] = columns
    else:
        raise ParseError(f"expected TOP <n> WRITERS or COLUMNS (...), found {cursor._found()}")
    cursor.expect_words("SCALE")
    stmt["scale"] = cursor.expect("number", "a scale")
    cursor.expect_words("NUMERICS")
    stmt["numerics"] = cursor.expect("string", "a numerics profile")
    return stmt


def _compile(cursor):
    cursor.expect_words("CURRENT", "INTO", "VINDEX")
    stmt = {"op": "compile", "kind": TRANSFORMATIONAL, "output": cursor.expect("string", "an output name")}
    stmt["encoding"] = "RESULT_BITS"
    if cursor.take_word("ENCODING"):
        stmt["encoding"] = cursor.take_word("RESULT_BITS", "F32_DELTA")
        if stmt["encoding"] is None:
            raise ParseError(f"expected RESULT_BITS or F32_DELTA, found {cursor._found()}")
    return stmt


def _verify(cursor):
    cursor.expect_words("PATCH")
    stmt = {"op": "verify", "kind": TRANSFORMATIONAL, "patch": cursor.expect("string", "a patch name")}
    cursor.expect_words("AGAINST", "VINDEX")
    stmt["vindex"] = cursor.expect("string", "a vindex name")
    stmt["mode"] = cursor.take_word("EXACT", "PROVENANCE")
    if stmt["mode"] is None:
        raise ParseError(f"expected EXACT or PROVENANCE, found {cursor._found()}")
    return stmt


def _bound_experiment(cursor, stmt):
    """`ALONG FEATURE|DIRECTION '<name>' [CAPTURE '<capture>']`."""
    cursor.expect_words("ALONG")
    stmt["along"] = _named(cursor)
    stmt["capture"] = None
    if cursor.take_word("CAPTURE"):
        stmt["capture"] = cursor.expect("string", "a capture name")
    return stmt


def _measure(cursor):
    if cursor.take_word("CHANGE"):
        return _measure_change(cursor)
    if cursor.planning and cursor.take_word("EXPERIMENT"):
        cursor.expect_words("ON")
        stmt = {"op": "measure_experiment", "kind": OBSERVATIONAL, "target": _model_ref(cursor)}
        return _bound_experiment(cursor, stmt)
    stmt = {"op": "measure", "kind": OBSERVATIONAL, "feature": _named(cursor)}
    cursor.expect_words("WRITTEN", "BY")
    stmt["tensor"], stmt["layer"] = _tensor_site(cursor)
    cursor.expect_words("ON", "CAPTURE")
    stmt["capture"] = cursor.expect("string", "a capture name")
    stmt["populations"] = None
    if cursor.take_word("FOR"):
        cursor.expect_words("POPULATIONS", "OF", "FEATURE")
        stmt["populations"] = cursor.expect("string", "a feature name")
    stmt["vindex"] = None
    if cursor.take_word("IN"):
        cursor.expect_words("VINDEX")
        stmt["vindex"] = cursor.expect("string", "a vindex name")
    stmt["group_by"], stmt["relative_to"] = None, None
    if cursor.grouped_measures and cursor.take_word("GROUP"):
        cursor.expect_words("BY")
        stmt["group_by"] = cursor.expect("word", "a field name")
    if cursor.grouped_measures and cursor.take_word("RELATIVE"):
        cursor.expect_words("TO")
        stmt["relative_to"] = _model_ref(cursor)
    return stmt


def parse_statement(tokens, dialect=LATEST):
    cursor = _Cursor(tokens, dialect)
    head = cursor.take_word(
        "USE", "DEFINE", "DESCRIBE", "FIND", "BEGIN", "REMOVE", "COMPILE", "END", "VERIFY", "MEASURE", "SHOW",
        "COMPARE", *(("PREVIEW", "ROLLBACK") if cursor.planning else ()),
    )
    if head == "USE":
        cursor.expect_words("MODEL")
        stmt = {"op": "use", "kind": OBSERVATIONAL, "model": cursor.expect("string", "a model name")}
    elif head == "DEFINE":
        stmt = _define_direction(cursor) if cursor.is_word("DIRECTION") else _define_feature(cursor)
    elif head == "COMPARE":
        stmt = _compare(cursor)
    elif head == "DESCRIBE":
        if cursor.take_word("CAPTURE"):
            stmt = {"op": "describe_capture", "kind": OBSERVATIONAL, "capture": cursor.expect("string", "a capture name")}
        else:
            stmt = {"op": "describe", "kind": OBSERVATIONAL, "feature": _named(cursor)}
    elif head == "FIND":
        stmt = _find_writers(cursor)
    elif head == "BEGIN":
        cursor.expect_words("PATCH")
        stmt = {"op": "begin_patch", "kind": TRANSFORMATIONAL, "name": cursor.expect("string", "a patch name")}
    elif head == "REMOVE":
        stmt = _remove_direction(cursor)
    elif head == "COMPILE":
        stmt = _compile(cursor)
    elif head == "END":
        cursor.expect_words("PATCH")
        stmt = {"op": "end_patch", "kind": TRANSFORMATIONAL}
    elif head == "VERIFY":
        stmt = _verify(cursor)
    elif head == "MEASURE":
        stmt = _measure(cursor)
    elif head == "SHOW":
        if cursor.take_word("STORE"):
            stmt = {"op": "show_store", "kind": OBSERVATIONAL}
        elif cursor.take_word("EXPERIMENT"):
            stmt = {"op": "show_experiment", "kind": OBSERVATIONAL}
        else:
            cursor.expect_words("HISTORY", "OF", "VINDEX")
            stmt = {"op": "history", "kind": OBSERVATIONAL, "vindex": cursor.expect("string", "a vindex name")}
    elif head == "PREVIEW":
        cursor.expect_words("CURRENT", "AGAINST", "EXPERIMENT")
        stmt = _bound_experiment(cursor, {"op": "preview", "kind": OBSERVATIONAL})
    elif head == "ROLLBACK":
        cursor.expect_words("PATCH")
        stmt = {"op": "rollback_patch", "kind": TRANSFORMATIONAL}
    else:
        raise ParseError(f"unknown statement starting at {cursor._found()}")
    cursor.end()
    return stmt


def parse(text, dialect=LATEST):
    """Parse a program into a list of statements. Every statement ends in `;`."""
    statements, current = [], []
    for token in tokenize(text):
        if token == ("punct", ";"):
            if not current:
                raise ParseError("empty statement")
            statements.append(parse_statement(current, dialect))
            current = []
        else:
            current.append(token)
    if current:
        raise ParseError("the last statement has no terminating ';'")
    return statements

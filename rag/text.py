import re

STOP = set("""a an the of to in on for and or is are was were be been do does did how what which who whom when
where why can i my me we our you your it its this that these those with by at from as than then there their they
them have has had will would should about per if not no any each many much long often far""".split())

_NUM_COMMA = re.compile(r"(?<=\d),(?=\d)")
_TOKEN = re.compile(r"[a-z]+\d+|\d+(?:\.\d+)?|[a-z]+")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z$0-9])")


def normalize(text):
    # lowercase + drop commas in numbers so 1,200 == 1200
    return _NUM_COMMA.sub("", text.lower())


def _stem(t):
    # only strips plural s, nothing fancy
    if t.isalpha() and len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def tokenize(text, keep_stop=False):
    toks = [_stem(t) for t in _TOKEN.findall(normalize(text))]
    return toks if keep_stop else [t for t in toks if t not in STOP]


def is_number(tok):
    return tok.replace(".", "", 1).isdigit()


def split_sentences(text):
    return [s.strip() for s in _SENT.split(text.strip()) if s.strip()]

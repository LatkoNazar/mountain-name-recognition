"""Generate deterministic English training data with character-level annotations."""

import json
import random
import re
import unicodedata
from string import Formatter
from inference import ROOT, TOKEN
from train import corpus, names, partition

OUTPUT = ROOT / "data/processed/extra_train.jsonl"
LOCAL = """Petros|Pip Ivan Chornohirskyi|Hutyn Tomnatyk|Rebra|Dzembronia|Shpytsi|Velykyi Verkh|Stih|Trostian|Pikui|Parashka|Ihrovets|Syvulia|Velyka Syvulia|Mala Syvulia|Khomiak|Syniak|Dovbushanka|Grofa|Popadia|Blyznytsia|Chyvchyn|Menchul|Breskul|Pozhyzhevska|Turkul|Brebeneskul|Smotrych|Yavirnyk-Gorgan""".split(
    "|"
)

SINGLE = """We climbed {a} {time}.
{time_cap}, cloud hid {a} from view.
I marked {a} on the map.
Can you see {a} from here?
“That's {a},” {person} said.
{a} was barely visible through the haze.
{a} — a pencil sketch by {person}.
Our plans for {a} changed {time}.
The ridge below {a} caught the last light.
Someone had circled {a} in red.
A photo of {a} arrived {time}.
What is the elevation of {a}?
From the plane, {person} spotted {a}.
{person} described the ascent of {a} in a letter.
A band of cloud drifted across {a}.
The path towards {a} was hard to follow.
{a} looked different in the old photograph.
I remember the wind on {a}.
Field notes: {a} ({year}).
{person} asked whether we had climbed {a}.
Is that {a} in the background?
{a} appears twice in the index.
The expedition turned back just below the summit of {a}.
We watched the sunrise over {a}.
{person} drew the outline of {a} from memory.
The guidebook calls this peak {a}.
{a} was the subject of our last geography lesson.
I wrote “{a}” in the margin.
At the foot of {a}, we stopped to check the map.
By noon the clouds had cleared above {a}.
{person} returned from {a} {time}.
How do you pronounce {a}?
{a}: route notes and photographs.
The map shows {a} near the edge of the sheet.
Nobody in the class could locate {a}.
{person} has a framed print of {a}.
Our group discussed {a} over breakfast.
A faint outline of {a} emerged from the mist.
{a} was our first choice for the cover.
We spent a week researching {a}.""".splitlines()

DOUBLE = """Compare the elevations of {a} and {b}.
{person} wrote about {a} first, then {b}.
The archive lists two peaks: {a} and {b}.
Is {a} higher than {b}?
One slide showed {a}; the next showed {b}.
I confused a photograph of {a} with one of {b}.
{a} and {b} appear in separate chapters.
We studied {a} in May and {b} in June.
Which peak should we draw, {a} or {b}?
{a}, unlike {b}, was missing from the index.""".splitlines()

NEGATIVE = """{person} booked a table at {place}.
We met outside {place} {time}.
The brochure for {place} arrived {time}.
Do you know the address of {place}?
{place} opened in {year}.
{person} sent the parcel to {place}.
The last bus stops at {place}.
I left my notebook at {place}.
{place} is closed on Mondays.
There is a bike rack opposite {place}.
We walked from {place} to the railway station.
{person} took a taxi to {place}.""".splitlines()
PLACES = """Mount Pleasant Library|Peak Performance Gym|Summit High School|Grand Central Station|Rocky Point Cafe|Mount Hope Hospital|Alpine Books|Blue Ridge Hotel|Pine Valley Museum|Mount Street Station|High Peak Theatre|Summit Avenue|North Peak Labs|River View School|Mountain View Library|Silver Lake Lodge|Mount Royal College|Hill Street Market|Alpine Club|Granite Hall""".split(
    "|"
)


def canonical(s):
    s = unicodedata.normalize("NFKD", s.casefold())
    return re.sub(r"[^a-z0-9]", "", re.sub(r"^(mount|mt|mont)\b", "", s))


def render(pattern, **fields):
    text, spans = "", []
    for literal, key, *_ in Formatter().parse(pattern):
        text += literal
        if key:
            value = fields[key]
            start = len(text)
            text += value
            if key in ("a", "b"):
                spans.append(
                    dict(start=start, end=len(text), text=value, label="MOUNTAIN")
                )
    return dict(text=text, entities=spans)


def generate():
    base, _ = corpus()
    blocked = {
        canonical(n)
        for k, v in base.items()
        if partition(k) == "test"
        for n in names(*v)
    }
    source = (ROOT / "data/raw/natural_earth_peaks.txt").read_text().splitlines()
    peaks = sorted({s for s in source + LOCAL if canonical(s) not in blocked})
    rng = random.Random(2187)
    rng.shuffle(peaks)
    seen = set(base)

    def add(pattern, **values):
        time = rng.choice(
            ["last year", "yesterday", "in April", "at dawn", "last week"]
        )
        row = render(
            pattern,
            **values,
            time=time,
            time_cap=time.capitalize(),
            person=rng.choice("Anna Marco Sam Noor Jin Olena Daniel Sofia".split()),
            year=str(rng.randrange(1960, 2025)),
        )
        key = " ".join(TOKEN.findall(row["text"])).casefold()
        if key not in seen:
            seen.add(key)
            yield row

    for peak in peaks:
        for pattern in rng.sample(SINGLE, 2):
            yield from add(pattern, a=peak)
    for a, b in zip(peaks[::2], peaks[1::2]):
        yield from add(rng.choice(DOUBLE), a=a, b=b)
    for place in PLACES:
        for pattern in NEGATIVE:
            yield from add(pattern, place=place)


if __name__ == "__main__":
    rows = list(generate())
    OUTPUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(len(rows), "sentences")

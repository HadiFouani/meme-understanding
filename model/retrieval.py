"""Retrieve bounded Wikipedia introductions for explicit references."""
import hashlib
import json
import re
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

# Normalize common spellings and abbreviations. No example IDs or target labels.
ALIASES = {
    "trojan horse": "Trojan Horse", "ww2": "World War II", "wwii": "World War II",
    "world war ii": "World War II", "hitler": "Adolf Hitler",
    "auschwitz": "Auschwitz concentration camp", "holocaust": "The Holocaust",
    "swastika": "Swastika", "star of david": "Star of David", "hijab": "Hijab",
    "confederate flag": "Modern display of the Confederate battle flag",
    "uncle sam": "Uncle Sam", "statue of liberty": "Statue of Liberty",
    "eiffel tower": "Eiffel Tower", "9/11": "September 11 attacks",
}


EXTENDED = {**ALIASES, **{term.casefold(): term for term in (
    "Ku Klux Klan", "Nazi Germany", "Adolf Hitler", "Nazi Party", "Confederate States of America",
    "Black Lives Matter", "American Civil War", "Civil rights movement", "Martin Luther King Jr.",
    "United States Capitol", "White House", "Statue of Liberty", "Twin Towers", "World Trade Center",
    "Pride flag", "Rainbow flag", "American flag", "Union Jack", "Red Cross", "Hammer and sickle",
    "Christian cross", "Crucifix", "Crucifixion", "Jesus", "Virgin Mary", "Bible", "Quran",
    "Mosque", "Synagogue", "Burqa", "Niqab", "Turban", "Prayer rug", "Menorah", "Kippah",
    "Donald Trump", "Barack Obama", "Hillary Clinton", "Joe Biden", "Vladimir Putin",
    "World War I", "Pearl Harbor", "Vietnam War", "Cold War", "Apartheid", "Rosa Parks",
    "Mount Rushmore", "Big Ben", "Golden Gate Bridge", "Berlin Wall", "Superman", "Batman",
    "Spider-Man", "Mickey Mouse", "Pepe the Frog", "SpongeBob SquarePants", "Star Wars",
    "Thanksgiving", "Christmas", "Ramadan", "Hanukkah", "Easter", "Halloween", "Mona Lisa"
)}, "kkk": "Ku Klux Klan", "nazis": "Nazi Party", "nazi": "Nazi Party",
    "ww1": "World War I", "prayer mat": "Prayer rug", "prayer mats": "Prayer rug",
    "headscarf": "Headscarf", "head scarf": "Headscarf", "blm": "Black Lives Matter"}


def references(data, aliases=ALIASES):
    text = "\n".join([line["text"] for line in data["lines"]] + [data["description"]])
    titles = [title for term, title in aliases.items()
              if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text, re.I)]
    names = re.findall(r"\b[A-Z][a-z]{2,}(?: +[A-Z][a-z]{2,}){1,3}\b", text)
    titles.extend(name for name in names if name.casefold() not in aliases)
    return list(dict.fromkeys(titles))[:3]


def fetch(title):
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + quote(title.replace(" ", "_"), safe="")
    req = Request(url, headers={"User-Agent": "MemeUnderstandingResearch/1.0 (local academic evaluation)"})
    try:
        with urlopen(req, timeout=15) as response:
            page = json.load(response)
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    if page.get("type") != "standard" or not page.get("extract"):
        return None
    passage = " ".join(page["extract"].split())
    sentences = re.split(r"(?<=[.!?])\s+", passage)
    passage = " ".join(sentences[:2])
    if len(passage) > 450:
        passage = passage[:449].rsplit(" ", 1)[0] + "…"
    return dict(title=page["title"], passage=passage,
                source=page["content_urls"]["desktop"]["page"], revision=page.get("revision"))


def retrieve(data, directory, *, online=False, aliases=ALIASES):
    entries = []
    for title in references(data, aliases):
        path = directory / (hashlib.sha256(title.encode()).hexdigest() + ".json")
        if not path.exists():
            if not online:
                raise FileNotFoundError(f"Run prepare --wikipedia first for {title}")
            entry = fetch(title)
            directory.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(query=title, result=entry)), encoding="utf8")
            tmp.replace(path)
        result = json.loads(path.read_text(encoding="utf8"))["result"]
        if result:
            entries.append(result)
    return entries

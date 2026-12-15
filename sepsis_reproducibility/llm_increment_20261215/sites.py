"""Local rule comparator and extractive note evidence, strictly before hour 24.

Labels are documentation signals, not proof of infection, a causal organism,
or a site–organism link. No microbiology tables, outcomes, or model calls.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile


WORDS = {
    "source": {
        "respiratory": r"pneumonia|pna|hcap|vap|tracheobronchitis|empyema|lung abscess|"
                       r"(?:lower )?respiratory (?:tract )?infection|(?:lung|pulmonary|respiratory) (?:source|infection)|"
                       r"(?-i:CAP|HAP)(?=\s+(?:on|vs|treated|with|likely|suspected|diagnosed))",
        "urinary": r"uti|ca[ -]?uti|urosepsis|pyelo(?:nephritis)?|urinary (?:tract )?infection|"
                   r"(?:urinary|urine|gu) source|kidney infection|cystitis",
        "abdominal": r"(?:abdominal|gi|biliary|abd) source|(?:intra[ -]?)?abdominal (?:infection|abscess|source)|"
                     r"cholangitis|cholecystitis|peritonitis|diverticulitis|appendicitis|colitis|"
                     r"bowel perforation|infected (?:pancreatic )?necrosis|(?:liver|hepatic) abscess",
        "skin_soft_tissue": r"cellulitis|necrotizing fasciitis|nec fasc|wound infection|"
                            r"infected (?:\w+ ){0,2}(?:ulcer|wound|decubitus)|soft[ -]tissue infection|"
                            r"osteomyelitis|(?:skin|wound) source",
        "endovascular": r"endocarditis|(?:line|catheter)[ -](?:related|associated) (?:infection|bacteremia)|"
                        r"clabsi|(?:line|catheter) (?:sepsis|infection|source)|infected (?:catheter|line)",
        "central_nervous": r"meningitis|encephalitis|brain abscess|ventriculitis|cns (?:infection|source)",
    },
    "pathogen": {
        "positive_cocci": r"mrsa|mssa|staph(?:ylococcus|ylococcal)?|streptococc\w*|strep|enterococc\w*|"
                          r"vre|gpc|gram[ -]positive cocci|s\.?\s*aureus",
        "negative_rods": r"e\.?\s*coli|escherichia|klebsiella|pseudomon\w*|enterobacter\w*|acinetobacter|"
                         r"serratia|proteus|gnr|gram[ -]negative (?:rods?|bacilli)",
        "cdiff": r"c\.?\s*diff(?:icile)?|clostridi(?:um|oides) difficile",
        "fungal": r"candid(?:a|iasis|emia|aemia)|yeast|aspergill(?:us|osis)|fungemia",
        "viral": r"influenza [ab]|rsv|adenovirus|rhinovirus|parainfluenza|cytomegalovirus",
        "other": r"legionella|bacteroides|anaerobic (?:rod|bacill)\w*|listeria|haemophilus",
    },
}
CATEGORIES = {task: list(cats) for task, cats in WORDS.items()}
BY_CAT = {cat: task for task, cats in CATEGORIES.items() for cat in cats}
MENTION = re.compile(r"\b(?:" + "|".join(
    f"(?P<{cat}>{pattern})" for cats in WORDS.values() for cat, pattern in cats.items()) + r")\b", re.I)
BAD_NOTE = re.compile(r"\b(?:discharge summary|time of death|death summary|pronounced dead|expired at|autopsy)\b", re.I)
BAD_LINE = re.compile(r"ignore (?:the |all |any )?(?:previous |prior )?instructions?|system prompt|"
                      r"answer\s+['\"]?[yn]\b|<[\|｜](?:user|assistant|system)[\|｜]>", re.I)
SPLIT = re.compile(r"[\r\n;]+|(?<!\b[EeSsCc])\.(?=\s|$)|(?<=[!?])\s+|"
                   r"\s+(?:but|however|whereas|except|yet)\s+|"
                   r",\s+(?=(?:with (?:new|current)|now|new|today|currently|no|prior|history|"
                   r"likely|possible|suspect\w*|confirmed|negative|positive|not)\b)", re.I)
TEMPLATE = re.compile(r"\b(?:bundle|prevention|preventive|checklist|quality metric|"
                      r"ventilator protocol|device review|precautions?|care plan|prophyl\w*|"
                      r"oral care|hob elevated|risk (?:of|for)|goals? of care)\b", re.I)
DEVICE_CONTEXT = re.compile(r"\b(?:diagnos\w*|new|suspect\w*|develop\w*|clinical\w*|treat\w*|"
                            r"presum\w*|confirm\w*|active|recurrent|infect\w*|sepsis|pneumonia|"
                            r"antibiotic\w*|abx|infiltrate\w*|fever|cultures?|positive|"
                            r"secondary to|due to|consistent with|diagnostic|meets criteria)\b", re.I)
HISTORY = re.compile(r"\b(?:history of|hx of|h/o|pmh|previous(?:ly)?|last admission|past|remote|"
                     r"prior (?!to\b)|years? ago|childhood|past medical history|old (?:records|notes))\b", re.I)
NONCAUSAL = re.compile(r"\b(?:contamin\w*|screen\w*|coloniz\w*|colonis\w*|carriage|surveillance|"
                       r"(?:nasal|nares|rectal) swab|carrier|contact isolation|precautions?|prophyl\w*)\b", re.I)
PENDING = re.compile(r"\b(?:await\w*|pending|sent for|testing for|not (?:back|available|yet)|"
                     r"in progress|empiric\w*|coverage|cover(?:ing)? for|to cover|being tested)\b", re.I)
MAYBE = re.compile(r"\b(?:possible|probable|concern(?:ed)? for|suspect\w*|r/o|rule out|"
                   r"cannot (?:rule out|exclude)|can['’]t (?:rule out|exclude)|not ruled out|"
                   r"can(?:not|'t) be excluded|differential|working diagnosis|vs|likely|suggest\w*)\b|\?", re.I)
HYPOTHETICAL = re.compile(r"\b(?:if|should .{0,20}develop|in case of|watch for|monitor (?:closely )?for|"
                          r"evaluate for .{0,20}if)\b", re.I)
NEG_PRE = re.compile(r"\b(?:no(?! (?:change|improvement|longer requiring))|without|negative for|neg for|"
                     r"denies|unlikely|ruled out|resolved|doubt|not consistent with|no evidence of|"
                     r"excluded|does not support|not suggestive of|no growth of|against)\b", re.I)
NEG_POST = re.compile(r"^[, :()/-]*(?:(?:is|was|has|been|were|now|considered|felt to be|seems?|"
                      r"deemed|test|pcr|culture|antigen|toxin|results?|assay)\s+){0,4}"
                      r"(?:ruled out|excluded|neg(?:ative)?\b|resolved|absent|unlikely|"
                      r"not (?:present|identified|detected|isolated|seen|found)|cleared|no growth)", re.I)
POSITIVE = re.compile(r"\b(?:pos(?:itive)?|growing|grew|growth of|isolated|identified|detected|yielded|"
                      r"confirmed|bacter[ae]+mia|fungemia|candidaemia|candidemia|cultures? (?:show\w*|with)|"
                      r"cx (?:show\w*|with)|in (?:the )?(?:blood|sputum|urine|csf)|"
                      r"(?:bcx|blood cx|urine cx|sputum cx)\s*:)\b|\+\s*(?:for\b|[A-Za-z])|"
                      r"\b(?:[1-4]\+|positive)\s*", re.I)
NONINFECTIOUS = re.compile(r"\b(?:ischemic|ischaemic|ulcerative|chemical|radiation|autoimmune|"
                           r"noninfectious|non-infectious|interstitial)\s+$", re.I)


def status(task, cat, text, i, j):
    """Scope cues locally. A pending organism is not a current positive finding."""
    before, after = text[max(0, i-60):i], text[j:j+70]
    context = before + text[i:j] + after
    if HYPOTHETICAL.search(before):
        return "excluded"
    if task == "source" and (TEMPLATE.search(context) or NONINFECTIOUS.search(before)):
        return "excluded"
    if task == "pathogen" and NONCAUSAL.search(context):
        return "noncausal"
    if NEG_PRE.search(before) or NEG_POST.search(after):
        return "negative"
    if HISTORY.search(context):
        return "historical"
    if task == "source":
        # A bare device acronym often heads a nursing checklist (e.g. "VAP:").
        if text[i:j].lower() in {"vap", "clabsi", "cauti", "ca-uti"}:
            if (not DEVICE_CONTEXT.search(context) and not MAYBE.search(context)) or (
                    re.match(r"^\s*[:=]", after) and not DEVICE_CONTEXT.search(after)):
                return "excluded"
        if MAYBE.search(context) or PENDING.search(context):
            return "suspected"
        return "asserted"
    if PENDING.search(context) or MAYBE.search(context):
        return "pending"
    if POSITIVE.search(context) or re.match(r"^\s*\+", after):
        return "positive"
    return "unclear"


def snippets(row):
    text = row["text"]
    if not text.strip() or BAD_NOTE.search(text):
        return
    if not MENTION.search(text):
        return
    left = 0
    for split in [*SPLIT.finditer(text), None]:
        begin = left
        end = split.start() if split else len(text)
        left = split.end() if split else end
        line = text[begin:end]
        if BAD_LINE.search(line):
            continue
        for m in MENTION.finditer(line):
            cat, task = m.lastgroup, BY_CAT[m.lastgroup]
            state = status(task, cat, line, m.start(), m.end())
            start = max(begin, min(begin + m.start() - 65, end - 160))
            stop = min(start + 160, end)
            quote = text[start:stop]
            start += len(quote) - len(quote.lstrip())
            stop -= len(quote) - len(quote.rstrip())
            yield task, state, dict(observed_hour=float(row["observed_hour"]),
                available_hour=float(row["available_hour"]), note_id=str(row["note_id"]),
                start=start, end=stop, quote=text[start:stop], category=cat)


def timekey(item):
    return item["observed_hour"], item["available_hour"], item["note_id"], item["start"]


def extract(rows):
    """Return features and up to two distinct supporting spans per task for one stay."""
    found = {task: defaultdict(list) for task in CATEGORIES}
    for row in sorted(rows, key=lambda r: (r["observed_hour"], r["available_hour"], r["note_id"])):
        if not 0 <= row["observed_hour"] <= row["available_hour"] < 24:
            continue
        for task, state, item in snippets(row):
            found[task][item["category"]].append((state, item))
    flags, result = {}, {}
    for task, categories in CATEGORIES.items():
        ranks = {"asserted": 2, "suspected": 1} if task == "source" else {"positive": 2}
        states = {s for events in found[task].values() for s, _ in events}
        selected, conflict = [], False
        for cat in categories:
            current = None
            seen = set()
            for state, item in found[task][cat]:
                # Merely mentioning a remote event or pending test cannot erase
                # previously documented active evidence. A later explicit
                # correction, exclusion or negative finding supersedes it.
                if state in ranks:
                    seen.add(True)
                    current = state, item
                elif state == "negative" or (state == "noncausal" and
                           re.search(r"contamin\w*", item["quote"], re.I)):
                    seen.add(False)
                    current = None
            conflict |= len(seen) > 1
            flags[task + "_" + cat] = int(current is not None)
            if current:
                selected.append(current)
        flags[task + "_mentioned"] = int(bool(states))
        flags[task + "_negated"] = int("negative" in states)
        flags[task + "_historical"] = int("historical" in states)
        flags[task + "_conflict"] = int(conflict)
        flags[task + "_available"] = int(bool(selected))
        if task == "source":
            flags["source_asserted"] = int(any(s == "asserted" for s, _ in selected))
            flags["source_suspected"] = int(any(s == "suspected" for s, _ in selected))
            flags["source_excluded"] = int("excluded" in states)
        else:
            flags["pathogen_noncausal"] = int("noncausal" in states)
            flags["pathogen_pending"] = int("pending" in states)
            flags["pathogen_unclear"] = int("unclear" in states)
        chosen, seen_text = [], set()
        for state, item in sorted(selected, key=lambda x: (ranks[x[0]], timekey(x[1])), reverse=True):
            key = " ".join(item["quote"].lower().split())
            if key in seen_text:
                continue
            seen_text.add(key)
            chosen.append(item)
            if len(chosen) == 2:
                break
        result[task] = sorted(chosen, key=timekey)
    return {"features": flags, **result}


def run(notes, output, report):
    if output.exists() or report.exists() or output.resolve() == report.resolve():
        raise FileExistsError("Choose two new output paths")
    if output.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Raw excerpts must stay outside the distributable package")
    groups = defaultdict(list)
    seen = set()
    with notes.open(encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if set(r) != {"stay_id", "note_id", "observed_hour", "available_hour", "text"}:
                raise ValueError("Unexpected note fields")
            key = r["stay_id"], r["note_id"]
            if (key in seen or not all(isinstance(k, str) and k.strip() for k in key)
                    or not isinstance(r["text"], str)
                    or not all(math.isfinite(r[k]) for k in ["observed_hour", "available_hour"])):
                raise ValueError("Invalid or duplicate note")
            seen.add(key)
            groups[key[0]].append(r)
    if not groups:
        raise ValueError("Empty note set")
    totals = Counter()
    sizes = {task: Counter() for task in CATEGORIES}
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=output.parent) as tmp:
        for sid, rows in groups.items():
            res = extract(rows)
            totals.update(res["features"])
            for task in CATEGORIES:
                sizes[task][len(res[task])] += 1
            tmp.write(json.dumps({"stay_id": sid, **res}, ensure_ascii=False, allow_nan=False) + "\n")
        tmp.flush()
        os.link(tmp.name, output)
    summary = dict(n_stays=len(groups), n_notes=len(seen), n_features=len(totals),
                   feature_counts=dict(totals), n_spans_by_stay=sizes, categories=CATEGORIES,
                   source="Current assertion or explicit suspicion in notes. No inferred site from specimen alone.",
                   pathogen="Named group with a current positive textual cue. Not an adjudicated pathogen.",
                   available="At least one retained excerpt. Empty evidence is not a clinical negative.",
                   device_check="Bare device acronyms require diagnostic context; checklist headings are excluded.",
                   ordering="0 <= observed <= available < 24 hours. Observation time takes priority. "
                            "Negative mentions supersede earlier evidence within each broad group. "
                            "Different organisms in one group may not be separable.",
                   selection="Up to two distinct excerpts, one per retained category, asserted first then recent. "
                             "All six category flags are computed before excerpt selection.",
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    report.parent.mkdir(exist_ok=True, parents=True)
    with report.open("x", encoding="utf8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("notes", "output", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))

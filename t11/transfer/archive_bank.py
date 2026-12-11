"""Inventory additional original-stage frames before examining any new model votes."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
EXPANSION = HERE.parent / "expansion"
sys.path.insert(0, str(EXPANSION))
sys.path.insert(0, str(HERE.parent))
from prepare_frames import (count_classes, eligible_records, old_titles, normalize_title,
                            synergy_domain, synergy_rows, vembye_rows)

MIN_ADVANCES = 20
MIN_DROPS = 20
DROP_SAMPLE = 60
SEED = 680173
ANCHOR = "vembye/NIPH/Womens health"
EGM = {
    "NIPH/Womens health": ("health", "https://www.fhi.no/en/publ/2022/An-evidence-and-gap-map-on-treatment-of-illnesses-in-women/",
        "Systematic reviews and systematic review protocols about treatment of the selected illnesses affecting women or people assigned female at birth, including menstrual illness, endometriosis, reproductive and maternal health, vulvodynia, menopause, or cancers. For diseases affecting both sexes, require treatment results analyzed separately for females. Eligible systematic reviews search two or more databases, have explicit eligibility criteria, and assess risk of bias. Searches must be from 2017 or later. Eligible language is English, Danish, Norwegian, or Swedish. Exclude male-only reviews, pooled results for mixed-sex populations, non-systematic reviews, and reviews whose geographic criteria would preclude an otherwise eligible study in Norway. When a full-text-only detail is unclear at this stage, advance the report."),
    "NIPH/Self help apps": ("health", "https://www.fhi.no/en/publ/2022/An-evidence-and-gap-map-of-randomized-trials-and-systematic-reviews-for-self-help-apps/",
        "Randomized trials or systematic reviews of controlled trials evaluating mobile apps designed to be used as self-help tools for physical or mental health, including health promotion and disease management. Include standalone apps or apps with a limited support component. Exclude apps solely used by clinicians or as a channel for consultations. At title and abstract, advance when intervention details or eligibility remain plausible but unclear."),
    "12-step": ("health", "https://doi.org/10.4073/csr.2017.2",
        "Controlled evaluations of interventions using 12-step principles or twelve-step facilitation for people with illicit drug dependence. Comparators can be another intervention or a control condition. Include any setting or treatment duration. Exclude alcohol-only samples and mixed-substance samples without separate outcomes for illicit drug users, where that limitation is explicit."),
}
EDUCATION_OSF = {
    "03": ("osf/Capparozza_2023", "Design and evaluation of web-based teacher training",
           "https://doi.org/10.1007/978-3-658-37895-0_15",
           "Peer-reviewed empirical qualitative or quantitative studies of formally organized professional development for teachers using online or blended learning. The professional development must be web-based in whole or in part and report its design or evaluation."),
    "04": ("synergy/Endedijk_2021", "The teacher's invisible hand in student peer relationships", "", ""),
    "09": ("osf/Jaeger-Dengler-Harles_2020", "Systematic reviews as object to study relevance assessment processes",
           "https://doi.org/10.47989/irisic2024",
           "Systematic and structured research syntheses in education or educational science with at least one author affiliated with a German institution. Require a documented literature search and eligibility criteria. Exclude primary studies, descriptions of search tools, bibliographies, bibliometric studies, and narrative summaries with no review methods."),
    "13": ("synergy/Noetel_2021", "Multimedia design for learning", "", ""),
    "15": ("synergy/Roberts_2021", "Understanding the dynamics of dosage response in reading interventions", "", ""),
    "16": ("osf/Rowan_2021", "How initial teacher education prepares teachers for student diversity",
           "https://doi.org/10.3102/0034654320979171",
           "Peer-reviewed journal research about initial or preservice teacher education for diversity among school students. Address which students or forms of diversity are framed as relevant, ways of preparing preservice teachers, or challenges for teacher educators. Exclude work unrelated to initial teacher education or diversity in school learners."),
    "19": ("osf/Tarantino_2022", "Inclusion in physical education and teachers' attitudes",
           "https://doi.org/10.1016/j.edurev.2022.100456",
           "Original empirical studies reporting teachers' attitudes or perceptions about including children with special educational needs or disabilities in school physical education. Include pre-service and in-service teachers, and quantitative or qualitative evidence. Exclude generic views on inclusion without a school physical education context."),
    "21": ("synergy/Theobald_2021", "Self-regulated learning training in university students", "", ""),
    "26": ("osf/Ziernwald_2023", "Operationalization and effectiveness of reading strategies in digital reading",
           "https://www.edu.sot.tum.de/en/psyll/current-news/news/article/studien-zum-digitalen-lesen-und-lesestrategien-gesucht/",
           "Research on digital reading strategies and their relation to reading comprehension or motivation. In intervention studies compare a digital reading strategy condition with a control condition in which participants read digitally without the strategy. Include objectively assessed reading comprehension or reported strategy use on digital texts as appropriate to the study design."),
    "27": ("synergy/Zinsser_2022", "Systematic review of early childhood exclusionary discipline", "", ""),
}


def archive_records(key, audit, downloads, meta, labels, retrieval):
    archive, name = key.split("/", 1)
    if archive == "vembye":
        criteria = json.loads((EXPANSION / "vembye-criteria.json").read_text()) | EGM
        if name not in criteria:
            return None
        domain, source, prompt = criteria[name]
        title = name
        source_rows = vembye_rows(sorted((downloads / key).glob("*.ris")))
    else:
        metadata = meta / name / "metadata.json"
        if not metadata.is_file():
            return None
        pub = json.loads(metadata.read_text())["publication"]
        prompt = pub.get("eligibility_criteria", "")
        if not prompt or not prompt.strip():
            return None
        title, source = audit["title"], audit["doi"]
        domain = synergy_domain(name, title, audit["topic_screen"])
        paths = [downloads / "synergy" / file for file, state in retrieval.items()
                 if file.split("/", 1)[0] == name and state == "verified"]
        source_rows = synergy_rows(paths, labels / name / "labels.csv")
    return {"title": title, "domain": domain, "criteria_source": source, "criteria": prompt.strip(),
            "records": eligible_records(source_rows)}


def osf_records(directory, meta, seen):
    files = json.loads((directory / "data.json").read_text())["data"]
    for item in files:
        properties = item["attributes"]
        name = properties["name"]
        spec = EDUCATION_OSF.get(name.split("_", 1)[0])
        if spec is None or not name.endswith(".csv") or spec[0] in seen:
            continue
        frame, title, source, criteria = spec
        if not criteria:
            metadata = json.loads((meta / frame.split("/", 1)[1] / "metadata.json").read_text())["publication"]
            criteria, source = metadata["eligibility_criteria"], "https://doi.org/" + metadata["doi"]
        raw = directory / name
        fingerprint = sha256(raw.read_bytes()).hexdigest()
        if fingerprint != properties["extra"]["hashes"]["sha256"]:
            raise ValueError(f"OSF source hash changed for {name}")
        with raw.open(encoding="utf-8-sig", newline="") as source_file:
            data = csv.DictReader(source_file)
            records = eligible_records((row["label_included"], row["title"], row["abstract"])
                                        for row in data if row["label_included"] in ("0", "1") and row["title"]
                                        and row["abstract"].strip().casefold() not in {"", "na", "nan", "null"})
        yield frame, {"title": title, "domain": "education", "criteria_source": source, "criteria": criteria,
                      "record_source": item["links"]["download"], "record_source_sha256": fingerprint,
                      "records": records}


def inventory(downloads, meta, labels, osf=None):
    previous = EXPANSION / "confirmatory-run"
    bank = json.loads((EXPANSION / "bank-feasibility.json").read_text())
    old = json.loads((previous / "frames.json").read_text())
    seen_reviews = set(old["source"]) | set(json.loads((previous / "selection.json").read_text())["target_families"])
    # Keep linked updates out even if their individual reports differ.
    linked = {x for flag in bank["overlap_flags"] for x in (flag["first"], flag["second"])
              if {flag["first"], flag["second"]} & seen_reviews} - set(old["frames"])
    linked |= {"vembye/school reviews", "vembye/Adult child ratio qualitative"}
    retrieval = json.loads((downloads / "synergy/retrieval.json").read_text())
    development_titles = old_titles()
    existing_titles = {normalize_title(record["title"]) for name in seen_reviews
                       for record in old["frames"][name]["inputs"]}
    blocked_titles = existing_titles | development_titles
    bank_frames = {}
    for key, audit in bank["entries"].items():
        if key in seen_reviews or key in linked or min(audit["advance"], audit["drop"]) < MIN_ADVANCES:
            continue
        frame = archive_records(key, audit, downloads, meta, labels, retrieval)
        if frame is not None:
            bank_frames[key] = frame
    if osf:
        bank_frames.update(osf_records(osf, meta, seen_reviews | linked))
    collapsed = {}
    for flag in bank["overlap_flags"]:
        left, right = flag["first"], flag["second"]
        if {left, right} <= bank_frames.keys():
            retain, remove = sorted((left, right), key=lambda name: (
                name != ANCHOR, name not in old["frames"],
                -count_classes(bank_frames[name]["records"])["Keep"], name))
            del bank_frames[remove]
            collapsed[remove] = retain
    repeated = Counter(title for frame in bank_frames.values() for title in frame["records"])
    old_ids = {name: {normalize_title(row["title"]): row["id"] for row in old["frames"][name]["inputs"]}
               for name in set(bank_frames) & set(old["frames"])}
    rng = Random(SEED)
    frames = {}
    excluded = {}
    for key, frame in sorted(bank_frames.items()):
        population = {title: row for title, row in frame.pop("records").items()
                      if title not in blocked_titles and repeated[title] == 1}
        counts = count_classes(population)
        if counts["Keep"] < MIN_ADVANCES or counts["Drop"] < MIN_DROPS:
            excluded[key] = dict(counts)
            continue
        drops = sorted(k for k, v in population.items() if v["label"] == "Drop")
        selected = sorted(k for k, v in population.items() if v["label"] == "Keep")
        selected += rng.sample(drops, min(len(drops), DROP_SAMPLE))
        rng.shuffle(selected)
        prior_ids = old_ids.get(key, {})
        inputs = [{"id": prior_ids.get(k, sha256((key + "\0" + k).encode()).hexdigest()[:20])}
                  | population[k] for k in selected]
        frames[key] = frame | {"population_counts": dict(counts), "inputs": inputs}
    return {"frames": frames, "seed": SEED, "excluded_by_text_and_overlap": excluded, "collapsed": collapsed,
            "split_note": "No targeted held-out second-reviewer outcomes used for bank construction. "
                          "Paired outcomes from the prior study families are development only."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("downloads", "metadata", "labels", "output"):
        parser.add_argument(item, type=Path)
    parser.add_argument("--osf", type=Path)
    args = parser.parse_args()
    manifest = inventory(args.downloads, args.metadata, args.labels, args.osf)
    with args.output.open("x") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    values = manifest["frames"].values()
    print("Eligible records by family:", {key: frame["population_counts"]["Keep"]
                                          for key, frame in manifest["frames"].items()})
    print("Unscored families:", len(values), "Advance census records:",
          sum(f["population_counts"]["Keep"] for f in values))

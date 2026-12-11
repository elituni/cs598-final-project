"""Inventory visible project tags without treating them as verified reference labels."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup

HERO = "https://hero.epa.gov"
PROJECT_LINK = re.compile(r"/project/(\d+)/")
COUNT = re.compile(r"^(.+?)\s*\(([\d,]+)\)\s*$")


def page(url, destination):
    if not destination.exists():
        for attempt in range(2):
            try:
                with urlopen(Request(url, headers={"User-Agent": "CS598 research data inventory"}),
                             timeout=18) as response:
                    destination.write_bytes(response.read())
                time.sleep(.25)
                break
            except (OSError, TimeoutError):
                if attempt:
                    raise
                time.sleep(1.5)
    return BeautifulSoup(destination.read_bytes(), "lxml")


def listing(cache, index):
    url = f"{HERO}/project/browse/" if index == 1 else f"{HERO}/project/browse/?page={index}"
    try:
        return index, page(url, cache / f"listing-{index}.html")
    except OSError:
        return index, None


def catalog(cache):
    found = {}
    missing = []
    with ThreadPoolExecutor(max_workers=3) as workers:
        results = list(workers.map(partial(listing, cache), range(1, 10)))
    for index, contents in results:
        if contents is None:
            missing.append(index)
            continue
        for anchor in contents.select("a.list-group-item[href]"):
            project = PROJECT_LINK.fullmatch(anchor["href"])
            if not project:
                continue
            category = anchor.select_one("div.default-show")
            title = anchor.select_one("div.border-left")
            group = category.get_text(" ", strip=True)
            name = title.get_text(" ", strip=True).removesuffix(f" ({group})")
            found[project.group(1)] = {"category": group, "title": name}
    return found, missing


def label_kind(name):
    name = name.lower()
    if re.search(r"full\W*text|^full$", name):
        return "full_text"
    if re.search(r"title\W*(?:and\W+)?abstract|\bti\W*ab\b|\bta\s+screen", name):
        return "title_abstract"
    if re.search(r"\b(?:excluded|exclusions?|exclude)\b", name):
        return "excluded"
    if re.search(r"\b(?:included|inclusions?|include)\b", name):
        return "included"
    return None


def collect(item, cache):
    identifier, item_data = item
    endpoint = f"{HERO}/project/{identifier}/?page=1"
    try:
        soup = page(endpoint, cache / f"project-{identifier}.html")
    except OSError as error:
        return identifier, item_data | {"error": f"{type(error).__name__}: {error}"}
    tags = {}
    elements = soup.select("input[name=usages][data-tag-depth][value]")
    ids_by_dom = {element.get("id"): element["value"] for element in elements}
    for element in elements:
        tag = soup.find("label", attrs={"for": element.get("id")})
        if tag is None:
            continue
        match = COUNT.fullmatch(tag.get_text(" ", strip=True))
        if match is not None:
            name, count = match.groups()
            tags[element["value"]] = {"name": name, "count": int(count.replace(",", "")),
                                      "parent": ids_by_dom.get(element.get("data-tag-parent")),
                                      "kind": label_kind(name)}
    for key, value in tags.items():
        value["id"] = key
    first = [value for value in tags.values() if value["kind"] == "title_abstract"]
    split = []
    for tag in first:
        children = [value for value in tags.values() if value["parent"] == tag["id"]]
        positives = [x for x in children if x["kind"] in {"included", "full_text"} and x["count"]]
        negatives = [x for x in children if x["kind"] == "excluded" and x["count"]]
        if positives and negatives:
            split.append({"stage": tag, "positive_candidates": positives, "negative_candidates": negatives})
    return identifier, item_data | {"first_stage_tags": first, "visible_split_candidates": split,
                                    "all_decision_like_tags": [t for t in tags.values() if t["kind"]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    projects, missing = catalog(args.cache)
    print(f"Read {len(projects)} listed projects. Unavailable catalog pages: {missing}", flush=True)
    with ThreadPoolExecutor(max_workers=4) as workers:
        entries = dict(workers.map(partial(collect, cache=args.cache), projects.items()))
    counts = Counter("unavailable" if "error" in row else "read" for row in entries.values())
    output = {"projects_seen_in_catalog": len(entries), "unavailable_catalog_pages": missing,
              "retrieval": dict(counts),
              "with_explicit_first_stage_tags": sum(bool(row.get("first_stage_tags")) for row in entries.values()),
              "with_hierarchical_split_candidate": sum(bool(row.get("visible_split_candidates"))
                                                       for row in entries.values()),
              "scope": "Registry project counts and visible tag hierarchy only. Neither original label coverage "
                       "nor scientific family independence, permissions, or clinical scope is established.",
              "projects": entries}
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print({key: value for key, value in output.items() if key != "projects"})


if __name__ == "__main__":
    main()

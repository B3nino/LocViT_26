"""Preview and apply random-photo or capture-session dataset splits."""
import copy
import hashlib
import json
import random
from collections import Counter

from .core import UserError, sha

SPLITS = ("train", "val", "test")
REVIEWED = {"approved", "negative"}


def fingerprint(project):
    payload = json.dumps(project.data, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def capture_units(project, mode="groups"):
    rows = project.data["images"]
    reviewed = [row for row in rows if row["status"] in REVIEWED]
    if not reviewed:
        raise UserError("Finish reviewing some images before assigning dataset splits.")
    if mode == "groups" and any(not row.get("source_capture_group", row["group"]).strip()
                                or row.get("source_capture_group", row["group"]).strip() == "ungrouped" for row in reviewed):
        raise UserError("Assign capture sessions first. In Library, select photos from one session and choose Set capture group.")

    # Equal normalized pixels also join groups, including transitive links.
    parents = {}

    def find(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    by_pixels = {}
    grouped = []
    for row in rows:
        group = row.get("source_capture_group", row["group"]).strip()
        key = ("group", group) if mode == "groups" and group and group != "ungrouped" else ("image", row["id"])
        find(key)
        path = project.image_path(row)
        if not path.is_file() and row["status"] in REVIEWED:
            raise UserError(row["name"] + ": missing image. Restore the file before splitting.")
        if path.is_file():
            digest = sha(path)
            if digest in by_pixels:
                parents[find(key)] = find(by_pixels[digest])
            else:
                by_pixels[digest] = key
        grouped.append((row, key))

    components = {}
    for row, key in grouped:
        components.setdefault(find(key), []).append(row)
    return [unit for unit in components.values() if any(row["status"] in REVIEWED for row in unit)]


def make_plan(project, assignments, ratios=None):
    counts = Counter({split: 0 for split in SPLITS})
    changes = 0
    for row in project.data["images"]:
        split = assignments.get(row["id"], row["split"])
        changes += split != row["split"]
        if row["status"] in REVIEWED:
            counts[split] += 1
    return {"fingerprint": fingerprint(project), "assignments": assignments,
            "counts": dict(counts), "changed_images": changes, "ratios": ratios,
            "warnings": []}


def image_targets(total, ratios):
    counts = {split: total * ratios[split] // 100 for split in SPLITS}
    ranked = sorted(SPLITS, key=lambda split: -(total * ratios[split] % 100))
    for split in ranked[:total - sum(counts.values())]:
        counts[split] += 1
    for split in SPLITS:
        if ratios[split] > 0 and not counts[split]:
            donor = max(SPLITS, key=lambda name: counts[name])
            counts[donor] -= 1
            counts[split] += 1
    return counts


def plan_balanced_split(project, ratios, mode="groups", seed=0):
    if (set(ratios) != set(SPLITS) or any(type(value) is not int or value < 0 for value in ratios.values())
            or sum(ratios.values()) != 100 or ratios["train"] == 0 or ratios["val"] == 0):
        raise UserError("Choose percentages totaling 100, with training and validation greater than zero.")
    if mode not in {"images", "groups"}:
        raise UserError("Choose Random photos or Keep capture groups.")
    units = capture_units(project, mode)
    active = [split for split in SPLITS if ratios[split] > 0]
    if len(units) < len(active):
        if mode == "images":
            raise UserError(f"Only {len(units)} distinct finished photo(s) are available for {len(active)} sets. "
                            "Add photos, or set Test to 0% when only two distinct photos exist.")
        raise UserError(f"Only {len(units)} independent capture group(s) are available for {len(active)} sets. "
                        "Use genuine separate sessions, or set Test to 0% when only two groups exist. "
                        "A capture group identifies a photo session or burst. Label separate sessions in Library.")
    sizes = [sum(row["status"] in REVIEWED for row in unit) for unit in units]
    total = sum(sizes)
    requested = image_targets(total, ratios)
    targets = {split: requested[split] if mode == "images" else total * ratios[split] / 100 for split in active}
    counts = dict.fromkeys(active, 0)

    def error(values):
        return sum((values[split] - targets[split]) ** 2 / max(targets[split], 1) for split in active)

    order = sorted(range(len(units)), key=lambda index: min(row["id"] for row in units[index]))
    if mode == "images":
        random.Random(seed).shuffle(order)
    order.sort(key=lambda index: -sizes[index])
    chosen = {}
    for position, index in enumerate(order):
        empty = [split for split in active if not counts[split]]
        choices = empty if len(order) - position == len(empty) else active
        scored = []
        for split in choices:
            proposed = dict(counts)
            proposed[split] += sizes[index]
            scored.append((error(proposed), SPLITS.index(split), split))
        selected = min(scored)[2]
        counts[selected] += sizes[index]
        chosen[index] = selected

    # Move whole groups to improve the greedy allocation, retaining nonempty sets.
    for _ in range(8):
        improved = False
        for index in order:
            source = chosen[index]
            if counts[source] == sizes[index]:
                continue
            best = error(counts)
            destination = source
            for split in active:
                candidate = dict(counts)
                candidate[source] -= sizes[index]
                candidate[split] += sizes[index]
                score = error(candidate)
                if score < best - 1e-9:
                    best, destination = score, split
            if destination != source:
                counts[source] -= sizes[index]
                counts[destination] += sizes[index]
                chosen[index] = destination
                improved = True
        if not improved:
            break

    assignments = {row["id"]: chosen[index] for index, unit in enumerate(units) for row in unit}
    plan = make_plan(project, assignments, dict(ratios))
    plan["mode"] = mode
    plan["seed"] = seed if mode == "images" else None
    plan["target_counts"] = requested
    plan["groups"] = {}
    for index, unit in enumerate(units):
        token = hashlib.sha256("|".join(sorted(row["id"] for row in unit)).encode()).hexdigest()[:16]
        for row in unit:
            plan["groups"][row["id"]] = (f"auto-{chosen[index]}-{token}" if mode == "images"
                                            else row.get("source_capture_group", row["group"]).strip())
    plan["changed_images"] = sum(row["split"] != assignments.get(row["id"], row["split"])
                                 or row["group"] != plan["groups"].get(row["id"], row["group"])
                                 for row in project.data["images"])
    plan["allocation_units"] = len(units)
    if mode == "groups":
        plan["independent_groups"] = len(units)
    if mode == "images":
        plan["warnings"].append("Random photo split. Generated group names identify photos; photos from the same capture session may appear in different sets.")
        if plan["counts"] != requested:
            plan["warnings"].append("Exact duplicate photos stay together, so counts differ from the requested percentages.")
    else:
        plan["warnings"].append("Counts are approximate because whole capture groups and identical images stay together.")
    for split in active:
        present = {box["class"] for row in project.data["images"]
                   if row["status"] in REVIEWED and assignments.get(row["id"]) == split for box in row["boxes"]}
        missing = [name for index, name in enumerate(project.data["classes"]) if index not in present]
        if missing:
            plan["warnings"].append(split + " has no labeled examples of " + ", ".join(missing))
    return plan


def plan_conflict_fix(project):
    assignments = {}
    groups = {}
    for unit in capture_units(project):
        votes = Counter(row["split"] for row in unit if row["status"] in REVIEWED and row["split"] in SPLITS)
        target = max(SPLITS, key=lambda split: votes[split])
        assignments.update({row["id"]: target for row in unit})
        groups.update({row["id"]: row.get("source_capture_group", row["group"]).strip() for row in unit})
    plan = make_plan(project, assignments)
    plan["groups"] = groups
    plan["mode"] = "groups"
    plan["changed_images"] = sum(row["split"] != assignments.get(row["id"], row["split"])
                                 or row["group"] != groups.get(row["id"], row["group"])
                                 for row in project.data["images"])
    if not plan["counts"]["train"] or not plan["counts"]["val"]:
        plan["warnings"].append("Split conflicts can be repaired, but training also needs separate capture groups in Train and Validation.")
    return plan


def apply_split_plan(project, plan):
    if fingerprint(project) != plan["fingerprint"]:
        raise UserError("The project changed after this preview. Preview the split again.")
    if any(split not in SPLITS for split in plan["assignments"].values()):
        raise UserError("Invalid dataset split in preview.")
    previous = copy.deepcopy(project.data)
    undo, redo = list(project.undo_stack), list(project.redo_stack)
    project.checkpoint()
    try:
        for row in project.data["images"]:
            row["split"] = plan["assignments"].get(row["id"], row["split"])
            if row["id"] in plan.get("groups", {}):
                if plan.get("mode") == "images":
                    row.setdefault("source_capture_group", row["group"])
                row["group"] = plan["groups"][row["id"]]
        if plan["ratios"]:
            project.data["split_ratios"] = plan["ratios"]
        project.data["split_mode"] = plan.get("mode", "groups")
        project.data["split_seed"] = plan.get("seed")
        project.save("Applied " + project.data["split_mode"] + " split: " + json.dumps(plan["counts"]))
    except Exception:
        project.data = previous
        project.undo_stack, project.redo_stack = undo, redo
        raise

"""Index real IFC tasks, inherited assignments and actual finish dates."""

import ifcopenshell as ifc
import sys
from pathlib import Path
from scan import table


def index(path):
    f = ifc.open(str(path))
    tasks = {
        t.id(): dict(
            task=t.Identification,
            name=t.Name,
            finish=t.TaskTime.ActualFinish if t.TaskTime else None,
            uid=t.GlobalId,
        )
        for t in f.by_type("IfcTask")
    }
    rels = {}
    for r in f.by_type("IfcRelAssignsToProduct"):
        for t in r.RelatedObjects:
            if t.id() in tasks:
                rels.setdefault(r.RelatingProduct.id(), set()).add(t.id())
    for r in f.by_type("IfcRelAssignsToProcess"):
        if r.RelatingProcess.id() in tasks:
            for x in r.RelatedObjects:
                rels.setdefault(x.id(), set()).add(r.RelatingProcess.id())
    parents = {}
    for k in ("IfcRelAggregates", "IfcRelNests"):
        for r in f.by_type(k):
            for x in r.RelatedObjects:
                parents.setdefault(x.id(), set()).add(r.RelatingObject.id())

    def active(i, seen):
        if i in seen:
            return set()
        result = rels.get(i, set()).copy()
        for p in parents.get(i, []):
            result.update(active(p, seen | {i}))
        return result

    elems = []
    for e in f.by_type("IfcProduct"):
        ids = sorted(active(e.id(), set()))
        elems.append(
            dict(
                guid=e.GlobalId,
                ifc=e.is_a(),
                name=e.Name,
                task="|".join(str(tasks[t]["task"]) for t in ids),
                finish="|".join(str(tasks[t]["finish"] or "") for t in ids),
            )
        )
    return list(tasks.values()), elems


if __name__ == "__main__":
    for name, rows in zip(["tasks", "products"], index(sys.argv[1])):
        table(Path(sys.argv[2]) / (name + ".csv"), rows)

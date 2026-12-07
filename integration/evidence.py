"""
integration/evidence.py - the subgraph shown in the retrieval trace (Section 5, point 3).

Only templates whose answer is a set of nodes and edges have an evidence query (race podium,
biggest grid gain, fastest pit stop, youngest winner, a driver or circuit profile). Aggregates
(a sum, an average, a count) have none: the trace then shows just the value.
Each query uses the same parameters as its template and the Milestone 2 relationship directions.
"""

EVIDENCE = {
    "race_podium": """
MATCH p1 = (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {name: $race_name, year: $year}),
      p2 = (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.positionOrder <= 3
RETURN p1, p2 ORDER BY r.positionOrder LIMIT 3""",
    "grid_gain": """
MATCH (ra:Race {year: $year})-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuit_id})
MATCH p1 = (r:Result)-[:FOR_RACE]->(ra), p2 = (r)-[:BY_DRIVER]->(d:Driver),
      p3 = (ra)-[:AT_CIRCUIT]->(c)
WHERE r.grid > 0 AND r.position IS NOT NULL
RETURN p1, p2, p3 ORDER BY r.grid - r.position DESC LIMIT 5""",
    "fastest_pit_stop": """
MATCH p1 = (p:PitStop)-[:FOR_RACE]->(ra:Race {name: $race_name, year: $year}),
      p2 = (p)-[:BY_DRIVER]->(d:Driver)
RETURN p1, p2 ORDER BY p.milliseconds ASC LIMIT 3""",
    "youngest_winner": """
MATCH p1 = (d:Driver)<-[:BY_DRIVER]-(r:Result {positionOrder: 1})-[:FOR_RACE]->(ra:Race)
WHERE d.dob IS NOT NULL
RETURN p1 ORDER BY duration.inDays(d.dob, ra.date).days ASC LIMIT 3""",
    "driver_profile": "MATCH (d:Driver {driverId: $driver_id}) RETURN d LIMIT 1",
    "circuit_info": """
MATCH p = (ra:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuit_id})
WHERE ra.year >= $year_from AND ra.year <= $year_to
RETURN p ORDER BY ra.year DESC LIMIT 5""",
}

_CAPTION = {
    "Driver": lambda p: "{} {}".format(p.get("forename", ""), p.get("surname", "")).strip(),
    "Constructor": lambda p: p.get("constructor_name"),
    "Circuit": lambda p: p.get("circuit_name"),
    "Race": lambda p: "{} {}".format(p.get("name"), p.get("year")),
    "Result": lambda p: "P{}".format(p["positionOrder"]) if "positionOrder" in p
    else "Result {}".format(p.get("resultId")),
    "PitStop": lambda p: "Stop {} (lap {}, {})".format(p.get("stop"), p.get("lap"), p.get("duration")),
    "Season": lambda p: str(p.get("year")),
    "Status": lambda p: p.get("status"),
    "Qualifying": lambda p: "Q-pos {}".format(p.get("position")),
}
_COLOR = {"Driver": "#cfe8ff", "Constructor": "#ffe3b3", "Circuit": "#d8f0d0", "Race": "#f6d6f0",
          "Result": "#f2f2f2", "PitStop": "#ffd6d6", "Season": "#e6e0ff", "Status": "#eeeeee",
          "Qualifying": "#fff6b3"}


def _plain(v):
    return v.iso_format() if hasattr(v, "iso_format") else v


def _node(n):
    label = sorted(n.labels)[0] if n.labels else "Node"
    props = {k: _plain(v) for k, v in dict(n).items()}
    caption = _CAPTION.get(label, lambda p: label)(props) or label
    return {"id": getattr(n, "element_id", None) or str(n.id), "label": label,
            "caption": caption, "props": props}


def _walk(value, nodes, edges):
    if value is None:
        return
    if isinstance(value, (list, tuple)):
        for v in value:
            _walk(v, nodes, edges)
    elif hasattr(value, "nodes") and hasattr(value, "relationships"):      # Path
        for n in value.nodes:
            _walk(n, nodes, edges)
        for r in value.relationships:
            _walk(r, nodes, edges)
    elif hasattr(value, "start_node") and hasattr(value, "type"):          # Relationship
        a, b = _node(value.start_node), _node(value.end_node)
        nodes.setdefault(a["id"], a)
        nodes.setdefault(b["id"], b)
        edges.setdefault((a["id"], value.type, b["id"]),
                         {"source": a["id"], "type": value.type, "target": b["id"]})
    elif hasattr(value, "labels"):                                          # Node
        n = _node(value)
        nodes.setdefault(n["id"], n)


def build_subgraph(records):
    """records: iterable of record-like objects (.values()) holding paths/nodes/relationships."""
    nodes, edges = {}, {}
    for rec in records:
        _walk(list(rec.values()), nodes, edges)
    if not nodes:
        return None
    by_id = nodes
    edge_list = list(edges.values())
    patterns = sorted({"({})-[:{}]->({})".format(by_id[e["source"]]["label"], e["type"],
                                                  by_id[e["target"]]["label"]) for e in edge_list})
    statements = ["({} '{}')-[:{}]->({} '{}')".format(
        by_id[e["source"]]["label"], by_id[e["source"]]["caption"], e["type"],
        by_id[e["target"]]["label"], by_id[e["target"]]["caption"]) for e in edge_list][:40]
    return {"nodes": list(nodes.values()), "edges": edge_list,
            "patterns": patterns, "statements": statements}


def fetch_subgraph(session, template, params):
    cypher = EVIDENCE.get(template)
    if cypher is None:
        return None
    return build_subgraph(session.run(cypher, params))


def to_dot(sg):
    """Graphviz DOT source for st.graphviz_chart (drawn in the browser, no Graphviz install)."""
    esc = lambda s: str(s).replace("\\", "\\\\").replace('"', '\\"')
    lines = ["digraph G {", "rankdir=LR;", 'node [shape=box, style="rounded,filled", fontname="Helvetica"];']
    for n in sg["nodes"]:
        lines.append('"{}" [label="{}\\n({})", fillcolor="{}"];'.format(
            esc(n["id"]), esc(n["caption"]), esc(n["label"]), _COLOR.get(n["label"], "#ffffff")))
    for e in sg["edges"]:
        lines.append('"{}" -> "{}" [label="{}", fontsize=10];'.format(
            esc(e["source"]), esc(e["target"]), esc(e["type"])))
    lines.append("}")
    return "\n".join(lines)

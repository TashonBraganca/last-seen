"""Build a walking and rail graph with approximately 250 m display zones."""
import argparse
import json
from math import cos, floor, radians
from pathlib import Path

# Approximate station search centres, in corridor order. OSM resolves the stations.
STATIONS = (
    ("Diva", 19.188, 73.042),
    ("Kopar", 19.213, 73.078),
    ("Dombivli", 19.219, 73.087),
    ("Thakurli", 19.227, 73.097),
    ("Kalyan", 19.236, 73.131),
    ("Vithalwadi", 19.231, 73.149),
    ("Ulhasnagar", 19.222, 73.163),
    ("Ambernath", 19.209, 73.186),
    ("Badlapur", 19.167, 73.238),
)
ZONE_METRES = 250


def zone_id(lat, lon):
    north = (lat - 19) * 111_320
    east = (lon - 73) * 111_320 * cos(radians(19))
    return f"{floor(east / ZONE_METRES)}:{floor(north / ZONE_METRES)}"


def node(lat, lon, station=None):
    return {"lat": lat, "lon": lon, "zone": zone_id(lat, lon), "station": station}


def edge(start, end, metres, mode):
    speed_kmh = {"walk": 4.0, "rail": 40.0}[mode]
    return {"from": start, "to": end, "length_m": metres, "mode": mode,
            "travel_min": metres / (speed_kmh * 1000 / 60)}


def station_key(name):
    return f"station:{name}"


def fixture():
    nodes, edges = {}, []
    previous = None
    for name, lat, lon in STATIONS:
        station = station_key(name)
        street = f"fixture:{name}"
        nodes[station] = node(lat, lon, name)
        nodes[street] = node(lat + .001, lon)
        edges.extend([edge(station, street, 112, "walk"), edge(street, station, 112, "walk")])
        if previous:
            edges.extend([edge(previous, station, 2400, "rail"),
                          edge(station, previous, 2400, "rail")])
        previous = station
    return nodes, edges


def import_osm():
    import networkx as nx
    import osmnx as ox

    nodes, edges, resolved = {}, [], []
    walk_parts = []
    for name, lat, lon in STATIONS:
        nearby = ox.features.features_from_point((lat, lon), {"railway": "station"}, dist=1100)
        names = nearby["name"].fillna("").str.casefold().str.replace(" ", "")
        matches = nearby[names.str.replace("ambarnath","ambernath",regex=False).str.contains(name.casefold(), regex=False)]
        if matches.empty:
            raise ValueError(f"Could not resolve OSM railway station {name}")
        points = matches.geometry.representative_point()
        point = min(points, key=lambda p: ox.distance.great_circle(lat, lon, p.y, p.x))
        resolved.append((name, point.y, point.x))
        walk_parts.append(ox.graph.graph_from_point((point.y, point.x), dist=2000,
                                                   network_type="walk", simplify=False))
    walk = ox.simplification.simplify_graph(nx.compose_all(walk_parts))
    for key, data in walk.nodes(data=True):
        nodes[f"walk:{key}"] = node(data["y"], data["x"])
    for start, end, data in walk.edges(data=True):
        edges.append(edge(f"walk:{start}", f"walk:{end}", data["length"], "walk"))

    rail = ox.graph.graph_from_bbox((73.01, 19.13, 73.27, 19.27), network_type="all",
                                   custom_filter='["railway"="rail"]', retain_all=True)
    rail = ox.convert.to_undirected(rail)
    rail_stops = []
    for name, lat, lon in resolved:
        station = station_key(name)
        nodes[station] = node(lat, lon, name)
        walk_id = f"walk:{ox.distance.nearest_nodes(walk, lon, lat)}"
        street = nodes[walk_id]
        metres = ox.distance.great_circle(lat, lon, street["lat"], street["lon"])
        edges.extend([edge(station, walk_id, metres, "walk"), edge(walk_id, station, metres, "walk")])
        rail_stops.append((station, ox.distance.nearest_nodes(rail, lon, lat)))
    for (start, a), (end, b) in zip(rail_stops, rail_stops[1:]):
        if a == b:
            raise ValueError(f"Rail stops {start} and {end} snapped to the same node")
        metres = nx.shortest_path_length(rail, a, b, weight="length")
        edges.extend([edge(start, end, metres, "rail"), edge(end, start, metres, "rail")])
    return nodes, edges


def build(use_fixture=False):
    nodes, edges = fixture() if use_fixture else import_osm()
    zones = {}
    for key, record in nodes.items():
        zones.setdefault(record["zone"], []).append(key)
    return {"synthetic": use_fixture,
            "source": "Synthetic fixture" if use_fixture else "OpenStreetMap contributors (ODbL)",
            "stop_order": [station_key(name) for name, _, _ in STATIONS],
            "zone_size_m": ZONE_METRES, "nodes": nodes, "edges": edges, "zones": zones}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true", help="Use offline synthetic graph")
    parser.add_argument("--out", type=Path, default=Path("data/corridor.json"))
    args = parser.parse_args()
    corridor = build(args.fixture)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(corridor) + "\n", encoding="utf-8")
    print(f'{corridor["source"]}: {len(corridor["nodes"])} nodes, '
          f'{len(corridor["edges"])} edges, {len(corridor["zones"])} zones')


if __name__ == "__main__":
    main()

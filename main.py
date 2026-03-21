import time
from collections import defaultdict

import numpy as np
import requests


BASE = "https://api.ainm.no"
PROB_FLOOR = 0.01
CLASS_COUNT = 6
VIEWPORT_SIZE = 15 


def get_session():
    session = requests.Session()
    session.cookies.set(
        "access_token",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiI5ODVkMGU4Yi0xYWJjLTQ1M2UtYmY2ZC03NTYwMjEwMGU1YTkiLCJlbWFpbCI6Im1pYW5vcnZvbGxAZ21haWwuY29tIiwiaXNfYWRtaW4iOmZhbHNlLCJleHAiOjE3NzQ1NDkzMzl9.fcXN15CXTWVuaH_2wUJbFqknXKuCMzVk3yUeGcymvI0",
    )
    return session


def fetch_active_round(session):
    rounds = session.get(f"{BASE}/astar-island/rounds", timeout=30).json()
    active = next((round_data for round_data in rounds if round_data["status"] == "active"), None)
    if active is None:
        raise RuntimeError("No active round found.")
    return active


def fetch_round_detail(session, round_id):
    return session.get(f"{BASE}/astar-island/rounds/{round_id}", timeout=30).json()


def fetch_budget(session):
    return session.get(f"{BASE}/astar-island/budget", timeout=30).json()


def query_sim(session, round_id, seed_index, viewport_x, viewport_y, viewport_w=VIEWPORT_SIZE, viewport_h=VIEWPORT_SIZE):
    response = session.post(
        f"{BASE}/astar-island/simulate",
        json={
            "round_id": round_id,
            "seed_index": seed_index,
            "viewport_x": viewport_x,
            "viewport_y": viewport_y,
            "viewport_w": viewport_w,
            "viewport_h": viewport_h,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def submit_prediction(session, round_id, seed_index, prediction):
    response = session.post(
        f"{BASE}/astar-island/submit",
        json={
            "round_id": round_id,
            "seed_index": seed_index,
            "prediction": prediction.tolist(),
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def class_index_from_grid_value(grid_value):
    if grid_value in (10, 11, 0):
        return 0
    if grid_value in (1, 2, 3, 4, 5):
        return grid_value
    return 0


def empty_prediction(height, width):
    return np.zeros((height, width, CLASS_COUNT), dtype=float)


def gaussian_kernel(size=5, sigma=1.25):
    radius = size // 2
    axis = np.arange(-radius, radius + 1, dtype=float)
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    kernel /= kernel.sum()
    return kernel


def smooth_2d(values, kernel):
    radius = kernel.shape[0] // 2
    padded = np.pad(values, radius, mode="edge")
    smoothed = np.zeros_like(values, dtype=float)

    for y in range(values.shape[0]):
        for x in range(values.shape[1]):
            window = padded[y : y + kernel.shape[0], x : x + kernel.shape[1]]
            smoothed[y, x] = np.sum(window * kernel)

    return smoothed


def smooth_counts(counts, sigma=1.1):
    kernel = gaussian_kernel(size=5, sigma=sigma)
    smoothed = np.zeros_like(counts, dtype=float)
    for class_index in range(counts.shape[-1]):
        smoothed[:, :, class_index] = smooth_2d(counts[:, :, class_index], kernel)
    return smoothed


def nearest_distance_map(points, width, height, max_distance):
    distance_map = np.full((height, width), float(max_distance), dtype=float)
    if not points:
        return distance_map

    for y in range(height):
        for x in range(width):
            best = float(max_distance)
            for px, py in points:
                distance = abs(px - x) + abs(py - y)
                if distance < best:
                    best = distance
            distance_map[y, x] = min(best, max_distance)

    return distance_map


def build_influence_maps(initial_grid, settlements):
    height = len(initial_grid)
    width = len(initial_grid[0])

    settlement_points = [(item["x"], item["y"]) for item in settlements if item.get("alive", True)]
    coastal_points = []
    forest_points = []
    ruin_capable_points = []

    for y in range(height):
        for x in range(width):
            cell = initial_grid[y][x]
            if cell == 4:
                forest_points.append((x, y))
            if cell in (4, 11, 0) or (x, y) in settlement_points:
                ruin_capable_points.append((x, y))
            if is_coastal(initial_grid, x, y):
                coastal_points.append((x, y))

    settlement_distance = nearest_distance_map(settlement_points, width, height, max_distance=12)
    coastal_distance = nearest_distance_map(coastal_points, width, height, max_distance=8)
    forest_distance = nearest_distance_map(forest_points, width, height, max_distance=8)
    ruin_distance = nearest_distance_map(ruin_capable_points, width, height, max_distance=10)

    return {
        "settlement_distance": settlement_distance,
        "coastal_distance": coastal_distance,
        "forest_distance": forest_distance,
        "ruin_distance": ruin_distance,
    }


def build_static_prior(initial_grid, settlements):
    height = len(initial_grid)
    width = len(initial_grid[0])
    prediction = empty_prediction(height, width)
    influence = build_influence_maps(initial_grid, settlements)

    settlement_positions = {(item["x"], item["y"]): item for item in settlements}

    for y in range(height):
        for x in range(width):
            cell = initial_grid[y][x]
            probs = np.full(CLASS_COUNT, PROB_FLOOR, dtype=float)
            settlement_pressure = max(0.0, 1.0 - influence["settlement_distance"][y, x] / 8.0)
            coastal_pressure = max(0.0, 1.0 - influence["coastal_distance"][y, x] / 4.0)
            forest_pressure = max(0.0, 1.0 - influence["forest_distance"][y, x] / 4.0)
            ruin_pressure = max(0.0, 1.0 - influence["ruin_distance"][y, x] / 5.0)

            if cell == 5:
                probs[5] += 0.90
            elif cell == 4:
                probs[4] += 0.55
                probs[0] += 0.15
                probs[3] += 0.10 + 0.12 * settlement_pressure
                probs[1] += 0.06 + 0.08 * settlement_pressure
                probs[2] += 0.01 + 0.03 * settlement_pressure * coastal_pressure
            elif (x, y) in settlement_positions:
                has_port = settlement_positions[(x, y)].get("has_port", False)
                probs[1] += 0.30
                probs[2] += 0.24 if has_port else 0.07
                probs[3] += 0.18
                probs[0] += 0.12
                probs[4] += 0.05
            else:
                probs[0] += 0.62 - 0.16 * settlement_pressure - 0.04 * ruin_pressure
                probs[4] += 0.06 + 0.10 * forest_pressure
                probs[3] += 0.03 + 0.18 * settlement_pressure + 0.10 * ruin_pressure
                probs[1] += 0.02 + 0.22 * settlement_pressure
                probs[2] += 0.005 + 0.08 * settlement_pressure * coastal_pressure

            if cell != 5:
                probs[1] += 0.08 * settlement_pressure
                probs[3] += 0.05 * ruin_pressure
                probs[0] += 0.04 * coastal_pressure
                probs[4] += 0.03 * forest_pressure
                if cell not in (10, 5):
                    probs[2] += 0.04 * settlement_pressure * coastal_pressure

            prediction[y, x] = normalize_probs(probs)

    return prediction


def normalize_probs(prob_vector):
    prob_vector = np.maximum(prob_vector, PROB_FLOOR)
    return prob_vector / prob_vector.sum()


def normalize_tensor(prediction):
    prediction = np.maximum(prediction, PROB_FLOOR)
    return prediction / prediction.sum(axis=-1, keepdims=True)


def blend_probs(base_probs, observed_probs, observed_weight):
    return normalize_probs(base_probs * (1.0 - observed_weight) + observed_probs * observed_weight)


def viewport_candidates(width, height, viewport_size):
    x_positions = sorted({0, max(0, (width - viewport_size) // 2), max(0, width - viewport_size)})
    y_positions = sorted({0, max(0, (height - viewport_size) // 2), max(0, height - viewport_size)})
    return [(x, y) for y in y_positions for x in x_positions]


def score_window(initial_grid, settlements, viewport_x, viewport_y, viewport_size):
    score = 0.0
    settlement_positions = {(item["x"], item["y"]): item for item in settlements}

    for y in range(viewport_y, min(len(initial_grid), viewport_y + viewport_size)):
        for x in range(viewport_x, min(len(initial_grid[0]), viewport_x + viewport_size)):
            cell = initial_grid[y][x]
            if cell == 5:
                continue
            if cell == 4:
                score += 1.0
            elif (x, y) in settlement_positions:
                score += 6.0
                if settlement_positions[(x, y)].get("has_port", False):
                    score += 2.0
            else:
                score += 0.3

            if is_coastal(initial_grid, x, y):
                score += 0.8

    return score


def is_coastal(initial_grid, x, y):
    height = len(initial_grid)
    width = len(initial_grid[0])
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nx = x + dx
        ny = y + dy
        if 0 <= nx < width and 0 <= ny < height and initial_grid[ny][nx] == 10:
            return True
    return False


def build_query_plan(detail, total_budget=50, broad_queries_per_seed=6):
    height = detail["map_height"]
    width = detail["map_width"]
    seeds_count = detail["seeds_count"]
    initial_states = detail["initial_states"]

    candidates = viewport_candidates(width, height, VIEWPORT_SIZE)
    broad_queries = []
    top_windows_per_seed = {}

    for seed_index in range(seeds_count):
        initial_grid = initial_states[seed_index]["grid"]
        settlements = initial_states[seed_index]["settlements"]
        ranked = sorted(
            candidates,
            key=lambda pos: score_window(initial_grid, settlements, pos[0], pos[1], VIEWPORT_SIZE),
            reverse=True,
        )
        chosen = ranked[:broad_queries_per_seed]
        top_windows_per_seed[seed_index] = ranked
        for viewport_x, viewport_y in chosen:
            broad_queries.append(
                {
                    "seed_index": seed_index,
                    "viewport_x": viewport_x,
                    "viewport_y": viewport_y,
                    "viewport_w": VIEWPORT_SIZE,
                    "viewport_h": VIEWPORT_SIZE,
                    "phase": "broad",
                }
            )

    remaining = max(0, total_budget - len(broad_queries))
    focused_queries = []
    cycle_offsets = [0, 1, 0, 2]

    for repeat_index in range(remaining):
        seed_index = repeat_index % seeds_count
        ranked = top_windows_per_seed[seed_index]
        window_index = cycle_offsets[(repeat_index // seeds_count) % len(cycle_offsets)] % len(ranked)
        viewport_x, viewport_y = ranked[window_index]
        focused_queries.append(
            {
                "seed_index": seed_index,
                "viewport_x": viewport_x,
                "viewport_y": viewport_y,
                "viewport_w": VIEWPORT_SIZE,
                "viewport_h": VIEWPORT_SIZE,
                "phase": "focus",
            }
        )

    return broad_queries + focused_queries


def collect_observations(session, round_id, plan):
    observations = defaultdict(list)

    for index, query in enumerate(plan, start=1):
        result = query_sim(
            session=session,
            round_id=round_id,
            seed_index=query["seed_index"],
            viewport_x=query["viewport_x"],
            viewport_y=query["viewport_y"],
            viewport_w=query["viewport_w"],
            viewport_h=query["viewport_h"],
        )
        observations[query["seed_index"]].append(
            {
                "query": query,
                "result": result,
            }
        )
        print(
            f"Query {index}/{len(plan)} "
            f"seed={query['seed_index']} "
            f"phase={query['phase']} "
            f"viewport=({query['viewport_x']},{query['viewport_y']}) "
            f"budget={result.get('queries_used', '?')}/{result.get('queries_max', '?')}"
        )
        time.sleep(0.25)

    return observations


def aggregate_seed_prediction(initial_state, seed_observations):
    initial_grid = initial_state["grid"]
    settlements = initial_state["settlements"]
    height = len(initial_grid)
    width = len(initial_grid[0])

    prediction = build_static_prior(initial_grid, settlements)
    counts = np.zeros((height, width, CLASS_COUNT), dtype=float)
    sample_hits = np.zeros((height, width), dtype=float)

    for observation in seed_observations:
        result = observation["result"]
        viewport = result["viewport"]
        grid = result["grid"]

        for local_y, row in enumerate(grid):
            for local_x, value in enumerate(row):
                global_x = viewport["x"] + local_x
                global_y = viewport["y"] + local_y
                class_index = class_index_from_grid_value(value)
                counts[global_y, global_x, class_index] += 1.0
                sample_hits[global_y, global_x] += 1.0

    smoothed_counts = smooth_counts(counts, sigma=1.1)
    smoothed_hits = smoothed_counts.sum(axis=-1)
    influence = build_influence_maps(initial_grid, settlements)

    for y in range(height):
        for x in range(width):
            if smoothed_hits[y, x] <= 0:
                continue

            observed = smoothed_counts[y, x] / smoothed_hits[y, x]
            local_support = min(1.0, smoothed_hits[y, x] / 2.5)
            settlement_pressure = max(0.0, 1.0 - influence["settlement_distance"][y, x] / 8.0)
            coastal_pressure = max(0.0, 1.0 - influence["coastal_distance"][y, x] / 4.0)

            adjusted = observed.copy()
            adjusted[1] += 0.10 * settlement_pressure
            adjusted[3] += 0.07 * settlement_pressure
            adjusted[0] += 0.05 * (1.0 - settlement_pressure)
            adjusted[2] += 0.06 * settlement_pressure * coastal_pressure
            adjusted = normalize_probs(adjusted)

            observed_weight = min(0.90, 0.30 + 0.35 * local_support)
            prediction[y, x] = blend_probs(prediction[y, x], adjusted, observed_weight)

    return normalize_tensor(prediction), sample_hits


def print_plan_summary(plan, seeds_count):
    print("Query plan summary:")
    for seed_index in range(seeds_count):
        seed_plan = [item for item in plan if item["seed_index"] == seed_index]
        broad_count = sum(1 for item in seed_plan if item["phase"] == "broad")
        focus_count = sum(1 for item in seed_plan if item["phase"] == "focus")
        windows = [(item["viewport_x"], item["viewport_y"]) for item in seed_plan]
        print(
            f"  Seed {seed_index}: {len(seed_plan)} queries "
            f"({broad_count} broad, {focus_count} focus) "
            f"{windows}"
        )


def main():
    session = get_session()
    active_round = fetch_active_round(session)
    round_id = active_round["id"]
    print(f"Active round: {active_round['round_number']} ({round_id})")

    detail = fetch_round_detail(session, round_id)
    budget = fetch_budget(session)

    width = detail["map_width"]
    height = detail["map_height"]
    seeds_count = detail["seeds_count"]
    queries_left = budget["queries_max"] - budget["queries_used"]
    if queries_left <= 0:
        raise RuntimeError("No queries left for the active round.")

    print(f"Round detail: {width}x{height}, {seeds_count} seeds, {queries_left} queries left")

    plan = build_query_plan(detail, total_budget=queries_left)
    print_plan_summary(plan, seeds_count)

    observations = collect_observations(session, round_id, plan)

    for seed_index in range(seeds_count):
        prediction, sample_hits = aggregate_seed_prediction(detail["initial_states"][seed_index], observations[seed_index])
        coverage = int(np.count_nonzero(sample_hits))
        avg_samples = sample_hits[sample_hits > 0].mean() if coverage else 0.0
        print(
            f"Seed {seed_index}: sampled {coverage}/{width * height} cells, "
            f"avg samples per observed cell {avg_samples:.2f}"
        )
        response = submit_prediction(session, round_id, seed_index, prediction)
        print(f"Submitted seed {seed_index}: {response['status']}")


if __name__ == "__main__":
    main()

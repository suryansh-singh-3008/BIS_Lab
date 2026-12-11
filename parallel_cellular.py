import random
from concurrent.futures import ThreadPoolExecutor
print("-----1BF24CS309(Suryansh_Singh)-----")

def traffic_cellular(grid_size=5, max_iter=100, min_green=10, max_green=90,
                     default_green=30, seed=None):
    if seed is not None:
        random.seed(seed)                       # leave seed=None for new values every run

    green_grid = [[default_green] * grid_size for _ in range(grid_size)]
    priority_grid = [[0] * grid_size for _ in range(grid_size)]
    coords = [(r, c) for r in range(grid_size) for c in range(grid_size)]
    overall_best = {"priority": -1}

    for iteration in range(1, max_iter + 1):
        # Traffic sensor readings for every cell (vehicle count, waiting time in s)
        sensor = {rc: (random.randint(0, 60), random.randint(0, 150)) for rc in coords}

        def compute_priority(rc):               # runs in parallel for every cell
            vehicles, wait = sensor[rc]
            priority = 0
            if wait > 120:
                priority += 15
            elif wait > 60:
                priority += 5
            if vehicles > 40:
                priority += 15
            elif vehicles > 20:
                priority += 5
            return priority

        with ThreadPoolExecutor() as pool:
            priorities = dict(zip(coords, pool.map(compute_priority, coords)))

        # Get highest-priority cell
        best_rc = max(coords, key=lambda rc: priorities[rc])
        best_priority = priorities[best_rc]
        best_green = green_grid[best_rc[0]][best_rc[1]]
        if best_priority > overall_best["priority"]:
            overall_best = {"priority": best_priority, "cell": best_rc,
                            "vehicles": sensor[best_rc][0], "wait": sensor[best_rc][1],
                            "iteration": iteration}

        # Parallel update of green duration
        new_green = [[0] * grid_size for _ in range(grid_size)]
        for (r, c) in coords:
            vehicles, _ = sensor[(r, c)]
            if vehicles > 40:
                new_duration = 60
            elif vehicles > 20:
                new_duration = 40
            elif priorities[(r, c)] > best_priority:
                new_duration = best_green
            else:
                new_duration = 20
            new_green[r][c] = max(min_green, min(max_green, new_duration))  # CLAMP
            priority_grid[r][c] = priorities[(r, c)]
        green_grid = new_green

    print("Final green duration grid (seconds)")
    for row in green_grid:
        print("  ".join(f"{v:>3}" for v in row))

    print("\nFinal priority grid")
    for row in priority_grid:
        print("  ".join(f"{v:>3}" for v in row))

    b = overall_best
    green_at_best = 60 if b["vehicles"] > 40 else 40 if b["vehicles"] > 20 else 20
    print(f"\nHighest priority found: {b['priority']} at cell({b['cell'][0]},{b['cell'][1]}) "
          f"in iteration {b['iteration']}.")
    print(f"Best cell: vehicles {b['vehicles']}, waiting {b['wait']}, green = {green_at_best}s")
    return green_grid, priority_grid

if __name__ == "__main__":
    traffic_cellular()
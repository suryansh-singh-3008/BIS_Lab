import json
import math
import random
print("-----1BF24CS309(Suryansh_Singh)-----")

def cuckoo_timetable(N=30, PA=0.25, max_it=100, patience=15, n_exams=15,
                     n_slots=10, n_rooms=4, n_students=80, seed=5):
    rng = random.Random(seed)
    room_cap = [30, 40, 50, 60]

    # Load data (synthetic here: replace with your real exam/student data)
    enrolled = [set(rng.sample(range(n_exams), rng.randint(3, 5)))
                for _ in range(n_students)]
    size = [sum(e in s for s in enrolled) for e in range(n_exams)]
    data = {"enrolled": enrolled, "size": size, "room_cap": room_cap[:n_rooms]}

    def init():  # a nest = (slot, room) for every exam
        return [(rng.randrange(n_slots), rng.randrange(n_rooms)) for _ in range(n_exams)]

    def evaluate(nest):  # lower is better
        penalty = 0
        for s in data["enrolled"]:
            slots = sorted(nest[e][0] for e in s)
            for a, b in zip(slots, slots[1:]):
                if a == b:
                    penalty += 10  # student clash
                elif b - a == 1:
                    penalty += 1   # back-to-back exams
        used = {}
        for e, (slot, room) in enumerate(nest):
            if (slot, room) in used:
                penalty += 50      # room double-booked
            used[(slot, room)] = e
            if data["size"][e] > data["room_cap"][room]:
                penalty += 5       # over room capacity
        return penalty

    def levy(beta=1.5):  # Mantegna's algorithm
        sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
                 (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
        return rng.gauss(0, sigma) / abs(rng.gauss(0, 1)) ** (1 / beta)

    def levy_repair(nest):
        new = nest[:]
        for _ in range(max(1, min(n_exams, int(abs(levy()) * 2) + 1))):
            e = rng.randrange(n_exams)
            new[e] = (rng.randrange(n_slots), rng.randrange(n_rooms))
        return new

    nests = [init() for _ in range(N)]
    nests = [(n, evaluate(n)) for n in nests]
    best_prev, no_improve = None, 0

    for it in range(1, max_it + 1):
        nests.sort(key=lambda t: t[1])  # sort nests by fitness ascending
        for i in range(N):              # Levy flights
            cand = levy_repair(nests[i][0])
            cf = evaluate(cand)
            j = rng.randrange(N)
            if cf < nests[j][1]:
                nests[j] = (cand, cf)

        nests.sort(key=lambda t: t[1])
        cut = int(N * (1 - PA))         # abandon the worst PA fraction
        for i in range(cut, N):
            n = init()
            nests[i] = (n, evaluate(n))
        nests.sort(key=lambda t: t[1])

        best = nests[0][1]
        no_improve = 0 if best_prev is None or best < best_prev else no_improve + 1
        best_prev = best if best_prev is None else min(best_prev, best)
        if it == 1 or it % 10 == 0:
            print(f"Iteration {it:>3} | Best fitness: {best}")
        if best == 0 or no_improve >= patience:  # converged
            print(f"Stopped at iteration {it}")
            break

    best_nest, best_fit = nests[0]
    timetable = [{"exam": e, "slot": s, "room": r} for e, (s, r) in enumerate(best_nest)]
    with open("timetable.json", "w") as f:
        json.dump({"fitness": best_fit, "timetable": timetable}, f, indent=2)
    print(f"Optimized examination timetable saved to timetable.json (fitness {best_fit})")
    return timetable

if __name__ == "__main__":
    cuckoo_timetable()
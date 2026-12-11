import random
print("-----1BF24CS309(Suryansh_Singh)-----")

def genetic_algorithm(N=4, L=5, Pc=0.8, Pm=0.1, max_gen=20):
    decode = lambda bits: int("".join(map(str, bits)), 2)
    population = [[random.randint(0, 1) for _ in range(L)] for _ in range(N)]
    best_x, best_fitness = 0, -1

    for gen in range(1, max_gen + 1):
        fitness = []
        total_fitness = 0
        for ind in population:
            x = decode(ind)
            f = x * x
            fitness.append(f)
            total_fitness += f
            if f > best_fitness:
                best_fitness, best_x = f, x

        def roulette():
            if total_fitness == 0:
                return population[random.randrange(N)]
            r = random.uniform(0.0, 1.0) * total_fitness
            cumulative = 0.0
            for i in range(N):
                cumulative += fitness[i]
                if r <= cumulative:
                    return population[i]
            return population[-1]

        new_population = []
        while len(new_population) < N:
            p1, p2 = roulette(), roulette()
            c1, c2 = p1[:], p2[:]
            if random.random() < Pc:  # single-point crossover
                point = random.randint(1, L - 1)
                c1, c2 = p1[:point] + p2[point:], p2[:point] + p1[point:]
            for child in (c1, c2):  # mutation
                for b in range(L):
                    if random.random() < Pm:
                        child[b] = 1 - child[b]
            new_population.append(c1)
            if len(new_population) < N:
                new_population.append(c2)
        population = new_population

        print(f"Gen {gen}: best x = {best_x}, f(x) = {best_fitness}, "
              f"avg fitness = {sum(fitness) / N:.1f}")

    print(f"\nBest x = {best_x}   Max f(x) = {best_fitness}")
    return best_x, best_fitness

if __name__ == "__main__":
    genetic_algorithm()
import random
print("-----1BF24CS309(Suryansh_Singh)-----")

def gene_expression_algorithm(N=6, L=5, Pc=0.8, Pm=0.05, max_gen=30,
                              tolerance_gens=10, lower=0, upper=31, tourn_size=2):
    f = lambda x: x * x

    def express(gene):
        integer_value = int("".join(map(str, gene)), 2)
        return lower + integer_value * (upper - lower) / (2 ** L - 1)

    def tournament_select(population, fitness):
        best = random.randrange(N)
        for _ in range(tourn_size - 1):
            c = random.randrange(N)
            if fitness[c] > fitness[best]:
                best = c
        return population[best]

    population = [[random.randint(0, 1) for _ in range(L)] for _ in range(N)]
    best_gene, best_x, best_fitness = None, 0, -1
    no_improve = 0

    for gen in range(1, max_gen + 1):
        x = [express(g) for g in population]
        fitness = [f(v) for v in x]
        improved = False
        for i in range(N):
            if fitness[i] > best_fitness:
                best_fitness, best_x = fitness[i], x[i]
                best_gene = population[i][:]
                improved = True
        no_improve = 0 if improved else no_improve + 1
        print(f"Gen {gen}: best x = {best_x:.0f}, f(x) = {best_fitness:.0f}, "
              f"avg = {sum(fitness) / N:.1f}")
        if no_improve >= tolerance_gens:
            print(f"No improvement for {tolerance_gens} generations, stopping.")
            break

        new_population = [best_gene[:]]  # elitism
        while len(new_population) < N:
            p1 = tournament_select(population, fitness)
            p2 = tournament_select(population, fitness)
            c1, c2 = p1[:], p2[:]
            if random.random() < Pc:
                point = random.randint(1, L - 1)
                for b in range(point, L):  # swap tail bits
                    c1[b], c2[b] = c2[b], c1[b]
            for child in (c1, c2):
                for b in range(L):
                    if random.random() < Pm:
                        child[b] = 1 - child[b]
            new_population.append(c1)
            if len(new_population) < N:
                new_population.append(c2)
        population = new_population

    print(f"\nBest gene = {''.join(map(str, best_gene))}")
    print(f"Best x = {best_x:.0f}   Maximum f(x) = {best_fitness:.0f}")
    return best_gene, best_x, best_fitness

if __name__ == "__main__":
    gene_expression_algorithm()

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define PI 3.14159265358979323846
#define LB -100.0
#define UB 100.0

#define N 30
#define D 10
#define TMAX 500

// Thread-local random number generator states
static uint64_t *rng_states;

// SplitMix64 seed generator
uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);

    z = (z ^ (z >> 30)) *
        0xBF58476D1CE4E5B9ULL;

    z = (z ^ (z >> 27)) *
        0x94D049BB133111EBULL;

    return z ^ (z >> 31);
}

// Initialize random number generators
void initializeRandom()
{
    int threads = omp_get_max_threads();

    rng_states = malloc(threads * sizeof(uint64_t));

    uint64_t seed = 42;

    for (int i = 0; i < threads; i++)
    {
        rng_states[i] = splitmix64(&seed);

        if (rng_states[i] == 0)
            rng_states[i] = i + 1;
    }
}

// Generate random integer state
uint64_t nextRandom()
{
    int tid = omp_get_thread_num();

    uint64_t x = rng_states[tid];

    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;

    rng_states[tid] = x;

    return x * 2685821657736338717ULL;
}

// Uniform random number between 0 and 1
double rand01()
{
    return (nextRandom() >> 11) *
           (1.0 / 9007199254740992.0);
}

// Uniform random number between two limits
double randRange(double low, double high)
{
    return low + (high - low) * rand01();
}

// Standard normal random number
double normalRandom()
{
    double u1 = rand01();
    double u2 = rand01();

    if (u1 < 1e-15)
        u1 = 1e-15;

    return sqrt(-2.0 * log(u1)) *
           cos(2.0 * PI * u2);
}

// Sphere objective function
double fitnessFunction(const double x[D])
{
    double sum = 0.0;

    for (int i = 0; i < D; i++)
    {
        sum += x[i] * x[i];
    }

    return sum;
}

// Initialize population
void initializePopulation(
    double position[N][D],
    int n, int d)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < d; j++)
        {
            position[i][j] = randRange(LB, UB);
        }
    }
}

// Evaluate all lemmings
void evaluatePopulation(
    const double position[N][D],
    double fitness[N],
    int n)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
    {
        fitness[i] = fitnessFunction(position[i]);
    }
}

// Calculate energy
double calculateEnergy(int t, int Tmax)
{
    double r = fmax(rand01(), 1e-15);

    return 4.0 *
        atan(1.0 - (double)t / Tmax) *
        log(1.0 / r);
}

// Boundary checking
void boundaryCheck(double x[D])
{
    for (int j = 0; j < D; j++)
    {
        x[j] = fmax(LB, fmin(UB, x[j]));
    }
}

// Long-distance migration
void longDistanceMigration(
    const double current[D],
    const double randomLemming[D],
    const double best[D],
    double next[D])
{
    double F = (rand01() < 0.5) ? 1.0 : -1.0;

    int d = D;

    for (int j = 0; j < d; j++)
    {
        double BM = normalRandom();
        double R = randRange(-1.0, 1.0);

        next[j] =
            best[j]
            + F * BM * R * (best[j] - current[j])
            + (1.0 - R) *
              (current[j] - randomLemming[j]);
    }
}

// Digging holes
void diggingHoles(
    const double current[D],
    const double randomLemming[D],
    const double best[D],
    double next[D],
    int t)
{
    double F = (rand01() < 0.5) ? 1.0 : -1.0;

    double L = rand01() *
        (1.0 + sin((double)t / 2.0));

    int d = D;

    for (int j = 0; j < d; j++)
    {
        next[j] =
            current[j]
            + F * L * (best[j] - randomLemming[j]);
    }
}

// Foraging for food
void foraging(
    const double current[D],
    const double best[D],
    double next[D])
{
    int d = D;

    double radiusSquared = 0.0;

    // Calculate Euclidean distance
    for (int j = 0; j < d; j++)
    {
        double diff = best[j] - current[j];

        radiusSquared += diff * diff;
    }

    double radius = sqrt(radiusSquared);

    double r = rand01();

    double spiral =
        radius *
        (sin(2.0 * PI * r) +
         cos(2.0 * PI * r));

    double F = (rand01() < 0.5) ? 1.0 : -1.0;

    double randomFactor = rand01();

    for (int j = 0; j < d; j++)
    {
        next[j] =
            best[j]
            + F * spiral * randomFactor * current[j];
    }
}

// Calculate Levy sigma
double levySigma()
{
    double beta = 1.5;

    double numerator =
        tgamma(1.0 + beta) *
        sin(PI * beta / 2.0);

    double denominator =
        tgamma((1.0 + beta) / 2.0) *
        beta *
        pow(2.0, (beta - 1.0) / 2.0);

    return pow(
        numerator / denominator,
        1.0 / beta);
}

// Predator avoidance
void predatorAvoidance(
    const double current[D],
    const double best[D],
    double next[D],
    int t, int Tmax)
{
    const double beta = 1.5;

    double sigma = levySigma();

    double G =
        2.0 * (1.0 - (double)t / Tmax);

    double F = (rand01() < 0.5) ? 1.0 : -1.0;

    int d = D;

    for (int j = 0; j < d; j++)
    {
        double u = sigma * normalRandom();

        double v = normalRandom();

        double levy =
            0.01 * u /
            pow(fabs(v) + 1e-12, 1.0 / beta);

        next[j] =
            best[j]
            + F * G * levy *
              (best[j] - current[j]);
    }
}

// Select the behavior and update one lemming
void updateLemming(
    const double current[D],
    const double randomA[D],
    const double randomB[D],
    const double best[D],
    double next[D],
    int t, int Tmax)
{
    double E = calculateEnergy(t, Tmax);

    double probability = rand01();

    if (E > 1.0)
    {
        // Exploration
        if (probability < 0.3)
        {
            longDistanceMigration(
                current, randomA, best, next);
        }
        else
        {
            diggingHoles(
                current, randomB, best, next, t);
        }
    }
    else
    {
        // Exploitation
        if (probability < 0.5)
        {
            foraging(current, best, next);
        }
        else
        {
            predatorAvoidance(
                current, best, next, t, Tmax);
        }
    }

    // Keep solution inside search space
    boundaryCheck(next);
}

// Find and update global best
void updateGlobalBest(
    const double position[N][D],
    const double fitness[N],
    double bestPosition[D],
    double *bestFitness,
    int n)
{
    // Sequential update avoids synchronization overhead
    for (int i = 0; i < n; i++)
    {
        if (fitness[i] < *bestFitness)
        {
            *bestFitness = fitness[i];

            for (int j = 0; j < D; j++)
            {
                bestPosition[j] = position[i][j];
            }
        }
    }
}

int main()
{
    // Initialize random number generators
    initializeRandom();

    // Algorithm parameters
    int n = N;
    int d = D;
    int Tmax = TMAX;

    // Population arrays
    double position[N][D] = {0};

    double newPosition[N][D] = {0};

    double fitness[N] = {0};
    double newFitness[N] = {0};

    double bestPosition[D] = {0};

    double bestFitness = 1e100;

    // Step 1: Initialize population
    initializePopulation(position, n, d);

    // Step 2: Initial fitness evaluation
    evaluatePopulation(position, fitness, n);

    // Step 3: Find initial global best
    updateGlobalBest(
        position,
        fitness,
        bestPosition,
        &bestFitness,
        n);

    printf("Starting Parallel Artificial Lemming Algorithm\n");

    printf("Number of OpenMP Threads: %d\n",
           omp_get_max_threads());

    double start = omp_get_wtime();

    // Main optimization loop
    for (int t = 1; t <= Tmax; t++)
    {
        // Update every lemming in parallel
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++)
        {
            // Select random lemmings
            int a = (int)randRange(0, n);
            int b = (int)randRange(0, n);

            // Ensure valid indices
            if (a > n - 1)
                a = n - 1;

            if (b > n - 1)
                b = n - 1;

            // Update using previous population
            updateLemming(
                position[i],
                position[a],
                position[b],
                bestPosition,
                newPosition[i],
                t,
                Tmax);
        }

        // Evaluate newly generated population
        evaluatePopulation(
            newPosition,
            newFitness,
            n);

        // Update historical global best
        updateGlobalBest(
            newPosition,
            newFitness,
            bestPosition,
            &bestFitness,
            n);

        // Swap populations in parallel
        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < d; j++)
            {
                double temp = position[i][j];

                position[i][j] = newPosition[i][j];

                newPosition[i][j] = temp;
            }
        }

        // Swap fitness arrays in parallel
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++)
        {
            double temp = fitness[i];

            fitness[i] = newFitness[i];

            newFitness[i] = temp;
        }

        // Print progress
        if (t % 50 == 0)
        {
            printf("Iteration: %d | Best Fitness: %e\n",
                   t, bestFitness);
        }
    }

    double end = omp_get_wtime();

    double executionTime = end - start;

    // Final results
    printf("\n========== PARALLEL ALA RESULTS ==========\n");

    printf("Best Fitness: %e\n", bestFitness);

    printf("Best Position:\n");

    for (int j = 0; j < d; j++)
    {
        printf("%g ", bestPosition[j]);
    }

    printf("\nExecution Time: %.6f seconds\n",
           executionTime);

    printf("Total Iterations: %d\n", Tmax);

    printf("Population Size: %d\n", n);

    printf("Dimensions: %d\n", d);

    printf("Threads Used: %d\n", omp_get_max_threads());

    free(rng_states);

    return 0;
}

//gcc-16 -O2 -fopenmp ALA_omp.c -o ala_openmp -lm
//OMP_NUM_THREADS=4 ./ala_openmp   

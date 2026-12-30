// Optimized Parallel Artificial Lemming Algorithm (OpenMP)
// Compile: gcc -O3 -march=native -fopenmp ala_parallel_optimized.c -o ala -lm

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <omp.h>

#define PI 3.14159265358979323846
#define LB -100.0
#define UB 100.0

#define N 30
#define D 10
#define TMAX 500

// ---------- Padded per-thread RNG (avoids false sharing) ----------
typedef struct
{
    uint64_t s;
    char pad[56]; // pad to 64 bytes (one cache line)
} RngState;

static RngState *rng_states;

// Cached Levy sigma (constant for beta = 1.5)
static double LEVY_SIGMA;

// SplitMix64 seed generator
uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void initializeRandom()
{
    int threads = omp_get_max_threads();

    rng_states = aligned_alloc(64, threads * sizeof(RngState));

    uint64_t seed = 42;

    for (int i = 0; i < threads; i++)
    {
        rng_states[i].s = splitmix64(&seed);

        if (rng_states[i].s == 0)
            rng_states[i].s = i + 1;
    }
}

static inline uint64_t nextRandom()
{
    RngState *r = &rng_states[omp_get_thread_num()];

    uint64_t x = r->s;

    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;

    r->s = x;

    return x * 2685821657736338717ULL;
}

static inline double rand01()
{
    return (nextRandom() >> 11) * (1.0 / 9007199254740992.0);
}

static inline double randRange(double low, double high)
{
    return low + (high - low) * rand01();
}

static inline double normalRandom()
{
    double u1 = rand01();
    double u2 = rand01();

    if (u1 < 1e-15)
        u1 = 1e-15;

    return sqrt(-2.0 * log(u1)) * cos(2.0 * PI * u2);
}

// Sphere objective function
static inline double fitnessFunction(const double x[D])
{
    double sum = 0.0;

    for (int i = 0; i < D; i++)
        sum += x[i] * x[i];

    return sum;
}

void initializePopulation(double position[N][D], int n, int d)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
        for (int j = 0; j < d; j++)
            position[i][j] = randRange(LB, UB);
}

void evaluatePopulation(double position[][D], double fitness[N], int n)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
        fitness[i] = fitnessFunction(position[i]);
}

// atanTerm = 4 * atan(1 - t/Tmax), computed once per iteration
static inline double calculateEnergy(double atanTerm)
{
    double r = fmax(rand01(), 1e-15);

    return atanTerm * log(1.0 / r);
}

static inline void boundaryCheck(double x[D])
{
    for (int j = 0; j < D; j++)
        x[j] = fmax(LB, fmin(UB, x[j]));
}

void longDistanceMigration(
    const double current[D],
    const double randomLemming[D],
    const double best[D],
    double next[D])
{
    double F = (rand01() < 0.5) ? 1.0 : -1.0;

    for (int j = 0; j < D; j++)
    {
        double BM = normalRandom();
        double R = randRange(-1.0, 1.0);

        next[j] = best[j]
                + F * BM * R * (best[j] - current[j])
                + (1.0 - R) * (current[j] - randomLemming[j]);
    }
}

void diggingHoles(
    const double current[D],
    const double randomLemming[D],
    const double best[D],
    double next[D],
    int t)
{
    double F = (rand01() < 0.5) ? 1.0 : -1.0;

    double L = rand01() * (1.0 + sin((double)t / 2.0));

    for (int j = 0; j < D; j++)
        next[j] = current[j] + F * L * (best[j] - randomLemming[j]);
}

void foraging(
    const double current[D],
    const double best[D],
    double next[D])
{
    double radiusSquared = 0.0;

    for (int j = 0; j < D; j++)
    {
        double diff = best[j] - current[j];
        radiusSquared += diff * diff;
    }

    double radius = sqrt(radiusSquared);

    double r = rand01();

    double spiral = radius * (sin(2.0 * PI * r) + cos(2.0 * PI * r));

    double F = (rand01() < 0.5) ? 1.0 : -1.0;

    double randomFactor = rand01();

    for (int j = 0; j < D; j++)
        next[j] = best[j] + F * spiral * randomFactor * current[j];
}

// Levy sigma (called once)
double levySigma()
{
    double beta = 1.5;

    double numerator = tgamma(1.0 + beta) * sin(PI * beta / 2.0);

    double denominator = tgamma((1.0 + beta) / 2.0) * beta *
                         pow(2.0, (beta - 1.0) / 2.0);

    return pow(numerator / denominator, 1.0 / beta);
}

void predatorAvoidance(
    const double current[D],
    const double best[D],
    double next[D],
    int t, int Tmax)
{
    const double beta = 1.5;

    double sigma = LEVY_SIGMA; // cached

    double G = 2.0 * (1.0 - (double)t / Tmax);

    double F = (rand01() < 0.5) ? 1.0 : -1.0;

    for (int j = 0; j < D; j++)
    {
        double u = sigma * normalRandom();
        double v = normalRandom();

        double levy = 0.01 * u / pow(fabs(v) + 1e-12, 1.0 / beta);

        next[j] = best[j] + F * G * levy * (best[j] - current[j]);
    }
}

void updateLemming(
    const double current[D],
    const double randomA[D],
    const double randomB[D],
    const double best[D],
    double next[D],
    int t, int Tmax,
    double atanTerm)
{
    double E = calculateEnergy(atanTerm);

    double probability = rand01();

    if (E > 1.0)
    {
        if (probability < 0.3)
            longDistanceMigration(current, randomA, best, next);
        else
            diggingHoles(current, randomB, best, next, t);
    }
    else
    {
        if (probability < 0.5)
            foraging(current, best, next);
        else
            predatorAvoidance(current, best, next, t, Tmax);
    }

    boundaryCheck(next);
}

void updateGlobalBest(
    double position[][D],
    double fitness[N],
    double bestPosition[D],
    double *bestFitness,
    int n)
{
    for (int i = 0; i < n; i++)
    {
        if (fitness[i] < *bestFitness)
        {
            *bestFitness = fitness[i];

            for (int j = 0; j < D; j++)
                bestPosition[j] = position[i][j];
        }
    }
}

int main()
{
    initializeRandom();

    LEVY_SIGMA = levySigma(); // computed once

    int n = N;
    int d = D;
    int Tmax = TMAX;

    static double position[N][D];
    static double newPosition[N][D];
    static double fitness[N];
    static double newFitness[N];

    double bestPosition[D] = {0};
    double bestFitness = 1e100;

    initializePopulation(position, n, d);
    evaluatePopulation(position, fitness, n);
    updateGlobalBest(position, fitness, bestPosition, &bestFitness, n);

    printf("Starting Parallel Artificial Lemming Algorithm\n");
    printf("Number of OpenMP Threads: %d\n", omp_get_max_threads());

    // Pointer swapping instead of copying arrays
    double (*pos)[D] = position;
    double (*npos)[D] = newPosition;
    double *fit = fitness;
    double *nfit = newFitness;

    double start = omp_get_wtime();

    // Single parallel region for the whole run
    #pragma omp parallel
    {
        for (int t = 1; t <= Tmax; t++)
        {
            // Computed once per thread per iteration (no sharing needed)
            double atanTerm = 4.0 * atan(1.0 - (double)t / Tmax);

            #pragma omp for schedule(static)
            for (int i = 0; i < n; i++)
            {
                int a = (int)randRange(0, n);
                int b = (int)randRange(0, n);

                if (a > n - 1) a = n - 1;
                if (b > n - 1) b = n - 1;

                updateLemming(pos[i], pos[a], pos[b],
                              bestPosition, npos[i], t, Tmax, atanTerm);

                // Fused fitness evaluation
                nfit[i] = fitnessFunction(npos[i]);
            } // implicit barrier

            #pragma omp single
            {
                updateGlobalBest(npos, nfit, bestPosition, &bestFitness, n);

                double (*tp)[D] = pos;
                pos = npos;
                npos = tp;

                double *tf = fit;
                fit = nfit;
                nfit = tf;

                if (t % 50 == 0)
                    printf("Iteration: %d | Best Fitness: %e\n", t, bestFitness);
            } // implicit barrier
        }
    }

    double end = omp_get_wtime();

    printf("\n========== PARALLEL ALA RESULTS ==========\n");
    printf("Best Fitness: %e\n", bestFitness);

    printf("Best Position:\n");
    for (int j = 0; j < d; j++)
        printf("%g ", bestPosition[j]);

    printf("\nExecution Time: %.6f seconds\n", end - start);
    printf("Total Iterations: %d\n", Tmax);
    printf("Population Size: %d\n", n);
    printf("Dimensions: %d\n", d);
    printf("Threads Used: %d\n", omp_get_max_threads());

    free(rng_states);

    return 0;
}



//gcc-16 -O3 -fopenmp ALA_optm_omp.c -o ala -lm
// OMP_NUM_THREADS=4 ./ala         
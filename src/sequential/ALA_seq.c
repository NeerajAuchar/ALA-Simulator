
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define PI 3.14159265358979323846
#define LB -100.0
#define UB 100.0

#define N 30
#define D 10
#define TMAX 500

// Random number generator
void initializeRandom()
{
    srand(42);
}

// Uniform random number between 0 and 1
double rand01()
{
    return (double)rand() / ((double)RAND_MAX + 1.0);
}

// Uniform random number between two limits
double randRange(double low, double high)
{
    return low + (high - low) * rand01();
}

// Standard normal random number (Box-Muller method)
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
    // Initialize random number generator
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

    printf("Starting Artificial Lemming Algorithm\n");

    clock_t start = clock();

    // Main optimization loop
    for (int t = 1; t <= Tmax; t++)
    {
        // Update every lemming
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

        // Swap populations
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < d; j++)
            {
                double temp = position[i][j];

                position[i][j] = newPosition[i][j];

                newPosition[i][j] = temp;
            }
        }

        // Swap fitness arrays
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

    clock_t end = clock();

    double executionTime =
        (double)(end - start) / CLOCKS_PER_SEC;

    // Final results
    printf("\n========== ALA RESULTS ==========\n");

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

    return 0;
}


//clang ALA_seq.c -o ala -lm
//./ala
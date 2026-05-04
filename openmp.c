#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <omp.h>

#define MAX_LINE 1024
#define NUM_CLUSTERS 10
#define NUM_DIMENSIONS 4
#define MAX_ITERATIONS 50

typedef struct {
    float features[NUM_DIMENSIONS];
    int cluster;
} Point;

typedef struct {
    float coords[NUM_DIMENSIONS];
} Centroid;

int NUM_THREADS = 4;

int load_data(const char *filename, Point **points);
void initialize_centroids(Centroid *centroids, Point *points, int num_points);
float euclidean_distance(float *p1, float *p2);
int assign_clusters(Point *points, Centroid *centroids, int num_points);
void update_centroids(Point *points, Centroid *centroids, int num_points);

int main(int argc, char *argv[]) {
    if (argc > 1) NUM_THREADS = atoi(argv[1]);
    omp_set_num_threads(NUM_THREADS);
    
    Point *points = NULL;
    printf("=== OPENMP K-Means (threads=%d) ===\n", NUM_THREADS);
    int num_points = load_data("weather_data.csv", &points);
    printf("Loaded %d points\n\n", num_points);
    
    Centroid *centroids = malloc(NUM_CLUSTERS * sizeof(Centroid));
    initialize_centroids(centroids, points, num_points);
    
    double start = omp_get_wtime();
    
    int iteration = 0, changes = 1;
    while (iteration < MAX_ITERATIONS && changes > 0) {
        changes = assign_clusters(points, centroids, num_points);
        update_centroids(points, centroids, num_points);
        iteration++;
        if (iteration % 10 == 0) printf("Iter %d: %d changes\n", iteration, changes);
    }
    
    double time_taken = omp_get_wtime() - start;
    
    printf("\nTime: %.4f seconds\n", time_taken);
    
    FILE *fp = fopen("results.txt", "a");
    fprintf(fp, "OpenMP,%d,%.4f\n", NUM_THREADS, time_taken);
    fclose(fp);
    
    free(points);
    free(centroids);
    return 0;
}

int assign_clusters(Point *points, Centroid *centroids, int num_points) {
    int changes = 0;
    
    #pragma omp parallel for reduction(+:changes) schedule(static)
    for (int i = 0; i < num_points; i++) {
        float min_dist = INFINITY;
        int nearest = 0;
        
        for (int k = 0; k < NUM_CLUSTERS; k++) {
            float dist = euclidean_distance(points[i].features, centroids[k].coords);
            if (dist < min_dist) {
                min_dist = dist;
                nearest = k;
            }
        }
        
        if (points[i].cluster != nearest) {
            points[i].cluster = nearest;
            changes++;
        }
    }
    return changes;
}

void update_centroids(Point *points, Centroid *centroids, int num_points) {
    int *counts = calloc(NUM_CLUSTERS, sizeof(int));
    float (*sums)[NUM_DIMENSIONS] = calloc(NUM_CLUSTERS, sizeof(float[NUM_DIMENSIONS]));
    
    #pragma omp parallel
    {
        int *local_counts = calloc(NUM_CLUSTERS, sizeof(int));
        float (*local_sums)[NUM_DIMENSIONS] = calloc(NUM_CLUSTERS, sizeof(float[NUM_DIMENSIONS]));
        
        #pragma omp for
        for (int i = 0; i < num_points; i++) {
            int c = points[i].cluster;
            if (c >= 0) {
                for (int d = 0; d < NUM_DIMENSIONS; d++) {
                    local_sums[c][d] += points[i].features[d];
                }
                local_counts[c]++;
            }
        }
        
        #pragma omp critical
        {
            for (int k = 0; k < NUM_CLUSTERS; k++) {
                counts[k] += local_counts[k];
                for (int d = 0; d < NUM_DIMENSIONS; d++) {
                    sums[k][d] += local_sums[k][d];
                }
            }
        }
        
        free(local_counts);
        free(local_sums);
    }
    
    for (int k = 0; k < NUM_CLUSTERS; k++) {
        if (counts[k] > 0) {
            for (int d = 0; d < NUM_DIMENSIONS; d++) {
                centroids[k].coords[d] = sums[k][d] / counts[k];
            }
        }
    }
    
    free(counts);
    free(sums);
}

int load_data(const char *filename, Point **points) {
    FILE *fp = fopen(filename, "r");
    if (!fp) return -1;
    int count = 0;
    char line[MAX_LINE];
    fgets(line, MAX_LINE, fp);
    while (fgets(line, MAX_LINE, fp)) count++;
    *points = malloc(count * sizeof(Point));
    rewind(fp);
    fgets(line, MAX_LINE, fp);
    int i = 0;
    while (fgets(line, MAX_LINE, fp) && i < count) {
        char *tok = strtok(line, ",");
        int col = 0;
        while (tok && col < 6) {
            if (col >= 2 && col <= 5) (*points)[i].features[col-2] = atof(tok);
            tok = strtok(NULL, ",");
            col++;
        }
        (*points)[i].cluster = -1;
        i++;
    }
    fclose(fp);
    return count;
}

void initialize_centroids(Centroid *centroids, Point *points, int num_points) {
    srand(42);
    for (int k = 0; k < NUM_CLUSTERS; k++) {
        int idx = rand() % num_points;
        for (int d = 0; d < NUM_DIMENSIONS; d++) {
            centroids[k].coords[d] = points[idx].features[d];
        }
    }
}

float euclidean_distance(float *p1, float *p2) {
    float sum = 0;
    for (int d = 0; d < NUM_DIMENSIONS; d++) {
        float diff = p1[d] - p2[d];
        sum += diff * diff;
    }
    return sqrtf(sum);
}
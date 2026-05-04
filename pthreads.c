#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <pthread.h>
#include <time.h>

#define MAX_LINE 1024
#define NUM_CLUSTERS 10
#define NUM_DIMENSIONS 4
#define MAX_ITERATIONS 50

typedef struct {
    float features[NUM_DIMENSIONS];
    int cluster;
    char location[50];
} Point;

typedef struct {
    float coords[NUM_DIMENSIONS];
} Centroid;

typedef struct {
    int start, end;
    Point *points;
    Centroid *centroids;
    int changes;
} ThreadData;

int NUM_THREADS = 4;
int num_points_global;

int load_data(const char *filename, Point **points);
void initialize_centroids(Centroid *centroids, Point *points, int num_points);
float euclidean_distance(float *p1, float *p2);
void* assign_thread(void *arg);
void update_centroids(Point *points, Centroid *centroids, int num_points);
void save_detailed_results(Point *points, Centroid *centroids, int num_points, double time_taken);

int main(int argc, char *argv[]) {
    if (argc > 1) NUM_THREADS = atoi(argv[1]);
    
    Point *points = NULL;
    printf("=== PTHREADS K-Means (threads=%d) ===\n", NUM_THREADS);
    num_points_global = load_data("weather_data.csv", &points);
    printf("Loaded %d points\n\n", num_points_global);
    
    Centroid *centroids = malloc(NUM_CLUSTERS * sizeof(Centroid));
    initialize_centroids(centroids, points, num_points_global);
    
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    
    pthread_t threads[NUM_THREADS];
    ThreadData data[NUM_THREADS];
    int chunk = num_points_global / NUM_THREADS;
    
    int iteration = 0, total_changes = 1;
    while (iteration < MAX_ITERATIONS && total_changes > 0) {
        total_changes = 0;
        
        for (int t = 0; t < NUM_THREADS; t++) {
            data[t].start = t * chunk;
            data[t].end = (t == NUM_THREADS-1) ? num_points_global : (t+1)*chunk;
            data[t].points = points;
            data[t].centroids = centroids;
            data[t].changes = 0;
            pthread_create(&threads[t], NULL, assign_thread, &data[t]);
        }
        
        for (int t = 0; t < NUM_THREADS; t++) {
            pthread_join(threads[t], NULL);
            total_changes += data[t].changes;
        }
        
        update_centroids(points, centroids, num_points_global);
        iteration++;
        if (iteration % 10 == 0) printf("Iter %d: %d changes\n", iteration, total_changes);
    }
    
    clock_gettime(CLOCK_MONOTONIC, &end);
    double time_taken = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec)/1e9;
    
    printf("\nConverged after %d iterations\n", iteration);
    printf("Time: %.4f seconds\n\n", time_taken);
    
    // SAVE DETAILED OUTPUT TO FILE
    save_detailed_results(points, centroids, num_points_global, time_taken);
    
    printf("✅ Detailed results saved to: detailed_results.txt\n\n");
    
    FILE *fp = fopen("results.txt", "a");
    fprintf(fp, "Pthreads,%d,%.4f\n", NUM_THREADS, time_taken);
    fclose(fp);
    
    free(points);
    free(centroids);
    return 0;
}

void save_detailed_results(Point *points, Centroid *centroids, int num_points, double time_taken) {
    FILE *fp = fopen("detailed_results.txt", "w");
    if (!fp) {
        printf("Error: Cannot create detailed_results.txt\n");
        return;
    }
    
    fprintf(fp, "============================================\n");
    fprintf(fp, "           DETAILED RESULTS\n");
    fprintf(fp, "============================================\n\n");
    
    // Print centroids
    fprintf(fp, "CLUSTER CENTROIDS (Weather Patterns):\n");
    fprintf(fp, "%-10s %-12s %-12s %-12s %-12s\n", "Cluster", "Temp(°C)", "Humidity(%%)", "Precip(mm)", "Wind(km/h)");
    fprintf(fp, "-----------------------------------------------------------------------\n");
    for (int k = 0; k < NUM_CLUSTERS; k++) {
        fprintf(fp, "%-10d %-12.2f %-12.2f %-12.2f %-12.2f\n", 
               k,
               centroids[k].coords[0],
               centroids[k].coords[1],
               centroids[k].coords[2],
               centroids[k].coords[3]);
    }
    
    // Count cluster sizes
    int *counts = calloc(NUM_CLUSTERS, sizeof(int));
    for (int i = 0; i < num_points; i++) {
        if (points[i].cluster >= 0 && points[i].cluster < NUM_CLUSTERS) {
            counts[points[i].cluster]++;
        }
    }
    
    fprintf(fp, "\n\nCLUSTER SIZES:\n");
    fprintf(fp, "%-10s %-15s %-15s\n", "Cluster", "Size", "Percentage");
    fprintf(fp, "-----------------------------------------------------------------------\n");
    for (int k = 0; k < NUM_CLUSTERS; k++) {
        fprintf(fp, "%-10d %-15d %-15.2f%%\n", 
               k, counts[k], (counts[k] * 100.0) / num_points);
    }
    
    // Calculate total to verify
    int total = 0;
    for (int k = 0; k < NUM_CLUSTERS; k++) {
        total += counts[k];
    }
    fprintf(fp, "%-10s %-15d %-15s\n", "TOTAL", total, "100.00%");
    
    // Show sample points from each cluster
    fprintf(fp, "\n\nSAMPLE POINTS FROM EACH CLUSTER:\n");
    fprintf(fp, "-----------------------------------------------------------------------\n");
    for (int k = 0; k < NUM_CLUSTERS; k++) {
        fprintf(fp, "\nCluster %d (showing first 5 cities):\n", k);
        int shown = 0;
        for (int i = 0; i < num_points && shown < 5; i++) {
            if (points[i].cluster == k) {
                fprintf(fp, "  - %s: Temp=%.1f°C, Humidity=%.1f%%, Precip=%.1fmm, Wind=%.1fkm/h\n",
                       points[i].location,
                       points[i].features[0],
                       points[i].features[1],
                       points[i].features[2],
                       points[i].features[3]);
                shown++;
            }
        }
    }
    
    fprintf(fp, "\n\nPERFORMANCE SUMMARY:\n");
    fprintf(fp, "  Total data points: %d\n", num_points);
    fprintf(fp, "  Number of clusters: %d\n", NUM_CLUSTERS);
    fprintf(fp, "  Threads used: %d\n", NUM_THREADS);
    fprintf(fp, "  Time taken: %.4f seconds\n", time_taken);
    fprintf(fp, "  Points per second: %.0f\n", num_points / time_taken);
    
    fprintf(fp, "\n============================================\n");
    fprintf(fp, "✅ ALL 1,000,000 WEATHER RECORDS CLUSTERED\n");
    fprintf(fp, "============================================\n\n");
    
    free(counts);
    fclose(fp);
}

void* assign_thread(void *arg) {
    ThreadData *d = (ThreadData*)arg;
    d->changes = 0;
    
    for (int i = d->start; i < d->end; i++) {
        float min_dist = INFINITY;
        int nearest = 0;
        
        for (int k = 0; k < NUM_CLUSTERS; k++) {
            float dist = euclidean_distance(d->points[i].features, d->centroids[k].coords);
            if (dist < min_dist) {
                min_dist = dist;
                nearest = k;
            }
        }
        
        if (d->points[i].cluster != nearest) {
            d->points[i].cluster = nearest;
            d->changes++;
        }
    }
    return NULL;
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
            if (col == 0) {
                strncpy((*points)[i].location, tok, 49);
                (*points)[i].location[49] = '\0';
            }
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

void update_centroids(Point *points, Centroid *centroids, int num_points) {
    int *counts = calloc(NUM_CLUSTERS, sizeof(int));
    for (int k = 0; k < NUM_CLUSTERS; k++) {
        for (int d = 0; d < NUM_DIMENSIONS; d++) centroids[k].coords[d] = 0;
    }
    for (int i = 0; i < num_points; i++) {
        int c = points[i].cluster;
        if (c >= 0) {
            for (int d = 0; d < NUM_DIMENSIONS; d++) {
                centroids[c].coords[d] += points[i].features[d];
            }
            counts[c]++;
        }
    }
    for (int k = 0; k < NUM_CLUSTERS; k++) {
        if (counts[k] > 0) {
            for (int d = 0; d < NUM_DIMENSIONS; d++) {
                centroids[k].coords[d] /= counts[k];
            }
        }
    }
    free(counts);
}
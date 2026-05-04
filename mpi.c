#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <mpi.h>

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

int load_data(const char *filename, Point **points);
void initialize_centroids(Centroid *centroids, Point *points, int num_points);
float euclidean_distance(float *p1, float *p2);
int assign_clusters(Point *points, Centroid *centroids, int num_points);
void update_centroids_mpi(Point *local_points, int local_size, Centroid *centroids, int rank, int size);

int main(int argc, char *argv[]) {
    int rank, size;
    
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    Point *points = NULL;
    Centroid *centroids = malloc(NUM_CLUSTERS * sizeof(Centroid));
    int num_points = 0;
    
    if (rank == 0) {
        printf("=== MPI K-Means (processes=%d) ===\n", size);
        num_points = load_data("weather_data.csv", &points);
        printf("Loaded %d points\n\n", num_points);
        initialize_centroids(centroids, points, num_points);
    }
    
    // Broadcast number of points and centroids
    MPI_Bcast(&num_points, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(centroids, NUM_CLUSTERS * sizeof(Centroid), MPI_BYTE, 0, MPI_COMM_WORLD);
    
    // Calculate local size
    int local_size = num_points / size;
    int remainder = num_points % size;
    if (rank < remainder) local_size++;
    
    Point *local_points = malloc(local_size * sizeof(Point));
    
    // Scatter data
    int *sendcounts = NULL;
    int *displs = NULL;
    
    if (rank == 0) {
        sendcounts = malloc(size * sizeof(int));
        displs = malloc(size * sizeof(int));
        int offset = 0;
        for (int i = 0; i < size; i++) {
            sendcounts[i] = (num_points / size) * sizeof(Point);
            if (i < remainder) sendcounts[i] += sizeof(Point);
            displs[i] = offset;
            offset += sendcounts[i];
        }
    }
    
    MPI_Scatterv(points, sendcounts, displs, MPI_BYTE,
                 local_points, local_size * sizeof(Point), MPI_BYTE,
                 0, MPI_COMM_WORLD);
    
    // Start timing
    double start = MPI_Wtime();
    
    int iteration = 0, total_changes = 1;
    
    if (rank == 0) printf("Running K-Means...\n");
    
    while (iteration < MAX_ITERATIONS && total_changes > 0) {
        // Local assignment
        int local_changes = assign_clusters(local_points, centroids, local_size);
        
        // Reduce changes
        MPI_Allreduce(&local_changes, &total_changes, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        
        // Update centroids
        update_centroids_mpi(local_points, local_size, centroids, rank, size);
        
        // Broadcast new centroids
        MPI_Bcast(centroids, NUM_CLUSTERS * sizeof(Centroid), MPI_BYTE, 0, MPI_COMM_WORLD);
        
        iteration++;
        if (rank == 0 && iteration % 10 == 0) {
            printf("Iter %d: %d changes\n", iteration, total_changes);
        }
    }
    
    double time_taken = MPI_Wtime() - start;
    
    if (rank == 0) {
        printf("\nTime: %.4f seconds\n", time_taken);
        
        FILE *fp = fopen("results.txt", "a");
        fprintf(fp, "MPI,%d,%.4f\n", size, time_taken);
        fclose(fp);
        
        free(sendcounts);
        free(displs);
        free(points);
    }
    
    free(local_points);
    free(centroids);
    
    MPI_Finalize();
    return 0;
}

void update_centroids_mpi(Point *local_points, int local_size, Centroid *centroids, int rank, int size) {
    float (*local_sums)[NUM_DIMENSIONS] = calloc(NUM_CLUSTERS, sizeof(float[NUM_DIMENSIONS]));
    int *local_counts = calloc(NUM_CLUSTERS, sizeof(int));
    
    // Local accumulation
    for (int i = 0; i < local_size; i++) {
        int c = local_points[i].cluster;
        if (c >= 0) {
            for (int d = 0; d < NUM_DIMENSIONS; d++) {
                local_sums[c][d] += local_points[i].features[d];
            }
            local_counts[c]++;
        }
    }
    
    // Global reduction
    float (*global_sums)[NUM_DIMENSIONS] = NULL;
    int *global_counts = NULL;
    
    if (rank == 0) {
        global_sums = calloc(NUM_CLUSTERS, sizeof(float[NUM_DIMENSIONS]));
        global_counts = calloc(NUM_CLUSTERS, sizeof(int));
    }
    
    MPI_Reduce(local_sums, global_sums, NUM_CLUSTERS * NUM_DIMENSIONS, 
               MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_counts, global_counts, NUM_CLUSTERS, 
               MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    
    // Update centroids on rank 0
    if (rank == 0) {
        for (int k = 0; k < NUM_CLUSTERS; k++) {
            if (global_counts[k] > 0) {
                for (int d = 0; d < NUM_DIMENSIONS; d++) {
                    centroids[k].coords[d] = global_sums[k][d] / global_counts[k];
                }
            }
        }
        free(global_sums);
        free(global_counts);
    }
    
    free(local_sums);
    free(local_counts);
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

int assign_clusters(Point *points, Centroid *centroids, int num_points) {
    int changes = 0;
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
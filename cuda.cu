#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <cuda_runtime.h>

#define MAX_LINE 1024
#define NUM_CLUSTERS 10
#define NUM_DIMENSIONS 4
#define MAX_ITERATIONS 50
#define BLOCK_SIZE 256

typedef struct {
    float features[NUM_DIMENSIONS];
    int cluster;
} Point;

typedef struct {
    float coords[NUM_DIMENSIONS];
} Centroid;

// CUDA kernel with shared memory optimization
__global__ void assign_kernel(Point *points, Centroid *centroids, int num_points, int *changes) {
    // OPTIMIZATION 1: Shared memory for centroids
    __shared__ Centroid shared_centroids[NUM_CLUSTERS];
    
    // Load centroids to shared memory (coalesced access)
    if (threadIdx.x < NUM_CLUSTERS) {
        for (int d = 0; d < NUM_DIMENSIONS; d++) {
            shared_centroids[threadIdx.x].coords[d] = centroids[threadIdx.x].coords[d];
        }
    }
    __syncthreads();
    
    // OPTIMIZATION 2: Coalesced memory access pattern
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_points) {
        float min_dist = INFINITY;
        int nearest = 0;
        
        // Find nearest centroid using shared memory
        for (int k = 0; k < NUM_CLUSTERS; k++) {
            float dist = 0.0f;
            
            // OPTIMIZATION 3: Efficient distance calculation
            #pragma unroll
            for (int d = 0; d < NUM_DIMENSIONS; d++) {
                float diff = points[idx].features[d] - shared_centroids[k].coords[d];
                dist += diff * diff;
            }
            dist = sqrtf(dist);
            
            if (dist < min_dist) {
                min_dist = dist;
                nearest = k;
            }
        }
        
        // Update cluster assignment
        if (points[idx].cluster != nearest) {
            points[idx].cluster = nearest;
            atomicAdd(changes, 1);
        }
    }
}

// CUDA kernel for centroid update with reduction
__global__ void update_kernel(Point *points, float *sums, int *counts, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_points) {
        int c = points[idx].cluster;
        if (c >= 0) {
            for (int d = 0; d < NUM_DIMENSIONS; d++) {
                atomicAdd(&sums[c * NUM_DIMENSIONS + d], points[idx].features[d]);
            }
            atomicAdd(&counts[c], 1);
        }
    }
}

int load_data(const char *filename, Point **points);
void initialize_centroids(Centroid *centroids, Point *points, int num_points);

int main() {
    Point *h_points = NULL;
    printf("=== CUDA K-Means ===\n");
    int num_points = load_data("weather_data.csv", &h_points);
    printf("Loaded %d points\n", num_points);
    
    // CUDA device properties
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("GPU: %s\n", prop.name);
    printf("Block size: %d\n", BLOCK_SIZE);
    printf("Grid size: %d\n\n", (num_points + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    Centroid *h_centroids = malloc(NUM_CLUSTERS * sizeof(Centroid));
    initialize_centroids(h_centroids, h_points, num_points);
    
    // Device memory allocation
    Point *d_points;
    Centroid *d_centroids;
    int *d_changes;
    float *d_sums;
    int *d_counts;
    
    cudaMalloc(&d_points, num_points * sizeof(Point));
    cudaMalloc(&d_centroids, NUM_CLUSTERS * sizeof(Centroid));
    cudaMalloc(&d_changes, sizeof(int));
    cudaMalloc(&d_sums, NUM_CLUSTERS * NUM_DIMENSIONS * sizeof(float));
    cudaMalloc(&d_counts, NUM_CLUSTERS * sizeof(int));
    
    // Copy to device
    cudaMemcpy(d_points, h_points, num_points * sizeof(Point), cudaMemcpyHostToDevice);
    cudaMemcpy(d_centroids, h_centroids, NUM_CLUSTERS * sizeof(Centroid), cudaMemcpyHostToDevice);
    
    // OPTIMIZATION 4: Optimal kernel configuration
    int grid_size = (num_points + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    // Start timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    
    int iteration = 0, h_changes = 1;
    
    printf("Running K-Means...\n");
    while (iteration < MAX_ITERATIONS && h_changes > 0) {
        // Reset changes counter
        cudaMemset(d_changes, 0, sizeof(int));
        
        // Assignment step
        assign_kernel<<<grid_size, BLOCK_SIZE>>>(d_points, d_centroids, num_points, d_changes);
        
        // Copy changes back
        cudaMemcpy(&h_changes, d_changes, sizeof(int), cudaMemcpyDeviceToHost);
        
        // Reset sums and counts
        cudaMemset(d_sums, 0, NUM_CLUSTERS * NUM_DIMENSIONS * sizeof(float));
        cudaMemset(d_counts, 0, NUM_CLUSTERS * sizeof(int));
        
        // Update step
        update_kernel<<<grid_size, BLOCK_SIZE>>>(d_points, d_sums, d_counts, num_points);
        
        // Copy back and calculate means
        float h_sums[NUM_CLUSTERS * NUM_DIMENSIONS];
        int h_counts[NUM_CLUSTERS];
        cudaMemcpy(h_sums, d_sums, NUM_CLUSTERS * NUM_DIMENSIONS * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_counts, d_counts, NUM_CLUSTERS * sizeof(int), cudaMemcpyDeviceToHost);
        
        // Calculate new centroids on host
        for (int k = 0; k < NUM_CLUSTERS; k++) {
            if (h_counts[k] > 0) {
                for (int d = 0; d < NUM_DIMENSIONS; d++) {
                    h_centroids[k].coords[d] = h_sums[k * NUM_DIMENSIONS + d] / h_counts[k];
                }
            }
        }
        
        // Copy centroids back to device
        cudaMemcpy(d_centroids, h_centroids, NUM_CLUSTERS * sizeof(Centroid), cudaMemcpyHostToDevice);
        
        iteration++;
        if (iteration % 10 == 0) {
            printf("Iter %d: %d changes\n", iteration, h_changes);
        }
    }
    
    // End timing
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float time_taken = 0;
    cudaEventElapsedTime(&time_taken, start, stop);
    time_taken /= 1000.0f; // Convert to seconds
    
    printf("\nTime: %.4f seconds\n", time_taken);
    
    // Calculate speedup vs sequential
    FILE *fp_read = fopen("results.txt", "r");
    float seq_time = 0;
    if (fp_read) {
        char line[256];
        if (fgets(line, 256, fp_read)) {
            sscanf(line, "Sequential,1,%f", &seq_time);
        }
        fclose(fp_read);
    }
    
    FILE *fp = fopen("results.txt", "a");
    fprintf(fp, "CUDA,1,%.4f\n", time_taken);
    fclose(fp);
    
    if (seq_time > 0) {
        printf("Speedup vs Sequential: %.2fx\n", seq_time / time_taken);
    }
    
    // Cleanup
    cudaFree(d_points);
    cudaFree(d_centroids);
    cudaFree(d_changes);
    cudaFree(d_sums);
    cudaFree(d_counts);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    free(h_points);
    free(h_centroids);
    
    return 0;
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
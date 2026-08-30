#include <iostream>
#include <cuda_runtime.h>
#include <GL/glut.h>

// Define the size of the simulation grid
#define N 1000

// Define the data arrays
float h_data[N];
float* d_data;

// CUDA kernel to simulate the simulation
__global__ void simulate(float* d_data, int N) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        d_data[idx] += 0.1f; // Simple simulation update
    }
}

// CUDA kernel to copy data to the host
__global__ void copyToHost(float* d_data, float* h_data, int N) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        h_data[idx] = d_data[idx];
    }
}

// OpenGL display function
void display() {
    glClear(GL_COLOR_BUFFER_BIT);
    glBegin(GL_POINTS);
    for (int i = 0; i < N; ++i) {
        glVertex2f(i, h_data[i]);
    }
    glEnd();
    glutSwapBuffers();
}

// OpenGL idle function
void idle() {
    cudaDeviceSynchronize();
    simulate<<<(N + 255) / 256, 256>>>(d_data, N);
    copyToHost<<<(N + 255) / 256, 256>>>(d_data, h_data, N);
    glutPostRedisplay();
}

int main(int argc, char** argv) {
    // Allocate device memory
    cudaMalloc((void**)&d_data, N * sizeof(float));

    // Copy data to device
    cudaMemcpy(d_data, h_data, N * sizeof(float), cudaMemcpyHostToDevice);

    // Initialize GLUT
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB); // Corrected the display mode
    glutInitWindowSize(800, 600);
    glutCreateWindow("CUDA Simulation Visualization");

    // Set OpenGL display and idle functions
    glutDisplayFunc(display);
    glutIdleFunc(idle);

    // Main loop
    glutMainLoop();

    // Free resources
    cudaFree(d_data);

    return 0;
}

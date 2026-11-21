#include "helpers.cuh"
#include "kernels.cuh"
#include "scene_registry.cuh"

#include <vector>


void write_to_file(const float* u, int iter, float dt, int width, int height) {    
    std::string folder ="w="+std::to_string(width)+"_h="+ std::to_string(height)+ "_dt="+std::to_string(dt);
    std::filesystem::create_directory(folder);
    std::ofstream out(folder+"/output_step_" + std::to_string(iter) + ".dat");
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            out << std::fixed << std::setprecision(2) << u[i * width + j] << " ";
        }
        out << "\n";
    }
}

void write_boundary_to_file(const char* u, float dt, int width, int height) {
    std::string folder ="w="+std::to_string(width)+"_h="+ std::to_string(height)+ "_dt="+std::to_string(dt);
    //std::string folder ="boundary_w="+std::to_string(width)+"_h="+ std::to_string(height)+ "_dt="+std::to_string(dt);
    std::filesystem::create_directory(folder);
    std::ofstream out(folder+"/boundary.dat");
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            out << static_cast<int>(u[i * width + j]) << " ";
        }
        out << "\n";
    }
}


void write_vector_to_file(const float2* u, int iter, float dt, int width, int height) {
    std::string folder ="vec_w="+std::to_string(width)+"_h="+ std::to_string(height)+ "_dt="+std::to_string(dt);
    std::filesystem::create_directory(folder);
    std::ofstream out(folder+"/output_step_" + std::to_string(iter) + ".dat");
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            out << (u[i*width + j].x+u[i*width + j].y) << " ";
        }
        out << "\n";
    }
}

void write_vector_x_to_file(const float2* u, int iter, float dt, int width, int height) {
    std::string folder ="vec_x_w="+std::to_string(width)+"_h="+ std::to_string(height)+ "_dt="+std::to_string(dt);
    std::filesystem::create_directory(folder);
    std::ofstream out(folder+"/output_step_" + std::to_string(iter) + ".dat");
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            out << u[i*width + j].x << " ";
        }
        out << "\n";
    }
}

void write_vector_y_to_file(const float2* u, int iter, float dt, int width, int height) {
    std::string folder ="vec_y_w="+std::to_string(width)+"_h="+ std::to_string(height)+ "_dt="+std::to_string(dt);
    std::filesystem::create_directory(folder);
    std::ofstream out(folder+"/output_step_" + std::to_string(iter) + ".dat");
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            out << u[i*width + j].y << " ";
        }
        out << "\n";
    }
}

void save_gpu_pitched_array_to_file(const float* d_data, int iter, int grid, float dt, size_t pitch, int width, int height) {
    std::string folder = "w=" + std::to_string(width) + "_h=" + std::to_string(height) + "_grid=" + std::to_string(grid) + "_dt=" + std::to_string(dt);
    std::filesystem::create_directory(folder);
    std::string filename = folder + "/output_step_" + std::to_string(iter) + ".bin";

    float* h_data = nullptr;
    cudaError_t err = cudaMallocHost(&h_data, width * height * sizeof(float));  // linearer Host-Speicher
    if (err != cudaSuccess) {
        throw std::runtime_error("cudaMallocHost failed: " + std::string(cudaGetErrorString(err)));
    }

    // Zeilenweise kopieren, da d_data gepitcht ist
    for (int i = 0; i < height; ++i) {
        const float* d_row = reinterpret_cast<const float*>(reinterpret_cast<const char*>(d_data) + i * pitch);
        float* h_row = h_data + i * width;
        err = cudaMemcpy(h_row, d_row, width * sizeof(float), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            cudaFreeHost(h_data);
            throw std::runtime_error("cudaMemcpy fehlgeschlagen bei Zeile " + std::to_string(i) + ": " + std::string(cudaGetErrorString(err)));
        }
    }

    std::ofstream out(filename, std::ios::binary);
    if (!out.is_open()) {
        cudaFreeHost(h_data);
        throw std::runtime_error("Could not open file: " + filename);
    }

    out.write(reinterpret_cast<char*>(h_data), width * height * sizeof(float));
    out.close();

    cudaFreeHost(h_data);
}



void save_gpu_pitched_array_to_file_2(const float* d_data, int iter, int grid, float dt, size_t pitch, int width, int height) {
    // folder and file name
    std::string folder = "w=" + std::to_string(width) + "_h=" + std::to_string(height) + "_grid=" + std::to_string(grid) +  "_dt=" + std::to_string(dt);
    std::filesystem::create_directory(folder);
    std::string filename = folder + "/output_step_" + std::to_string(iter) + ".bin";

    // pinned host buffer
    float* h_data = nullptr;
    cudaError_t err = cudaMallocHost(&h_data, width * height * sizeof(float));
    if (err != cudaSuccess) {
        throw std::runtime_error("cudaMallocHost failed: " + std::string(cudaGetErrorString(err)));
    }

    // pitched 2D copy to the host
    err = cudaMemcpy2D(
        h_data,                      // destination (host)
        width * sizeof(float),      // pitch on the host side
        d_data,                     // source (device)
        pitch,                      // pitch on the device side
        width * sizeof(float),      // row width in bytes
        height,                     // number of rows
        cudaMemcpyDeviceToHost      // direction
    );
    if (err != cudaSuccess) {
        cudaFreeHost(h_data);
        throw std::runtime_error("cudaMemcpy2D failed: " + std::string(cudaGetErrorString(err)));
    }

    // write the binary file
    std::ofstream out(filename, std::ios::binary);
    if (!out.is_open()) {
        cudaFreeHost(h_data);
        throw std::runtime_error("Could not open file: " + filename);
    }

    out.write(reinterpret_cast<char*>(h_data), width * height * sizeof(float));
    out.close();

    // clean up
    cudaFreeHost(h_data);
}






// Times N_updates steps of one scene for each block size in grid_sizes (the name keeps its old spelling because
// scripts/benchmark_versions.sh patches this call in older refs). Every block size starts from a freshly loaded
// scene, runs `warmup` untimed steps and is timed `repeats` times, each from a fresh scene. The .dat file keeps
// its two-column format (block size, median seconds for N_updates steps); min and max are printed.
void Benchamark(int N_updates, int* grid_sizes, int num, Fields& F, const StepParams& P,
                int scene, int lines, float R, float2 vec, int warmup, int repeats) {
    StepScratch S;
    create_step_scratch(S);

    std::string filename = "w=" + std::to_string(F.width) + "_h=" + std::to_string(F.height) +
                           "_N=" + std::to_string(N_updates) + ".dat";
    std::ofstream out(filename);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (int k = 0; k < num; ++k) {
        int block_size = grid_sizes[k];
        dim3 block2(block_size, block_size);
        dim3 grid2((F.width + block2.x - 1) / block2.x, (F.height + block2.y - 1) / block2.y);

        std::vector<float> seconds;
        for (int r = 0; r < repeats; ++r) {
            load_scene(F, scene, lines, R, vec);
            for (int i = 0; i < warmup; ++i)
                simulation_update_step(F, P, grid2, block2, S);
            CUDA_CHECK(cudaDeviceSynchronize());

            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < N_updates; ++i)
                simulation_update_step(F, P, grid2, block2, S);
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            seconds.push_back(ms / 1000.0f);
        }
        std::sort(seconds.begin(), seconds.end());
        float median = seconds[seconds.size() / 2];
        out << block_size << "\t" << median << "\n";
        printf("block %2dx%-2d: %d steps in %.3f s (median of %d; min %.3f, max %.3f) = %.3f ms/step\n",
               block_size, block_size, N_updates, median, repeats, seconds.front(), seconds.back(),
               1000.0f * median / N_updates);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    out.close();
    destroy_step_scratch(S);
}





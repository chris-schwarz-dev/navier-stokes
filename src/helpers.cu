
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
        throw std::runtime_error("cudaMallocHost fehlgeschlagen: " + std::string(cudaGetErrorString(err)));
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
        throw std::runtime_error("Datei konnte nicht geöffnet werden: " + filename);
    }

    out.write(reinterpret_cast<char*>(h_data), width * height * sizeof(float));
    out.close();

    cudaFreeHost(h_data);
}



void save_gpu_pitched_array_to_file_2(const float* d_data, int iter, int grid, float dt, size_t pitch, int width, int height) {
    // 📁 Ordner und Dateiname vorbereiten
    std::string folder = "w=" + std::to_string(width) + "_h=" + std::to_string(height) + "_grid=" + std::to_string(grid) +  "_dt=" + std::to_string(dt);
    std::filesystem::create_directory(folder);
    std::string filename = folder + "/output_step_" + std::to_string(iter) + ".bin";

    // 🔄 Pinned Host-Speicher allokieren
    float* h_data = nullptr;
    cudaError_t err = cudaMallocHost(&h_data, width * height * sizeof(float));
    if (err != cudaSuccess) {
        throw std::runtime_error("cudaMallocHost fehlgeschlagen: " + std::string(cudaGetErrorString(err)));
    }

    // 🚀 Effizienter 2D-Kopiervorgang
    err = cudaMemcpy2D(
        h_data,                      // Ziel (Host)
        width * sizeof(float),      // Pitch auf Host-Seite
        d_data,                     // Quelle (Device)
        pitch,                      // Pitch auf Device-Seite
        width * sizeof(float),      // Breite (in Bytes) einer Zeile
        height,                     // Anzahl der Zeilen
        cudaMemcpyDeviceToHost      // Richtung
    );
    if (err != cudaSuccess) {
        cudaFreeHost(h_data);
        throw std::runtime_error("cudaMemcpy2D fehlgeschlagen: " + std::string(cudaGetErrorString(err)));
    }

    // 🧪 Optional: Debug-Ausgabe
    //std::cout << "h_data sample: " << h_data[0] << ", " << h_data[width * height - 1] << std::endl;

    // 💾 Binärdatei schreiben
    std::ofstream out(filename, std::ios::binary);
    if (!out.is_open()) {
        cudaFreeHost(h_data);
        throw std::runtime_error("Datei konnte nicht geöffnet werden: " + filename);
    }

    out.write(reinterpret_cast<char*>(h_data), width * height * sizeof(float));
    out.close();

    // 🧹 Aufräumen
    cudaFreeHost(h_data);
}






void Benchamark(int N_updates, int* grid_sizes,  int num,
                float* dye, float* dye2,
                float2* u, float2* u2,
                char* boundary,
                float* p, float* p2,
                float* T, float* T2, char* heat_source_boundary, float heat_source_value,
                float2* force, float2* bouyancy_force, float2* gradient,
                float* divergence,
                float vis, float bouyancy, float vmax, float dt, float dx, int N, float epsilon,
                size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary,
                int width, int height){

    // Allocated once and reused for every simulation_update_step call
    // below, instead of letting that function cudaMalloc/cudaFree them
    // on every single step (see PERFORMANCE_IDEAS.md, item 1).
    float* T_avg;
    cudaMalloc(&T_avg, sizeof(float));
    int* d_dif;
    cudaMalloc(&d_dif, sizeof(int));
    int* h_dif = (int*)malloc(sizeof(int));

    std::string filename = "w=" + std::to_string(width) +
                           "_h=" + std::to_string(height) +
                           "_N=" + std::to_string(N_updates) + ".dat";
    std::ofstream out(filename);

    cudaEvent_t start, stop;
    float milliseconds = 0.0f;
    for (int k = 0; k < num; ++k) {
        int block_size = grid_sizes[k];

        dim3 block2(block_size, block_size);
        dim3 grid2((width + block2.x - 1) / block2.x,
                   (height + block2.y - 1) / block2.y);

        cudaDeviceSynchronize();
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start);

        for (int i = 0; i < N_updates; ++i) {
            simulation_update_step(dye, dye2,
                                   u, u2,
                                   boundary,
                                   p, p2,
                                   T, T2, heat_source_boundary, heat_source_value,
                                   force, bouyancy_force, gradient,
                                   divergence,
                                   vis, bouyancy, vmax, dt, dx, N, epsilon,
                                   pitch_skalar, pitch_vector, pitch_boundary,
                                   width, height,
                                   grid2, block2,
                                   T_avg, d_dif, h_dif);
            //save_gpu_pitched_array_to_file_2(dye, i, grid_sizes[k], dt, pitch_skalar,  width, height);
            // dye/dye2 (and u/u2, p/p2) are passed by reference above, so
            // simulation_update_step already left them pointing at the
            // correct, current buffer. No manual swap needed here.
        }

        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&milliseconds, start, stop);

        out << block_size << "\t" << (milliseconds / 1000.0f) << "\n";

        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        printf("grid %d finished\n", grid_sizes[k]);
    }

    out.close();

    free(h_dif);
    cudaFree(d_dif);
    cudaFree(T_avg);
}





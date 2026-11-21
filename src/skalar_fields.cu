#include "skalar_fields.cuh"

__global__ void init_skalar_field(float* data, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        float* row = (float*)((char*)data + y * pitch);
        if (x==1){
            row[x]=y;
        }
        else{
            row[x] = (float)(0);  
            
        }
    }
}

__global__ void init_linear_skalar_field(float* data, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        float* row = (float*)((char*)data + y * pitch);
        row[x]=x;
    }
}



__global__ void init_const_skalar_field(float* data, float value, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        float* row = (float*)((char*)data + y * pitch);
        row[x] = value;
    }
}



__global__ void add_top_bot_field(float* data, float top, float bot, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        float* row = (float*)((char*)data + y * pitch);
        if (y==0){
            row[x]=bot;
        }
        if(y==height-1){
            row[x]=top;
        }
    }
}

__global__ void init_left_lines_skalar_field(float* data, float value, int lines, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int lw = (int)(height/(2*lines+1));
    int off = (height-(2*lines+1)*lw)/2;
    if (x < width && y < height) {
        float* row = (float*)((char*)data + y * pitch);
        row[x] = 0;
        if(x==0){
            if( y>off  && y<height-off  && (y-off)/lw % 2==1){
                row[x]=value;
            }
        }
    }
}

__global__ void init_circle_skalar_field(float* data, float value, float R, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        float* row = (float*)((char*)data + y * pitch);
        int hx = (width-1)/2;
        int hy = (height-1)/2;
        row[x] = 0;
        if ((x-hx)*(x-hx)+(y-hy)*(y-hy)<R*R){
            row[x]=value;
        }
    }
}

__global__ void add_circle_skalar_field(float* data, float value, float R, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        float* row = (float*)((char*)data + y * pitch);
        int hx = (width-1)/2;
        int hy = (height-1)/2;
        if ((x-hx)*(x-hx)+(y-hy)*(y-hy)<R*R){
            row[x]=value;
        }
    }
}

__global__ void init_spherical_skalar_field(float* data, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        float* row = (float*)((char*)data + y * pitch);
        row[x]=(x+0.5-(float)width/2)*(x+0.5-(float)width/2)+(y+0.5-(float)height/2)*(y+0.5-(float)height/2);
    }
}

void init_tum_logo_skalar_field(float* data, size_t pitch, int width, int height) {
    // Path is relative to the working directory the binary is run
    // from (the repo root, by convention: see README.md), not to this
    // source file's own location under src/.
    FILE* file = fopen("data/tum_logo_array.txt", "r");
    if (!file) {
        perror("Could not open file");
        return;
    }
    float* h_data = (float*)malloc(width * height * sizeof(float));
    if (!h_data) {
        fclose(file);
        fprintf(stderr, "Speicher konnte nicht allokiert werden\n");
        return;
    }

    for (int i = 0; i < width * height; ++i) {
        int val;
        if (fscanf(file, "%d", &val) != 1) {
            fprintf(stderr, "Ungültiges Dateiformat\n");
            free(h_data);
            fclose(file);
            return;
        }
        h_data[i] = val / 255.0f;
    }

    cudaError_t err = cudaMemcpy2D(data, pitch, h_data, width * sizeof(float),
                                    width * sizeof(float), height, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaMemcpy2D fehlgeschlagen: %s\n", cudaGetErrorString(err));
    }

    fclose(file);
    free(h_data);
}

void get_logo(float* data, size_t pitch, int lw, int lh) {
    // See init_tum_logo_skalar_field's comment above: relative to the
    // working directory, not this source file's location.
    FILE* file = fopen("data/tum_logo_array.txt", "r");
    float* h_data = (float*)malloc(lw * lh * sizeof(float));
    for (int i = 0; i < lw * lh; ++i) {
        int val;
        if (fscanf(file, "%d", &val) != 1) {
            fprintf(stderr, "Ungültiges Dateiformat\n");
            free(h_data);
            fclose(file);
            return;
        }
        h_data[i] = val / 255.0f;
    }

    cudaError_t err = cudaMemcpy2D(data, pitch, h_data, lw * sizeof(float), lw * sizeof(float), lh, cudaMemcpyHostToDevice);
    fclose(file);   
}

__global__ void init_tum_logo_field(float* data, float* logo, float scale, size_t pitch, size_t pitch_logo, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    
    const int lw = 840;
    const int lh = 490;
    float val;

    int x1 =(int)(width-scale*lw)/2;
    int x2 =(int)(width+scale*lw)/2;
    int y1 =(int)(height-scale*lh)/2;
    int y2 =(int)(height+scale*lh)/2;

    if (x < width && y < height) {
        float* row = (float*)((char*)data + y * pitch);
        if(x<x1||x>=x2||y<y1||y>=y2)
        {
            row[x]=0;
        }
        else
        {                
            float* logo_row = (float*)((char*)logo + ((int)((y-y1)/scale)) * pitch_logo);
            val=logo_row[(int)((x-x1)/scale)];
            
            if (val>0.5){
                row[x]=0;
            }
            else{
                row[x]=100;
            }
        }
    }
}




__global__ void update_skalar_boundary_Neumann(float* data, char* boundary, size_t pitch, size_t pitch_boundary, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    if (x >= width || y >= height) return;

    // Pointer zu aktuellem Element
    char* boundary_row = boundary + y * pitch_boundary;
    float* data_row = (float*)((char*)data + y * pitch);

    if (boundary_row[x]) {
        if (x == 0) {
            data_row[x] = data_row[x + 1];
        }
        else if (x == width - 1) {
            data_row[x] = data_row[x - 1];
        }
        if (y == 0) {
            float* below_row = (float*)((char*)data + (y + 1) * pitch);
            data_row[x] = below_row[x];
        }
        else if (y == height - 1) {
            float* above_row = (float*)((char*)data + (y - 1) * pitch);
            data_row[x] = above_row[x];
        }

        if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
            char* row_up    = boundary + (y - 1) * pitch_boundary;
            char* row_down  = boundary + (y + 1) * pitch_boundary;
            char* row_curr  = boundary + y * pitch_boundary;
            float* data_up   = (float*)((char*)data + (y - 1) * pitch);
            float* data_down = (float*)((char*)data + (y + 1) * pitch);
            if (!row_curr[x - 1]) {
                data_row[x] = data_row[x - 1];
            } else if (!row_curr[x + 1]) {
                data_row[x] = data_row[x + 1];
            } else if (!row_up[x]) {
                data_row[x] = data_up[x];
            } else if (!row_down[x]) {
                data_row[x] = data_down[x];
            }
        }
    }
}


        








#include "vector_fields.cuh"

#include <curand_kernel.h>

__global__ void init_vector_field(float2* data, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        float ux = 1.0f;
        float uy = 0.0f;
        if(x==0||x==width-1){
            ux=0;
        }
        if(y==0||y==height-1){
            uy=0;
        }
        float2* row = (float2*)((char*)data + y * pitch);
        row[x] = make_float2(ux, uy);
    }
}


__global__ void init_empty_vector_field(float2* data, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        float2* row = (float2*)((char*)data + y * pitch);
        row[x] = make_float2(0.0f, 0.0f);
    }
}

__global__ void init_tube_vector_field(float2* data, float val, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        float2* row = (float2*)((char*)data + y * pitch);
        row[x] = make_float2(0.0f, 0.0f);
        if(x==0||x==width-1){
            row[x] = make_float2(val, 0.0f);
        }
    }
}

__global__ void init_tube_vector_field_object(float2* data, char* boundary, float val, size_t pitch_vector, size_t pitch_boundary, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        const char* row_b = (char*)((char*)boundary + y * pitch_boundary);
        float2* row = (float2*)((char*)data + y * pitch_vector);
        row[x] = make_float2(0.0f, 0.0f);
        if (row_b[x] != 0) {
            return;
        }
        if(x==0||x==width-1){
            row[x] = make_float2(val, 0.0f);
        }
    }
}


__global__ void init_center_upwards_force_vector_field(float2* data, float value, float R, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        float2* row = (float2*)((char*)data + y * pitch);
        int hx = (width-1)/2;
        int hy = (height-1)/2;
        row[x] = make_float2(0.0f, 0.0f);
        if((x-hx)*(x-hx)+(y-hy)*(y-hy)<R*R)
        {
            row[x]=make_float2(0.0f, value);
        }  
    }
}

__global__ void init_random_vector_field(float2* field, size_t pitch, int width, int height, unsigned int seed) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    if (x >= width || y >= height)
        return;
    curandState state;
    curand_init(seed, y * width + x, 0, &state);
    float2* row = (float2*)((char*)field + y * pitch);
    row[x].x = curand_uniform(&state)*8;
    row[x].y = curand_uniform(&state);
}

__global__ void add_tube_flow(float2* data, float val, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        float2* row = (float2*)((char*)data + y * pitch);
        if(x==0||x==width-1){
            row[x].x = val;
        }
        if(y==0||y==height-1){
            row[x].y=0.0f;
        }
    }
}






__global__ void add_sphere_flow_vel(float2* data, float2 vec, float R, int dx, int dy, size_t pitch, int width, int height){
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int xc=width/2+dx;
    int yc=height/2+dy;
    if (x < width && y < height) {
        if((float)((x-xc)*(x-xc)+(y-yc)*(y-yc))<R*R){
            float2* row = (float2*)((char*)data + y * pitch);;
            row[x]=vec;
        }
    }
}

__global__ void add_engpass_boundary_flow(float2* data, float2 vec,  int Lx, int Ly, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int x1=(width-Lx)/2;
    int x2=(width+Lx)/2;
    int y1=(height-Ly)/2;
    int y2=(height+Ly)/2;

    if (x < width && y < height) {
        float2* row = (float2*)((char*)data + y * pitch);;
        if((x>x1 && x<x2) && (y<y1||y>y2)){
            row[x]=make_float2(0.0f, 0.0f);
        }
        
        if ((y<y1)&&(x>x1-y1)&&(x-(x1-y1)>y)){
            row[x]=make_float2(0.0f, 0.0f);;
        }
        if ((y>y2)&&(x>x1-y1)&&(x-(x1-y1)>height-y)){
            row[x]=make_float2(0.0f, 0.0f);;
        }              
        if ((y<y1)&&(x>x2)&&(x-x2<y1-x)){
            row[x]=make_float2(0.0f, 0.0f);;
        }
        if ((y>y2)&&(x>x2)&&(x-x2<y-y2)){
            row[x]=make_float2(0.0f, 0.0f);;
        }
        
    }
}



__global__ void init_const_vector_field(float2* data, float2 vec, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        size_t pitch_in_float2 = pitch / sizeof(float2);
        data[y * pitch_in_float2 + x] = vec;
    }
}

__global__ void update_object_vec_boundary(float2* data, char* boundary, size_t pitch_vector, size_t pitch_boundary, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        if(x>0 && x<width-1 && y>0 && y<height-1){
            const char* row_b = (char*)((char*)boundary + y * pitch_boundary);
            if (row_b[x] != 0) {
                float2* row = (float2*)((char*)data + y * pitch_vector);
                row[x] = make_float2(0.0f, 0.0f);
                return;
            }
        }
    }
}


__global__ void update_vector_boundary(float2* data, char* boundary, size_t pitch_vector, size_t pitch_boundary,int width, int height, float lid_u) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        const char* row_b = (char*)((char*)boundary + y * pitch_boundary);
        if (row_b[x]!=0){
            float2* row_data = (float2*)((char*)data + y * pitch_vector);
            row_data[x]=make_float2(y == height - 1 ? lid_u : 0.0f, 0.0f);
        }
    }
}



__global__ void init_source_vector_field(float2* data, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        float ux = (x-width/2);
        float uy = (y-height/2);
        
        if(x==0||x==width-1){
            ux=0;
        }
        if(y==0||y==height-1){
            uy=0;
        }
        data[y * width + x] = make_float2(ux, uy); 
    }
}


__global__ void add_tum_logo_flow(float2* data, float2 vec, float* logo, float scale, size_t pitch_vector, size_t pitch_boundary, size_t pitch_logo, int width, int height){
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    
    const int lw = 840;
    const int lh = 490;
    float val;
    //int cx=(int)(width/2);
    //int cy=(int)(height/2);
    int x1 =(int)(width-scale*lw)/2;
    int x2 =(int)(width+scale*lw)/2;
    int y1 =(int)(height-scale*lh)/2;
    int y2 =(int)(height+scale*lh)/2;

    if (x < width && y < height) {
            if(x>x1&&x<x2&&y>y1&&y<y2){
            float2* row = (float2*)((char*)data + y * pitch_vector);        
            float* logo_row = (float*)((char*)logo + ((int)((y-y1)/scale)) * pitch_logo);
            val=logo_row[(int)((x-x1)/scale)];
            
            if (val<0.5){
                row[x]=make_float2(0.0f, 0.0f);
            }
        } 
        
    }
}




void plot_vector_field(float2* d_data, size_t pitch, int width, int height){
    float2* h_output = (float2*)malloc(width * height * sizeof(float2));
    for (int j = 0; j < height; j++) {cudaMemcpy(&h_output[j * width], (char*)d_data + j * pitch, width * sizeof(float2), cudaMemcpyDeviceToHost);
    }

    // Ausgabe (jede Zeile mit Vektoren)
    printf("\n");
    for (int j = height-1; j > -1; j--) {
        for (int i = 0; i < width; i++) {
            float2 v = h_output[j * width + i];
            //printf("Row %d\n", j);
            printf("(%.2f, %.2f)\t", v.x, v.y);
        }
        printf("\n");
    }

    free(h_output);
}

//loat __restrict__ const *p


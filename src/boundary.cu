#include "boundary.cuh"

// Sets a scalar field (temperature or dye) to `value` on fluid cells that directly touch a solid cell of the given
// mask: an obstacle-shaped heat halo. Heating the obstacle's own cells would do nothing (diffusion treats solids
// as insulating). simulation_update_step re-applies it after every temperature-diffusion iteration, so it acts as
// a fixed-temperature source. Pass a mask that holds only the obstacle to heat, not the tube walls.
__global__ void add_boundary_adjacent_heat(float* data, const char* boundary, float value, size_t pitch, size_t pitch_boundary, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) return;

    const char* row_b = (char*)((char*)boundary + y * pitch_boundary);
    if (row_b[x] != 0) return;

    const char* row_b_up = (char*)((char*)boundary + (y + 1) * pitch_boundary);
    const char* row_b_down = (char*)((char*)boundary + (y - 1) * pitch_boundary);

    if (row_b[x - 1] || row_b[x + 1] || row_b_up[x] || row_b_down[x]) {
        float* row = (float*)((char*)data + y * pitch);
        row[x] = value;
    }
}

// Top and bottom rows are solid walls (like a tube); left and right stay open so a scene's velocity field can
// flow through the domain instead of being zeroed at the edge (update_vector_boundary zeroes the velocity of
// solid cells). Advection and force kernels clamp their indices, so the open edges read and write nothing
// out of bounds.
__global__ void init_boundary(char* data, size_t pitch, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        char* row = (char*)((char*)data + y * pitch);
        if (y==0 || y == height-1){
            row[x]=1;
        }
        else{
            row[x] = 0;
        }
    }
}




__global__ void add_sphere_boundary(char* data, float R, int ox, int oy, size_t pitch, int width, int height){
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int xc=width/2+ox;
    int yc=height/2+oy;
    if (x < width && y < height) {
        if((float)((x-xc)*(x-xc)+(y-yc)*(y-yc))<R*R){
            char* row = (char*)((char*)data + y * pitch);
            row[x]=1;
        }
    }
}




__global__ void add_tum_logo_boundary(char* data, float* logo, float scale, size_t pitch_boundary, size_t pitch_logo, int width, int height) {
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
        if(x>x1&&x<x2&&y>y1&&y<y2){
            char* row = (char*)((char*)data + y * pitch_boundary);       
            float* logo_row = (float*)((char*)logo + ((int)((y-y1)/scale)) * pitch_logo);
            val=logo_row[(int)((x-x1)/scale)];
            
            if (val<0.5f){
                row[x]=1;
            }
        }
    }
}

__global__ void init_tum_logo_boundary(char* data, float* logo, float scale, size_t pitch, size_t pitch_logo, int width, int height) {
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
        if(x<x1||x>=x2||y<y1||y>=y2)
        {
            return;
        }
        char* row = (char*)((char*)data + y * pitch);              
        float* logo_row = (float*)((char*)logo + ((int)((y-y1)/scale)) * pitch_logo);
        val=logo_row[(int)((x-x1)/scale)];
        if (val>0.5){
            return;
        }
        else{
            row[x]=1;
        }
    }
}

       



void write_to_file_boundary(const char* u, int iter, int width, int height) {
    std::string folder ="w="+std::to_string(width)+"_h="+std::to_string(height);
    std::filesystem::create_directory(folder);
    std::ofstream out(folder+"/output_step_" + std::to_string(iter) + ".dat");
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            out <<static_cast<int>(u[i*width + j]) << " ";
        }
        out << "\n";
    }
}

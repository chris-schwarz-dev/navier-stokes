// Top and bottom rows are solid walls, like the sides of a tube. Left
// and right are left open on purpose, so a scene's initial or applied
// velocity field can actually flow through the domain instead of being
// zeroed the moment it reaches the edge (update_vector_boundary clamps
// velocity to zero on every cell this marks as boundary). Advection and
// force kernels already clamp their indices into range on their own, so
// leaving these two edges open does not read or write out of bounds.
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

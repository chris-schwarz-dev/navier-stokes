#include "kernels.cuh"
#include "skalar_fields.cuh"
#include "vector_fields.cuh"
#include "boundary.cuh"

// Texture object bound directly to a pitched linear device array (cudaResourceTypePitch2D, no copy into a
// cudaArray), with hardware bilinear filtering and clamp-to-edge addressing: one tex2D fetch replaces a
// hand-written 4-sample blend in advect_skalar / advect_velocity. Coordinates are unnormalised pixels and are
// passed as x + 0.5 (a texel centre sits at integer + 0.5). The source pointer changes every step (ping-pong
// buffers), so a texture object is created and destroyed around each single advection call.
cudaTextureObject_t create_skalar_texture(float* data, size_t pitch, int width, int height) {
    cudaResourceDesc res_desc = {};
    res_desc.resType = cudaResourceTypePitch2D;
    res_desc.res.pitch2D.devPtr = data;
    res_desc.res.pitch2D.desc = cudaCreateChannelDesc<float>();
    res_desc.res.pitch2D.width = width;
    res_desc.res.pitch2D.height = height;
    res_desc.res.pitch2D.pitchInBytes = pitch;

    cudaTextureDesc tex_desc = {};
    tex_desc.addressMode[0] = cudaAddressModeClamp;
    tex_desc.addressMode[1] = cudaAddressModeClamp;
    tex_desc.filterMode = cudaFilterModeLinear;
    tex_desc.readMode = cudaReadModeElementType;
    tex_desc.normalizedCoords = 0;

    cudaTextureObject_t tex = 0;
    cudaCreateTextureObject(&tex, &res_desc, &tex_desc, nullptr);
    return tex;
}

cudaTextureObject_t create_vector_texture(float2* data, size_t pitch, int width, int height) {
    cudaResourceDesc res_desc = {};
    res_desc.resType = cudaResourceTypePitch2D;
    res_desc.res.pitch2D.devPtr = data;
    res_desc.res.pitch2D.desc = cudaCreateChannelDesc<float2>();
    res_desc.res.pitch2D.width = width;
    res_desc.res.pitch2D.height = height;
    res_desc.res.pitch2D.pitchInBytes = pitch;

    cudaTextureDesc tex_desc = {};
    tex_desc.addressMode[0] = cudaAddressModeClamp;
    tex_desc.addressMode[1] = cudaAddressModeClamp;
    tex_desc.filterMode = cudaFilterModeLinear;
    tex_desc.readMode = cudaReadModeElementType;
    tex_desc.normalizedCoords = 0;

    cudaTextureObject_t tex = 0;
    cudaCreateTextureObject(&tex, &res_desc, &tex_desc, nullptr);
    return tex;
}

__global__ void advect_skalar(float2* u, float* dye_old, cudaTextureObject_t dye_old_tex, float* dye_new, char* boundary,  float dt, float dx, size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    if (x >= width || y >= height)
        return;

    size_t pitch_f = pitch_skalar / sizeof(float);
    size_t pitch_v = pitch_vector / sizeof(float2);
    size_t pitch_b = pitch_boundary / sizeof(char);

    if (boundary[y * pitch_b + x]) {
        dye_new[y * pitch_f + x] = dye_old[y * pitch_f + x];
        return;
    }

    float2 vel = u[y * pitch_v + x];
    float xt = x - vel.x * dt;
    float yt = y - vel.y * dt;

    xt = fminf(fmaxf(xt, 0.0f), width - 1.001f);
    yt = fminf(fmaxf(yt, 0.0f), height - 1.001f);

    dye_new[y * pitch_f + x] = tex2D<float>(dye_old_tex, xt + 0.5f, yt + 0.5f);
}



__global__ void advect_velocity(float2* u_old, cudaTextureObject_t u_old_tex, float2* u_new, char* boundary, float dt, float dx, size_t pitch_vector, size_t pitch_boundary, int width, int height){
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    if (x >= width || y >= height)
        return;

    size_t pitch_v = pitch_vector / sizeof(float2);


    if (!*((char*)((char*)boundary + y * pitch_boundary) + x)) {
        float2 vel = u_old[y * pitch_v + x];

        float xt = x - vel.x * dt;
        float yt = y - vel.y * dt;

        // Keep the back-traced point inside the grid: a trace that leaves the
        // domain (fast inflow at the left edge, for example) samples the
        // nearest edge cell instead, so the inflow simply continues. The
        // texture's clamp addressing would give the same result; clamping
        // here keeps it independent of how the texture is set up.
        xt = fminf(fmaxf(xt, 0.0f), width - 1.001f);
        yt = fminf(fmaxf(yt, 0.0f), height - 1.001f);

        u_new[y * pitch_v + x] = tex2D<float2>(u_old_tex, xt + 0.5f, yt + 0.5f);
    }
}





// Computes the pressure gradient (central differences) and subtracts it from u in one pass, shared-memory
// tiled like skalar_diffusion_implicit. Solid cells are left untouched. x/y are checked before the boundary
// mask: the mask has only `height` rows, but grid dimensions round up to a full block.
// Unlike most tiled kernels this one covers the outermost ring too and clamps its neighbour reads there
// (the tile's halo loads clamp the same way).
__global__ void subtract_pressure_gradient(float2* u, const float* __restrict__ p, char* boundary, float dx, size_t pitch_scalar, size_t pitch_vector, size_t pitch_boundary, int width, int height) {
    __shared__ float tile[34][34];

    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int tx = threadIdx.x + 1;
    int ty = threadIdx.y + 1;

    size_t pitch_s = pitch_scalar / sizeof(float);
    size_t pitch_v = pitch_vector / sizeof(float2);
    int cx = min(x, width - 1);
    int cy = min(y, height - 1);

    tile[ty][tx] = p[cy * pitch_s + cx];
    if (threadIdx.x == 0) {
        int lx = max(x - 1, 0);
        tile[ty][0] = p[cy * pitch_s + lx];
    }
    if (threadIdx.x == blockDim.x - 1) {
        int rx = min(x + 1, width - 1);
        tile[ty][tx + 1] = p[cy * pitch_s + rx];
    }
    if (threadIdx.y == 0) {
        int y_below = max(y - 1, 0);
        tile[0][tx] = p[y_below * pitch_s + cx];
    }
    if (threadIdx.y == blockDim.y - 1) {
        int y_above = min(y + 1, height - 1);
        tile[ty + 1][tx] = p[y_above * pitch_s + cx];
    }
    __syncthreads();

    if (x >= width || y >= height)
        return;
    if (*((char*)((char*)boundary + y * pitch_boundary) + x))
        return;

    float gx = (tile[ty][tx + 1] - tile[ty][tx - 1]) / 2 / dx;
    float gy = (tile[ty + 1][tx] - tile[ty - 1][tx]) / 2 / dx;  // ty+1 is y+1, ty-1 is y-1

    float2 u_val = u[y * pitch_v + x];
    u[y * pitch_v + x] = make_float2(u_val.x - gx, u_val.y - gy);
}


// Shared-memory tiled the same way as skalar_diffusion_implicit above
// (see its comment for the general approach).
__global__ void calc_divergence(float2* u, float* result, char* boundary, float dx, size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary, int width, int height) {
    __shared__ float2 tile[34][34];

    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int tx = threadIdx.x + 1;
    int ty = threadIdx.y + 1;

    size_t pitch_v = pitch_vector / sizeof(float2);
    size_t pitch_s = pitch_skalar / sizeof(float);
    int cx = min(x, width - 1);
    int cy = min(y, height - 1);

    tile[ty][tx] = u[cy * pitch_v + cx];
    if (threadIdx.x == 0) {
        int lx = max(x - 1, 0);
        tile[ty][0] = u[cy * pitch_v + lx];
    }
    if (threadIdx.x == blockDim.x - 1) {
        int rx = min(x + 1, width - 1);
        tile[ty][tx + 1] = u[cy * pitch_v + rx];
    }
    if (threadIdx.y == 0) {
        int y_below = max(y - 1, 0);
        tile[0][tx] = u[y_below * pitch_v + cx];
    }
    if (threadIdx.y == blockDim.y - 1) {
        int y_above = min(y + 1, height - 1);
        tile[ty + 1][tx] = u[y_above * pitch_v + cx];
    }
    __syncthreads();

    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1)
        return;

    if (*((char*)((char*)boundary + y * pitch_boundary) + x)){
        result[y * pitch_s + x] = 0.0f;
    }
    else{
    float2 uL = tile[ty][tx - 1];
    float2 uR = tile[ty][tx + 1];
    float2 uB = tile[ty - 1][tx];  // y-1, see skalar_diffusion_implicit's comment
    float2 uT = tile[ty + 1][tx];  // y+1

    float div = (uR.x - uL.x + uT.y - uB.y) / (2.0f * dx);

    result[y * pitch_s + x] = div;
    }
}



// Sums a scalar field over the grid into *d_sum (the caller zeroes it first). Each block tree-reduces its values
// in shared memory and thread 0 adds the block's partial sum with one atomicAdd: one atomic per block instead
// of one per cell. Needs blockDim.x * blockDim.y to be a power of two and blockDim.x * blockDim.y * sizeof(float)
// bytes of dynamic shared memory (third launch argument). Float atomics add in scheduling order, so the sum is
// not bitwise reproducible from run to run.
__global__ void compute_sum(float* dye, float* d_sum, size_t pitch, int width, int height) {
    extern __shared__ float sdata[];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;

    float val = 0.0f;
    if (x < width && y < height) {
        float* row = (float*)((char*)dye + y * pitch);
        val = row[x];
    }
    sdata[tid] = val;
    __syncthreads();

    for (unsigned int stride = (blockDim.x * blockDim.y) / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(d_sum, sdata[0]);
    }
}



    
__global__ void simple_bouyancy(float* temp, float2* force, float dt, float sig, float* t_avg, size_t pitch_skalar,  size_t pitch_vector, int width, int height){
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x < width && y < height) {
        float T = *((float*)((char*)temp + y * pitch_skalar)+x);
        *((float2*)((char*)force + y * pitch_vector)+x)=make_float2(0, sig*(T-(*t_avg/width/height)));
    }
}   


__global__ void differences(float* d_data_old,float* d_data_new,  int* result, float epsilon, size_t pitch, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        int pitch_in_floats = pitch / sizeof(float);

        float val_old = d_data_old[y * pitch_in_floats + x];
        float val_new = d_data_new[y * pitch_in_floats + x];

        if (fabsf(val_old - val_new) > epsilon) {
            atomicAdd(result, 1);
        }
    }
}

__global__ void vec_differences(float2* d_data_old,float2* d_data_new,  int* result, float epsilon, size_t pitch, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        int pitch_in_floats = pitch / sizeof(float2);

        float2 val_old = d_data_old[y * pitch_in_floats + x];
        float2 val_new = d_data_new[y * pitch_in_floats + x];

        if (fabsf(val_old.x - val_new.x) > epsilon || fabsf(val_old.y - val_new.y) > epsilon ) {
            atomicAdd(result, 1);
        }
    }
}


__global__ void add_force(float2* u, float2* force, char* boundary, float dt, size_t pitch_vector, size_t pitch_boundary, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x >= width || y >= height)   // bounds first: boundary has only `height` rows, the grid rounds up
        return;
    if (*((char*)((char*)boundary + y * pitch_boundary) + x)) return;

    size_t pitch_v = pitch_vector / sizeof(float2);  

    float2 u_val = u[y * pitch_v + x];
    float2 f_val = force[y * pitch_v + x];

    u[y * pitch_v + x] = make_float2(
        u_val.x + dt * f_val.x,
        u_val.y + dt * f_val.y
    );
}

// Computes the buoyancy force from temperature and adds it straight to u in one pass (fused: it used
// to be a force field written by one kernel and added by a second). Only the y component changes.
// Bounds are checked before the boundary mask (the mask has only `height` rows; the grid rounds up).
// The velocity clamp that used to live here is limit_velocity() now.
__global__ void apply_buoyancy_force(float2* u, float* temp, char* boundary, float dt, float sig, float alpha, float* t_avg, size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x >= width || y >= height)
        return;
    if (*((char*)((char*)boundary + y * pitch_boundary) + x))
        return;

    size_t pitch_s = pitch_skalar / sizeof(float);
    size_t pitch_v = pitch_vector / sizeof(float2);

    float T = temp[y * pitch_s + x];
    float force_y = -alpha * T + sig * (T - (*t_avg / width / height));

    float2 u_val = u[y * pitch_v + x];
    u[y * pitch_v + x] = make_float2(u_val.x, u_val.y + dt * force_y);
}

// Velocity limiter: clamps each component to [-vmax, vmax] (vmax = 0.9 dx/dt, a Courant number of 0.9 per
// component). Not needed for stability: semi-Lagrangian advection is stable at any Courant number. It is
// a deliberate limiter that keeps back-traces short (accuracy) and caps runaway speeds from the forces,
// at the price of truncating physical speeds above vmax (flow around an obstacle reaches ~2x the inflow).
// It used to be hidden inside apply_buoyancy_force; it is its own step now so it is visible and can be
// switched off (vmax <= 0) to measure its effect.
__global__ void limit_velocity(float2* u, const char* boundary, float vmax, size_t pitch_vector, size_t pitch_boundary, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x >= width || y >= height)
        return;
    if (*((char*)((char*)boundary + y * pitch_boundary) + x))
        return;
    size_t pitch_v = pitch_vector / sizeof(float2);
    float2 v = u[y * pitch_v + x];
    u[y * pitch_v + x] = make_float2(fminf(fmaxf(v.x, -vmax), vmax), fminf(fmaxf(v.y, -vmax), vmax));
}




// One Jacobi iteration of backward-Euler diffusion, (I - alpha L) x = rhs with alpha = nu dt / dx^2:
//     x_{k+1} = (rhs + alpha * sum of the 4 neighbours of x_k) / (1 + 4 alpha)
// rhs is the field at the start of the step and stays fixed for the whole solve, so the iterations converge to
// the backward-Euler solution: unconditionally stable, one physical step of diffusion for any iteration count.
// (Until 2026-11 the centre term was the current iterate instead of rhs: one explicit diffusion step per
// iteration, so the effective viscosity grew with the iteration count. tests/test_physics.cu checks the fix.)
//
// Shared-memory tiled: each block loads its (blockDim.x+2) x (blockDim.y+2) tile of the field (its cells plus
// a 1-cell halo) once, so the 4 neighbour reads come from shared memory. The tile is 34 x 34, the largest block
// (32 x 32) plus halo; smaller blocks use part of it. The boundary mask is read from global memory directly.
__global__ void skalar_diffusion_implicit( float* dye_old, float* dye_new, const float* rhs, const char* boundary, float alpha, size_t pitch, size_t pitch_boundary,int width, int height ) {
    __shared__ float tile[34][34];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int tx = threadIdx.x + 1;
    int ty = threadIdx.y + 1;

    // Clamped so the loads never read outside the array, for any grid size (the live viewer allows sizes that are
    // not a multiple of the block size). A clamped value loaded for a thread outside the domain is never read.
    int cx = min(x, width - 1);
    int cy = min(y, height - 1);
    float* row_c = (float*)((char*)dye_old + cy * pitch);
    tile[ty][tx] = row_c[cx];
    if (threadIdx.x == 0) {
        int lx = max(x - 1, 0);
        tile[ty][0] = row_c[lx];
    }
    if (threadIdx.x == blockDim.x - 1) {
        int rx = min(x + 1, width - 1);
        tile[ty][tx + 1] = row_c[rx];
    }
    if (threadIdx.y == 0) {
        int y_below = max(y - 1, 0);
        tile[0][tx] = ((float*)((char*)dye_old + y_below * pitch))[cx];
    }
    if (threadIdx.y == blockDim.y - 1) {
        int y_above = min(y + 1, height - 1);
        tile[ty + 1][tx] = ((float*)((char*)dye_old + y_above * pitch))[cx];
    }
    __syncthreads();

    if (x >= 1 && x < width - 1 && y >= 1 && y < height - 1) {
        const char* row_b = (char*)((char*)boundary + y * pitch_boundary);
        const char* row_b_up = (char*)((char*)boundary + (y+1) * pitch_boundary);
        const char* row_b_down = (char*)((char*)boundary + (y-1) * pitch_boundary);

        float* row_new = (float*)((char*)dye_new + y * pitch);

        if (row_b[x] != 0) {
            row_new[x] = tile[ty][tx];
            return;
        }

        float center = tile[ty][tx];   // current iterate x_k: only used as the mirrored value of a solid neighbour
        float rhs_c = ((const float*)((const char*)rhs + y * pitch))[x];   // u^n, fixed for the whole solve

        // No-flux (insulating) wall: a solid neighbour reflects the centre cell's own value instead of supplying its
        // stored value (0, since dye is never written into a wall cell). Otherwise every fluid cell touching a wall or
        // obstacle would diffuse toward 0 and the dye would be absorbed.
        // tile[ty+1] is y+1 ("up" in this code), tile[ty-1] is y-1 ("down").
        float up     = row_b_up[x]   ? center : tile[ty + 1][tx];
        float down   = row_b_down[x] ? center : tile[ty - 1][tx];
        float left   = row_b[x - 1]  ? center : tile[ty][tx - 1];
        float right  = row_b[x + 1]  ? center : tile[ty][tx + 1];

        row_new[x] = (rhs_c + alpha * (left + right + up + down)) / (1.0f + 4.0f * alpha);
    }
}

// Shared-memory tiled the same way as skalar_diffusion_implicit above
// (see its comment for the general approach); tile holds float2 here
// since this diffuses the velocity field, not a scalar one.
__global__ void vel_diffusion_implicit(float2* u_old, float2* u_new, const float2* rhs, const char* boundary, float vis,float dt,float dx,size_t pitch_vec, size_t pitch_boundary, int width,int height) {
    __shared__ float2 tile[34][34];

    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int tx = threadIdx.x + 1;
    int ty = threadIdx.y + 1;

    size_t pitch_f2 = pitch_vec / sizeof(float2);
    int cx = min(x, width - 1);
    int cy = min(y, height - 1);
    float2* row_c = (float2*)((char*)u_old + cy * pitch_vec);
    tile[ty][tx] = row_c[cx];
    if (threadIdx.x == 0) {
        int lx = max(x - 1, 0);
        tile[ty][0] = row_c[lx];
    }
    if (threadIdx.x == blockDim.x - 1) {
        int rx = min(x + 1, width - 1);
        tile[ty][tx + 1] = row_c[rx];
    }
    if (threadIdx.y == 0) {
        int y_below = max(y - 1, 0);
        tile[0][tx] = ((float2*)((char*)u_old + y_below * pitch_vec))[cx];
    }
    if (threadIdx.y == blockDim.y - 1) {
        int y_above = min(y + 1, height - 1);
        tile[ty + 1][tx] = ((float2*)((char*)u_old + y_above * pitch_vec))[cx];
    }
    __syncthreads();

    if (x >= 1 && x < width - 1 && y >= 1 && y < height - 1) {
        const char* row_b = (char*)((char*)boundary + y * pitch_boundary);
        if (row_b[x]) {
            float2* row_new = (float2*)((char*)u_new + y * pitch_vec);
            row_new[x] = tile[ty][tx];
            return;
        }

        float a = dt * vis / (dx * dx);
        float denom = 1.0f + 4.0f * a;

        float2 rhs_c = rhs[y * pitch_f2 + x];   // u^n, fixed for the whole solve
        float2 up     = tile[ty + 1][tx];  // y+1, see skalar_diffusion_implicit's comment
        float2 down   = tile[ty - 1][tx];  // y-1
        float2 left   = tile[ty][tx - 1];
        float2 right  = tile[ty][tx + 1];

        float2 result;
        result.x = (rhs_c.x + a * (left.x + right.x + up.x + down.x)) / denom;
        result.y = (rhs_c.y + a * (left.y + right.y + up.y + down.y)) / denom;

        u_new[y * pitch_f2 + x] = result;
    }
}





// Red-black Gauss-Seidel sweep for the pressure Poisson equation. Call once with color = 0 (red, (x+y) even) and
// once with color = 1 (black) per iteration; both work in place on p. That is race-free because every neighbour
// in the 5-point stencil has the opposite colour: the red half-sweep reads only black cells and writes only red
// cells, and the black half-sweep then sees the fresh red values (about twice the convergence of Jacobi).
// Shared-memory tiled like skalar_diffusion_implicit. Every thread loads its cell (and a halo cell on block
// borders) whatever its colour, because a cell of the other colour is a neighbour that an active thread needs;
// only after __syncthreads() does a thread of the wrong colour return. The tile is a snapshot of cells that
// this launch never writes.
__global__ void calc_pressure_rb(float* p, const float* divergence, float dx, size_t pitch_skalar, int width, int height, int color) {
    __shared__ float tile[34][34];

    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int tx = threadIdx.x + 1;
    int ty = threadIdx.y + 1;

    size_t pitch_f = pitch_skalar / sizeof(float);
    int cx = min(x, width - 1);
    int cy = min(y, height - 1);

    tile[ty][tx] = p[cy * pitch_f + cx];
    if (threadIdx.x == 0) {
        int lx = max(x - 1, 0);
        tile[ty][0] = p[cy * pitch_f + lx];
    }
    if (threadIdx.x == blockDim.x - 1) {
        int rx = min(x + 1, width - 1);
        tile[ty][tx + 1] = p[cy * pitch_f + rx];
    }
    if (threadIdx.y == 0) {
        int y_below = max(y - 1, 0);
        tile[0][tx] = p[y_below * pitch_f + cx];
    }
    if (threadIdx.y == blockDim.y - 1) {
        int y_above = min(y + 1, height - 1);
        tile[ty + 1][tx] = p[y_above * pitch_f + cx];
    }
    __syncthreads();

    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) return;
    if ((x + y) % 2 != color) return;

    float pL = tile[ty][tx - 1];
    float pR = tile[ty][tx + 1];
    float pT = tile[ty + 1][tx];  // y+1, see skalar_diffusion_implicit's comment
    float pB = tile[ty - 1][tx];  // y-1

    float div = divergence[y * pitch_f + x];

    p[y * pitch_f + x] = 0.25f * (pL + pR + pT + pB - dx * dx * div);
}








// dye, u, p and T are passed by reference with their scratch buffers because the loops ping-pong each pair with
// std::swap a data-dependent number of times (they can exit early): the caller must end up pointing at the buffer
// that holds the result. The scratch buffers (T_avg, d_dif, h_dif) are allocated once by the caller (StepScratch)
// instead of cudaMalloc / cudaFree on every step, which would synchronise with the driver each time.
void create_step_scratch(StepScratch& s) {
    CUDA_CHECK(cudaMalloc(&s.T_avg, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&s.d_dif, sizeof(int)));
    s.h_dif = (int*)malloc(sizeof(int));
}

void destroy_step_scratch(StepScratch& s) {
    cudaFree(s.T_avg);
    cudaFree(s.d_dif);
    free(s.h_dif);
    s = StepScratch{};
}

void simulation_update_step(Fields& F, const StepParams& P, dim3 grid, dim3 block, StepScratch& S) {
    // Every tiled kernel below uses a fixed 34x34 shared tile (a 32x32 block plus its 1-cell halo).
    if (block.x > MAX_TILE || block.y > MAX_TILE) {
        fprintf(stderr, "simulation_update_step: block %ux%u is larger than the %dx%d shared-memory tile\n",
                block.x, block.y, MAX_TILE, MAX_TILE);
        std::exit(1);
    }
    // Short local names for the fields (references where the step swaps buffers).
    float*& dye = F.dye;
    float*& dye2 = F.dye2;
    float2*& u = F.u;
    float2*& u2 = F.u2;
    float*& p = F.pressure;
    float*& T = F.temp_field;
    float*& T2 = F.temp_field2;
    char* boundary = F.boundary;
    char* heat_source_boundary = F.heat_source_boundary;
    const float heat_source_value = F.heat_source_value;
    float2* force = F.f_field;
    float* divergence = F.div_field;
    const size_t pitch_skalar = F.pitch_skalar, pitch_vector = F.pitch_vector, pitch_boundary = F.pitch_boundary;
    const int width = F.width, height = F.height;
    const float vis = P.vis, bouyancy = P.bouyancy, vmax = P.vmax, dt = P.dt, dx = P.dx, epsilon = P.epsilon;
    const int N = P.N;
    float* T_avg = S.T_avg;
    int* d_dif = S.d_dif;
    int* h_dif = S.h_dif;


    // Only scene 7 (the TUM logo heat source) sets a nonzero heat_source_value. In every other scene temp_field is
    // permanently 0, which diffuses and advects to 0, so the temperature pipeline (diffusion loop + advection) is
    // skipped there. compute_sum / apply_buoyancy_force stay unconditional: with T = 0 their force is exactly 0
    // and they are cheap.
    bool simulate_temperature = (heat_source_value != 0.0f);

    cudaMemset(T_avg, 0, sizeof(float));
    compute_sum<<<grid, block, block.x * block.y * sizeof(float)>>>(T, T_avg, pitch_skalar, width, height);
    apply_buoyancy_force<<<grid, block>>>(u, T, boundary, dt, bouyancy, 0.001f, T_avg, pitch_skalar, pitch_vector, pitch_boundary, width, height);
    if (vmax > 0.0f)
        limit_velocity<<<grid, block>>>(u, boundary, vmax, pitch_vector, pitch_boundary, width, height);

    add_force<<<grid, block>>>(u, force, boundary, dt, pitch_vector, pitch_boundary, width, height);
    update_vector_boundary<<<grid, block>>>(u, boundary, pitch_vector, pitch_boundary, width, height, P.lid_u);


    cudaTextureObject_t u_advect_tex = create_vector_texture(u, pitch_vector, width, height);
    advect_velocity<<<grid, block>>>(u, u_advect_tex, u2, boundary, dt, dx,  pitch_vector, pitch_boundary, width, height);
    cudaDestroyTextureObject(u_advect_tex);
    update_vector_boundary<<<grid, block>>>(u2, boundary, pitch_vector, pitch_boundary, width, height, P.lid_u);
    std::swap(u, u2);

    
    // A convergence check is a full-grid kernel plus a blocking device-to-host copy. Checking every
    // CONVERGENCE_CHECK_INTERVAL iterations (and always on the last, so N is respected) keeps the early exit but
    // cuts the number of syncs per step by that factor.
    const int CONVERGENCE_CHECK_INTERVAL = 4;

    int i;
    float a = vis * dt / (dx * dx);
    // Backward Euler: (I - a L) u^{n+1} = u^n. u^n is copied once into F.rhs_v and stays the right-hand side of
    // every Jacobi iteration; the iterate ping-pongs between u and u2.
    CUDA_CHECK(cudaMemcpyAsync(F.rhs_v, u, pitch_vector * height, cudaMemcpyDeviceToDevice));
    for (i = 0; i < N; i++) {
        vel_diffusion_implicit<<<grid, block>>>(u, u2, F.rhs_v, boundary, vis, dt, dx, pitch_vector, pitch_boundary, width, height);
        update_vector_boundary<<<grid, block>>>(u2, boundary, pitch_vector, pitch_boundary, width, height, P.lid_u);
        std::swap(u, u2);

        bool is_last = (i == N - 1);
        if (!is_last && (i + 1) % CONVERGENCE_CHECK_INTERVAL != 0) {
            continue;
        }

        cudaMemset(d_dif, 0, sizeof(int));
        vec_differences<<<grid, block>>>(u, u2, d_dif, epsilon, pitch_vector, width, height);
        cudaMemcpy(h_dif, d_dif, sizeof(int), cudaMemcpyDeviceToHost);
        if(*h_dif==0){
            break;
        }
    }
    // u already holds the latest result here: each loop iteration above
    // ends with a swap right after writing the new value, so no matter
    // how many iterations ran (full N, or an early break), u is current.


    calc_divergence<<<grid, block>>>(u, divergence, boundary, dx, pitch_skalar, pitch_vector, pitch_boundary, width, height);
    for (int i=0; i<N; i++){
        calc_pressure_rb<<<grid, block>>>(p, divergence, dx, pitch_skalar, width, height, 0);  // red
        calc_pressure_rb<<<grid, block>>>(p, divergence, dx, pitch_skalar, width, height, 1);  // black
        update_skalar_boundary_Neumann<<<grid, block>>>(p, boundary, pitch_skalar, pitch_boundary, width, height);
    }
    // Unlike the old Jacobi version, calc_pressure_rb updates p in
    // place (both color passes read and write the same buffer, see the
    // kernel's own comment for why that is race-free), so p already
    // holds the latest result here, no trailing swap needed.


    subtract_pressure_gradient<<<grid, block>>>(u, p, boundary, dx, pitch_skalar, pitch_vector, pitch_boundary, width, height);
    update_vector_boundary<<<grid, block>>>(u, boundary, pitch_vector, pitch_boundary,width, height, P.lid_u);

    
    float alpha = vis * dt / (dx * dx);
    CUDA_CHECK(cudaMemcpyAsync(F.rhs_s, dye, pitch_skalar * height, cudaMemcpyDeviceToDevice));   // fixed RHS dye^n
    for (int i = 0; i<N; i++) {
        skalar_diffusion_implicit<<<grid, block>>>(dye, dye2, F.rhs_s, boundary, alpha, pitch_skalar, pitch_boundary,width, height);
        std::swap(dye, dye2);

        // Same reasoning as the velocity-diffusion loop above: check
        // convergence only every CONVERGENCE_CHECK_INTERVAL iterations
        // instead of every single one, to cut blocking syncs.
        bool is_last = (i == N - 1);
        if (!is_last && (i + 1) % CONVERGENCE_CHECK_INTERVAL != 0) {
            continue;
        }

        cudaMemset(d_dif, 0, sizeof(int));
        differences<<<grid, block>>>(dye, dye2, d_dif, epsilon, pitch_skalar, width, height);
        cudaMemcpy(h_dif, d_dif, sizeof(int), cudaMemcpyDeviceToHost);
        if(*h_dif==0){
            break;
        }
    }
    // dye already holds the latest result here, same reasoning as the
    // velocity loop above.


    cudaTextureObject_t dye_advect_tex = create_skalar_texture(dye, pitch_skalar, width, height);
    advect_skalar<<<grid, block>>>(u, dye, dye_advect_tex, dye2, boundary, dt, dx, pitch_skalar, pitch_vector, pitch_boundary, width, height);
    cudaDestroyTextureObject(dye_advect_tex);
    // advect_skalar reads dye (the diffused result above) and writes the
    // advected result into dye2, without this swap the caller would be
    // left holding the pre-advection, diffusion-only frame every step,
    // and the actual advected result would be discarded as scratch on
    // the next call.
    std::swap(dye, dye2);


    // Temperature diffusion: heat diffuses like dye (same kernel, insulated at solid boundaries).
    // heat_source_boundary marks the ring of fluid cells touching the heat-source object (see
    // add_boundary_adjacent_heat and load_tum_logo_heat_source_scene); re-applying it after every iteration pins
    // those cells to heat_source_value, so the object acts as a fixed-temperature source. Skipped unless
    // simulate_temperature.
    if (simulate_temperature) {
        float alpha_T = vis * dt / (dx * dx);
        CUDA_CHECK(cudaMemcpyAsync(F.rhs_s, T, pitch_skalar * height, cudaMemcpyDeviceToDevice));   // fixed RHS T^n
        for (int i = 0; i < N; i++) {
            skalar_diffusion_implicit<<<grid, block>>>(T, T2, F.rhs_s, boundary, alpha_T, pitch_skalar, pitch_boundary, width, height);
            add_boundary_adjacent_heat<<<grid, block>>>(T2, heat_source_boundary, heat_source_value, pitch_skalar, pitch_boundary, width, height);
            std::swap(T, T2);

            bool is_last = (i == N - 1);
            if (!is_last && (i + 1) % CONVERGENCE_CHECK_INTERVAL != 0) {
                continue;
            }

            cudaMemset(d_dif, 0, sizeof(int));
            differences<<<grid, block>>>(T, T2, d_dif, epsilon, pitch_skalar, width, height);
            cudaMemcpy(h_dif, d_dif, sizeof(int), cudaMemcpyDeviceToHost);
            if (*h_dif == 0) {
                break;
            }
        }
        // T already holds the latest result here, same reasoning as the
        // dye/velocity loops above.

        // Temperature is carried by the flow like dye: this is what lets the heat rise with the plume it drives.
        // u is this step's final, divergence-free velocity (including the buoyancy force).
        cudaTextureObject_t T_advect_tex = create_skalar_texture(T, pitch_skalar, width, height);
        advect_skalar<<<grid, block>>>(u, T, T_advect_tex, T2, boundary, dt, dx, pitch_skalar, pitch_vector, pitch_boundary, width, height);
        cudaDestroyTextureObject(T_advect_tex);
        std::swap(T, T2);
    }

    CUDA_CHECK(cudaGetLastError());   // launch errors of this step (bad configuration); no device sync
}

// Creates a CUDA texture object bound directly to a pitched linear
// device array, no copy into a separate cudaArray needed
// (cudaResourceTypePitch2D reads the existing pitched buffer as-is),
// with hardware bilinear filtering and clamp-to-edge addressing. This
// is what lets advect_skalar/advect_velocity below replace their old
// hand-written 4-sample bilinear blend with a single tex2D fetch: the
// texture unit does that interpolation itself, in dedicated hardware,
// through the texture cache, instead of 4 separate global memory loads
// per thread that neighboring threads (whose own samples overlap)
// would otherwise redundantly repeat.
//
// Coordinates are unnormalized pixel coordinates (not [0,1]); the
// caller passes plain pixel coordinates offset by +0.5, since CUDA's
// texture unit treats a texel's center as sitting at
// integer-coordinate+0.5, not at the bare integer coordinate (without
// that offset, sampling at an integer xt would land exactly between
// two texels instead of on one, shifting every result by half a
// pixel).
//
// dye_old/u_old's own pointer changes every step (they get swapped
// with dye_new/u_new after each advect_*<<<...>>> call), so a fresh
// texture object is created and destroyed around each single call
// instead of being cached: cudaCreateTextureObject/
// cudaDestroyTextureObject are cheap host-side calls, and
// advect_skalar/advect_velocity are each called only once per step
// (not in a Jacobi-style loop), so this adds a small, bounded, fixed
// per-step cost in exchange for a real memory-bandwidth win in the
// kernel itself.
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

        // Clamp the traced-back position itself, not just the floored
        // index, so tx/ty always land in [0,1). Without this, a cell
        // whose trace-back lands outside the domain (a fast inflow at
        // the left edge, for example) gets a weight outside [0,1) and
        // the bilinear fetch below extrapolates instead of
        // interpolating, corrupting velocity right at the edge.
        xt = fminf(fmaxf(xt, 0.0f), width - 1.001f);
        yt = fminf(fmaxf(yt, 0.0f), height - 1.001f);

        u_new[y * pitch_v + x] = tex2D<float2>(u_old_tex, xt + 0.5f, yt + 0.5f);
    }
}





// Computes the pressure gradient and subtracts it straight from u in
// one pass, instead of calc_gradient writing it to a separate
// `gradient` field that a second add_force<<<...>>>(u, gradient, ...,
// -1.0f, ...) call then reads back and subtracts. Fuses what used to
// be two kernel launches (and a full float2 grid round trip through
// the gradient field in between) into one, with identical results:
// like the old add_force call, a boundary cell is left completely
// untouched, both kernels agreed on that even though the old
// calc_gradient technically still computed and stored a (0,0) gradient
// there first, add_force's own boundary check meant that value was
// never actually read or used. Checking x/y bounds before the boundary
// mask, unlike the two kernels this replaces (both of which checked
// boundary first): boundary is only allocated `height` rows deep, so
// checking it first for a y at or past height, possible since grid
// dimensions round up to a full block, read past the array outright.
// Shared-memory tiled the same way as skalar_diffusion_implicit further
// below (see its comment for the general approach). Unlike most of the
// other tiled kernels, this one processes the whole grid, including
// the outermost ring (only x>=width/y>=height is excluded, not the
// stricter x<=0/x>=width-1 used elsewhere), clamping its neighbor
// reads at that ring instead of skipping it; the tile's own halo loads
// already clamp the same way, so a thread at the domain edge reading
// tile[ty][tx-1] (say) gets exactly the same clamped-to-self value the
// un-tiled xp0/xp1/yp0/yp1 clamping produced.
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



// Sums dye/temperature over the whole grid into *d_sum (caller must
// cudaMemset it to 0 first). Every thread used to atomicAdd its own
// value straight into *d_sum directly, i.e. up to width*height
// (roughly a million, at the default 1024x1024) threads all
// contending for the same single memory location every step. Instead,
// each block first reduces its own threads' values into one partial
// sum in shared memory (a standard tree reduction, halving the active
// thread count each step), and only thread 0 of each block does one
// atomicAdd with that partial sum, cutting the atomic contention from
// one add per cell down to one add per block (grid.x*grid.y of them).
// Assumes blockDim.x*blockDim.y is a power of two, true for every
// block shape actually used in this project (dim3 block(16, 16) by
// default, and the square power-of-two sizes Benchamark in helpers.cu
// tests). Needs blockDim.x*blockDim.y*sizeof(float) bytes of dynamic
// shared memory, passed as the third <<<...>>> launch argument.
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
    if (*((char*)((char*)boundary + y * pitch_boundary) + x)) return;
    if (x >= width || y >= height)
        return;

    size_t pitch_v = pitch_vector / sizeof(float2);  

    float2 u_val = u[y * pitch_v + x];
    float2 f_val = force[y * pitch_v + x];

    u[y * pitch_v + x] = make_float2(
        u_val.x + dt * f_val.x,
        u_val.y + dt * f_val.y
    );
}

// Computes the buoyancy force from temperature and adds it straight to
// u in one pass, instead of simple_bouyancy_2 writing it to a separate
// `bouyancy_force` field that a second add_force_buoyancy<<<...>>>
// call then reads back. Fuses what used to be two kernel launches (and
// a full float2 grid round trip through the bouyancy_force field in
// between) into one. The force's x component was always exactly 0 by
// construction (make_float2(0, ...) in the old simple_bouyancy_2), so
// u.x + dt*0 was always just u.x unchanged, but the old
// add_force_buoyancy still clamped it to +-vmax every step regardless
// (it clamps both components, not just the one the force actually
// touches); u.x is still clamped here too, to match that exactly,
// since it is the only place in the whole step that bounds velocity
// magnitude at all. A boundary cell is skipped entirely: the old
// simple_bouyancy_2 still computed and stored a force there (it had no
// boundary check at all), but add_force_buoyancy's own boundary check
// meant that value was never actually read or used, so skipping it
// here changes nothing observable, it just avoids the wasted work.
// Checking x/y bounds before the boundary mask, unlike the old
// add_force_buoyancy (which checked boundary first, and could then
// read past the `height`-rows-deep boundary array for a y at or past
// height, possible since grid dimensions round up to a full block).
__global__ void apply_buoyancy_force(float2* u, float* temp, char* boundary, float dt, float sig, float alpha, float vmax, float* t_avg, size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary, int width, int height) {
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
    float y_val_new = u_val.y + dt * force_y;
    u[y * pitch_v + x] = make_float2(
        fminf(fmaxf(u_val.x, -vmax), vmax),
        fminf(fmaxf(y_val_new, -vmax), vmax)
    );
}




// Shared-memory tiled: each block loads its own (blockDim.x+2) x
// (blockDim.y+2) tile of dye_old (its own cells plus a 1-cell halo)
// into shared memory once, so the 4 neighbor reads below come from
// shared memory instead of each being a separate global memory
// transaction, redundantly repeated by every neighboring thread that
// needs that same value. tile is sized for the largest block this
// project ever launches (32x32, the hardware max, even though 16x16 is
// the actual default per Benchamark's own measurements, see
// PERFORMANCE_IDEAS.md item 10); a smaller block just uses less of it.
// The boundary mask is still read
// directly from global memory (unchanged), only the float field data
// is tiled, since that is the dominant bandwidth consumer (4 bytes vs
// 1) and keeping the boundary reads as-is keeps this change smaller.
__global__ void skalar_diffusion_implicit( float* dye_old, float* dye_new, const char* boundary, float alpha, size_t pitch, size_t pitch_boundary,int width, int height ) {
    __shared__ float tile[34][34];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int tx = threadIdx.x + 1;
    int ty = threadIdx.y + 1;

    // Clamped purely so these loads can never read outside the
    // allocated array, safe for any grid size, including ones not
    // evenly divisible by the block size (the live viewer's grid
    // resize control allows arbitrary dimensions). A clamped value
    // loaded on behalf of a thread whose real (x, y) turns out to be
    // outside the domain is simply never read by anyone below, since
    // no in-range neighbor would reference that tile slot.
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

        float center = tile[ty][tx];

        // No-flux (insulating) wall condition: a solid neighbor
        // reflects the center cell's own value back instead of
        // supplying its own stored value, which is always 0 since
        // dye never gets written into a wall cell. Without this, every
        // fluid cell touching a wall, the sphere, or the TUM logo
        // obstacle diffused toward that free 0 each step, silently
        // absorbing dye into solid boundaries instead of keeping it in
        // the fluid.
        // tile[ty+1] is y+1 ("up" in this project's convention, e.g.
        // row_up above), tile[ty-1] is y-1 ("down"); see the loop above.
        float up     = row_b_up[x]   ? center : tile[ty + 1][tx];
        float down   = row_b_down[x] ? center : tile[ty - 1][tx];
        float left   = row_b[x - 1]  ? center : tile[ty][tx - 1];
        float right  = row_b[x + 1]  ? center : tile[ty][tx + 1];

        row_new[x] = (center + alpha * (left + right + up + down)) / (1.0f + 4.0f * alpha);
    }
}

// Shared-memory tiled the same way as skalar_diffusion_implicit above
// (see its comment for the general approach); tile holds float2 here
// since this diffuses the velocity field, not a scalar one.
__global__ void vel_diffusion_implicit(float2* u_old, float2* u_new, const char* boundary, float vis,float dt,float dx,size_t pitch_vec, size_t pitch_boundary, int width,int height) {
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

        float2 center = tile[ty][tx];
        float2 up     = tile[ty + 1][tx];  // y+1, see skalar_diffusion_implicit's comment
        float2 down   = tile[ty - 1][tx];  // y-1
        float2 left   = tile[ty][tx - 1];
        float2 right  = tile[ty][tx + 1];

        float2 result;
        result.x = (center.x + a * (left.x + right.x + up.x + down.x)) / denom;
        result.y = (center.y + a * (left.y + right.y + up.y + down.y)) / denom;

        u_new[y * pitch_f2 + x] = result;
    }
}





// Red-Black Gauss-Seidel pressure solve. Replaces the previous plain
// Jacobi scheme, which read every neighbor from a separate "old"
// buffer and wrote into a separate "new" buffer, converging slowly
// since every cell only ever saw the previous iteration's values.
//
// Call once with color=0 (red: (x+y) even) and once with color=1
// (black: (x+y) odd) per iteration, both operating on the same buffer
// p in place, no second buffer needed. This is race-free without
// double buffering because every cell's four neighbors in this 5-point
// stencil always have the opposite color: the red half-sweep only ever
// reads black cells (all untouched so far this iteration) and only
// ever writes red cells, and vice versa for the black half-sweep run
// right after it. It also converges roughly twice as fast per
// iteration as Jacobi, since the black half-sweep already sees this
// same iteration's freshly updated red values instead of the previous
// iteration's.
// Shared-memory tiled the same way as skalar_diffusion_implicit above
// (see its comment for the general approach). Every thread in the
// block still loads its own cell (and, for border threads, a halo
// cell) into the shared tile regardless of its own color, since an
// inactive-color thread's cell may be exactly the neighbor an
// adjacent active-color thread needs; only after the load and
// __syncthreads() does a thread check its own color and bail out if it
// is not the one this launch is updating. This does not add any new
// race compared to the un-tiled version: every cell this launch writes
// still only has opposite-color neighbors (true for any two
// grid-adjacent cells in a checkerboard coloring), and this launch
// never writes an opposite-color cell, so the shared snapshot of those
// read-only neighbors, taken once at the start of this launch, can
// never go stale during it, on this or any other block.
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








// dye, u, p, and T are taken by reference (not by value) together with
// their scratch buffers, because this function ping-pongs each pair
// with std::swap an unpredictable, data-dependent number of times (the
// Jacobi loops below can converge early). Swapping plain pointer
// parameters only swaps this function's own local copies, it can never
// tell the caller which buffer ended up holding the fresh result. With
// reference parameters, every swap here directly updates the caller's
// own variables, so the caller is always left pointing at the correct,
// current buffer regardless of how many iterations any loop took.
// T_avg, d_dif, and h_dif are allocated once by the caller and passed
// in, rather than cudaMalloc'd/cudaFree'd (and malloc'd/free'd) here on
// every single call. cudaMalloc/cudaFree are synchronizing driver
// calls; doing them on every simulation step, once per rendered frame
// in the live viewer, added GPU/driver overhead for nothing, since
// these buffers are the same fixed size (one float, one int) on every
// call regardless of grid resolution.
void simulation_update_step(float*& dye, float*& dye2,
                float2*& u, float2*& u2,
                char* boundary,
                float*& p, float*& p2,
                float*& T, float*& T2, char* heat_source_boundary, float heat_source_value,
                float2* force, float2* bouyancy_force, float2* gradient,
                float* divergence,
                float vis, float bouyancy, float vmax, float dt, float dx, int N, float epsilon,
                size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary,
                int width, int height,
                dim3 grid, dim3 block,
                float* T_avg, int* d_dif, int* h_dif){

    // Only scene 7 (the TUM logo heat source) ever sets a nonzero
    // heat_source_value; every other scene's temp_field sits at a
    // permanent, never-touched 0, and a permanent 0 field diffuses and
    // advects to 0 no matter how many times those kernels run on it.
    // Used below to skip the expensive part of the temperature
    // pipeline, the N-iteration diffusion loop plus its advection, for
    // scenes that don't use it.
    //
    // compute_sum/apply_buoyancy_force themselves stay unconditional,
    // even though the force they compute is also always exactly 0
    // here (T all 0 makes both terms of apply_buoyancy_force's force_y
    // vanish): apply_buoyancy_force is the only place in the whole
    // step that clamps u to [-vmax, vmax] (see its own comment), so
    // skipping it would have silently removed the simulation's only
    // velocity bound for every scene that doesn't use temperature, not
    // simply skipped a zero force. Confirmed by testing: gating this
    // too let scene 1's velocity/dye diverge measurably from the
    // ungated version over a few hundred steps, this pair is cheap
    // enough (two single-pass kernels, not an N-iteration loop) that
    // there is no real benefit to gating it anyway.
    bool simulate_temperature = (heat_source_value != 0.0f);

    cudaMemset(T_avg, 0, sizeof(float));
    compute_sum<<<grid, block, block.x * block.y * sizeof(float)>>>(T, T_avg, pitch_skalar, width, height);
    apply_buoyancy_force<<<grid, block>>>(u, T, boundary, dt, bouyancy, 0.001f, vmax, T_avg, pitch_skalar, pitch_vector, pitch_boundary, width, height);

    add_force<<<grid, block>>>(u, force, boundary, dt, pitch_vector, pitch_boundary, width, height);
    update_vector_boundary<<<grid, block>>>(u, boundary, pitch_vector, pitch_boundary, width, height);


    cudaTextureObject_t u_advect_tex = create_vector_texture(u, pitch_vector, width, height);
    advect_velocity<<<grid, block>>>(u, u_advect_tex, u2, boundary, dt, dx,  pitch_vector, pitch_boundary, width, height);
    cudaDestroyTextureObject(u_advect_tex);
    update_vector_boundary<<<grid, block>>>(u2, boundary, pitch_vector, pitch_boundary, width, height);
    std::swap(u, u2);

    
    // Checking convergence every iteration means a full-grid
    // vec_differences kernel plus a blocking cudaMemcpy device-to-host
    // right after it, on every one of up to N iterations: that stalls
    // the whole GPU pipeline until the copy lands, N times per step.
    // Checking only every CONVERGENCE_CHECK_INTERVAL iterations (and
    // always on the last one, so N is still respected) keeps the
    // early-exit behavior while cutting that sync count by roughly
    // CONVERGENCE_CHECK_INTERVAL times.
    const int CONVERGENCE_CHECK_INTERVAL = 4;

    int i;
    float a = vis * dt / (dx * dx);
    for (i = 0; i < N; i++) {
        vel_diffusion_implicit<<<grid, block>>>(u, u2, boundary, vis, dt, dx, pitch_vector, pitch_boundary, width, height);
        update_vector_boundary<<<grid, block>>>(u2, boundary, pitch_vector, pitch_boundary, width, height);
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
    update_vector_boundary<<<grid, block>>>(u, boundary, pitch_vector, pitch_boundary,width, height);

    
    float alpha = vis * dt / (dx * dx);
    for (int i = 0; i<N; i++) {
        skalar_diffusion_implicit<<<grid, block>>>(dye, dye2, boundary, alpha, pitch_skalar, pitch_boundary,width, height);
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


    // Temperature diffusion: heat spreads through the fluid the same
    // way dye does, reusing skalar_diffusion_implicit directly (it is
    // not actually dye-specific), insulated at ordinary solid
    // boundaries exactly like dye is. Before this existed at all, T was
    // never diffused or advected, just set once at scene load and left
    // frozen, so a "heat source" object only ever produced one static
    // ring of warm cells that could never spread. heat_source_boundary
    // marks the ring of fluid cells touching a designated heat-source
    // object (see add_boundary_adjacent_heat, and how
    // load_tum_logo_heat_source_scene in scene_registry.cu sets it up);
    // re-applying it after every diffusion iteration pins those cells
    // back to heat_source_value, so that object keeps acting as a
    // fixed-temperature source feeding new heat into the fluid every
    // step, instead of just holding whatever value diffusion left it
    // with.
    //
    // Guarded by simulate_temperature (see its own comment above):
    // skipped entirely for every scene that doesn't use it, since a
    // permanent 0 field can only ever diffuse and advect to 0 anyway.
    if (simulate_temperature) {
        float alpha_T = vis * dt / (dx * dx);
        for (int i = 0; i < N; i++) {
            skalar_diffusion_implicit<<<grid, block>>>(T, T2, boundary, alpha_T, pitch_skalar, pitch_boundary, width, height);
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

        // Temperature is also carried by the flow, not just diffused in
        // place: this is what actually lets a heat source's warmth rise
        // with the buoyant plume it drives, instead of just spreading
        // outward from the source symmetrically in every direction.
        // Reuses advect_skalar directly, exactly like dye's own advection
        // just above; u here is this step's final, divergence-free
        // velocity (already including this step's buoyancy force), so
        // temperature and dye end up carried by the identical flow.
        cudaTextureObject_t T_advect_tex = create_skalar_texture(T, pitch_skalar, width, height);
        advect_skalar<<<grid, block>>>(u, T, T_advect_tex, T2, boundary, dt, dx, pitch_skalar, pitch_vector, pitch_boundary, width, height);
        cudaDestroyTextureObject(T_advect_tex);
        std::swap(T, T2);
    }
}



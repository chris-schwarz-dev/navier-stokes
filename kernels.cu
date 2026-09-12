__global__ void advect_skalar(float2* u, float* dye_old, float* dye_new, char* boundary,  float dt, float dx, size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary, int width, int height) {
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

    int x0 = (int)xt;
    int y0 = (int)yt;
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    float sx = xt - x0;
    float sy = yt - y0;

    float Q11 = dye_old[y0 * pitch_f + x0];
    float Q21 = dye_old[y0 * pitch_f + x1];
    float Q12 = dye_old[y1 * pitch_f + x0];
    float Q22 = dye_old[y1 * pitch_f + x1];

    float interp =
        (1 - sx) * (1 - sy) * Q11 +
        sx       * (1 - sy) * Q21 +
        (1 - sx) * sy       * Q12 +
        sx       * sy       * Q22;

    dye_new[y * pitch_f + x] = interp;
}



__global__ void advect_velocity(float2* u_old, float2* u_new, char* boundary, float dt, float dx, size_t pitch_vector, size_t pitch_boundary, int width, int height){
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
        // the bilinear formula below extrapolates instead of
        // interpolating, corrupting velocity right at the edge.
        xt = fminf(fmaxf(xt, 0.0f), width - 1.001f);
        yt = fminf(fmaxf(yt, 0.0f), height - 1.001f);

        int x1 = (int)xt;
        int y1 = (int)yt;
        int x2 = x1 + 1;
        int y2 = y1 + 1;

        float tx = xt - x1;
        float ty = yt - y1;

        
        float2 Q11 = u_old[y1 * pitch_v + x1];
        float2 Q21 = u_old[y1 * pitch_v + x2];
        float2 Q12 = u_old[y2 * pitch_v + x1];
        float2 Q22 = u_old[y2 * pitch_v + x2];

        float2 interp;
        interp.x = (1 - tx) * (1 - ty) * Q11.x +
                   tx       * (1 - ty) * Q21.x +
                   (1 - tx) * ty       * Q12.x +
                   tx       * ty       * Q22.x;

        interp.y = (1 - tx) * (1 - ty) * Q11.y +
                   tx       * (1 - ty) * Q21.y +
                   (1 - tx) * ty       * Q12.y +
                   tx       * ty       * Q22.y;

        u_new[y * pitch_v + x] = interp;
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
__global__ void subtract_pressure_gradient(float2* u, const float* __restrict__ p, char* boundary, float dx, size_t pitch_scalar, size_t pitch_vector, size_t pitch_boundary, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x >= width || y >= height)
        return;
    if (*((char*)((char*)boundary + y * pitch_boundary) + x))
        return;

    size_t pitch_s = pitch_scalar / sizeof(float);
    size_t pitch_v = pitch_vector / sizeof(float2);

    int xp0 = max(x - 1, 0);
    int yp0 = max(y - 1, 0);
    int xp1 = min(x + 1, width - 1);
    int yp1 = min(y + 1, height - 1);

    float gx = (p[y * pitch_s + xp1] - p[y * pitch_s + xp0]) / 2 / dx;
    float gy = (p[yp1 * pitch_s + x] - p[yp0 * pitch_s + x]) / 2 / dx;

    float2 u_val = u[y * pitch_v + x];
    u[y * pitch_v + x] = make_float2(u_val.x - gx, u_val.y - gy);
}


__global__ void calc_divergence(float2* u, float* result, char* boundary, float dx, size_t pitch_skalar, size_t pitch_vector, size_t pitch_boundary, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1)
        return;
    
    size_t pitch_v = pitch_vector / sizeof(float2); 
    size_t pitch_s = pitch_skalar / sizeof(float);  

    if (*((char*)((char*)boundary + y * pitch_boundary) + x)){
        result[y * pitch_s + x] = 0.0f;
    }
    else{
    float2 uL = u[y * pitch_v + (x - 1)];
    float2 uR = u[y * pitch_v + (x + 1)];
    float2 uB = u[(y - 1) * pitch_v + x];
    float2 uT = u[(y + 1) * pitch_v + x];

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
// block shape actually used in this project (dim3 block(32, 32) by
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




__global__ void skalar_diffusion_implicit( float* dye_old, float* dye_new, const char* boundary, float alpha, size_t pitch, size_t pitch_boundary,int width, int height ) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 1 && x < width - 1 && y >= 1 && y < height - 1) {
        const char* row_b = (char*)((char*)boundary + y * pitch_boundary);
        const char* row_b_up = (char*)((char*)boundary + (y+1) * pitch_boundary);
        const char* row_b_down = (char*)((char*)boundary + (y-1) * pitch_boundary);

        float* row_new = (float*)((char*)dye_new + y * pitch);

        float* row_old  = (float*)((char*)dye_old + y * pitch);
        float* row_up  = (float*)((char*)dye_old + (y+1) * pitch);
        float* row_down  = (float*)((char*)dye_old + (y-1) * pitch);
        
        if (row_b[x] != 0) {
            row_new[x] = row_old[x];
            return;
        }

        float center = row_old[x];

        // No-flux (insulating) wall condition: a solid neighbor
        // reflects the center cell's own value back instead of
        // supplying its own stored value, which is always 0 since
        // dye never gets written into a wall cell. Without this, every
        // fluid cell touching a wall, the sphere, or the TUM logo
        // obstacle diffused toward that free 0 each step, silently
        // absorbing dye into solid boundaries instead of keeping it in
        // the fluid.
        float up     = row_b_up[x]   ? center : row_up[x];
        float down   = row_b_down[x] ? center : row_down[x];
        float left   = row_b[x - 1]  ? center : row_old[x - 1];
        float right  = row_b[x + 1]  ? center : row_old[x + 1];

        row_new[x] = (center + alpha * (left + right + up + down)) / (1.0f + 4.0f * alpha);
    }
}

__global__ void vel_diffusion_implicit(float2* u_old, float2* u_new, const char* boundary, float vis,float dt,float dx,size_t pitch_vec, size_t pitch_boundary, int width,int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    if (x >= 1 && x < width - 1 && y >= 1 && y < height - 1) {
        const char* row_b = (char*)((char*)boundary + y * pitch_boundary);
        if (row_b[x]) {
            float2* row_new = (float2*)((char*)u_new + y * pitch_vec);
            float2* row_old = (float2*)((char*)u_old + y * pitch_vec);
            row_new[x] = row_old[x];
            return;
        }

        float a = dt * vis / (dx * dx);
        float denom = 1.0f + 4.0f * a;
        size_t pitch_f2 = pitch_vec / sizeof(float2);

        float2 center = u_old[y * pitch_f2 + x];
        float2 up     = u_old[(y + 1) * pitch_f2 + x];
        float2 down   = u_old[(y - 1) * pitch_f2 + x];
        float2 left   = u_old[y * pitch_f2 + x - 1];
        float2 right  = u_old[y * pitch_f2 + x + 1];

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
__global__ void calc_pressure_rb(float* p, const float* divergence, float dx, size_t pitch_skalar, int width, int height, int color) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) return;
    if ((x + y) % 2 != color) return;

    size_t pitch_f = pitch_skalar / sizeof(float);

    float pL = p[y * pitch_f + (x - 1)];
    float pR = p[y * pitch_f + (x + 1)];
    float pT = p[(y + 1) * pitch_f + x];
    float pB = p[(y - 1) * pitch_f + x];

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

    cudaMemset(T_avg, 0, sizeof(float));

    compute_sum<<<grid, block, block.x * block.y * sizeof(float)>>>(T, T_avg, pitch_skalar, width, height);
    apply_buoyancy_force<<<grid, block>>>(u, T, boundary, dt, bouyancy, 0.001f, vmax, T_avg, pitch_skalar, pitch_vector, pitch_boundary, width, height);

    add_force<<<grid, block>>>(u, force, boundary, dt, pitch_vector, pitch_boundary, width, height);
    update_vector_boundary<<<grid, block>>>(u, boundary, pitch_vector, pitch_boundary, width, height);


    advect_velocity<<<grid, block>>>(u, u2, boundary, dt, dx,  pitch_vector, pitch_boundary, width, height);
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


    advect_skalar<<<grid, block>>>(u, dye, dye2, boundary, dt, dx, pitch_skalar, pitch_vector, pitch_boundary, width, height);
    // advect_skalar reads dye (the diffused result above) and writes the
    // advected result into dye2, without this swap the caller would be
    // left holding the pre-advection, diffusion-only frame every step,
    // and the actual advected result would be discarded as scratch on
    // the next call.
    std::swap(dye, dye2);


    // Temperature diffusion: heat now spreads through the fluid the
    // same way dye does, reusing skalar_diffusion_implicit directly (it
    // is not actually dye-specific), insulated at ordinary solid
    // boundaries exactly like dye is. Previously T was never diffused
    // or advected at all, just set once at scene load and left frozen,
    // so a "heat source" object only ever produced one static ring of
    // warm cells that could never spread. heat_source_boundary marks
    // the ring of fluid cells touching a designated heat-source object
    // (see add_boundary_adjacent_heat, and how load_tum_logo_heat_source_scene
    // in scene_registry.cu sets it up); re-applying it after every
    // diffusion iteration pins those cells back to heat_source_value,
    // so that object keeps acting as a fixed-temperature source feeding
    // new heat into the fluid every step, instead of just holding
    // whatever value diffusion left it with. Scenes without a heat
    // source pass an all-zero heat_source_boundary and
    // heat_source_value 0, which makes add_boundary_adjacent_heat a
    // complete no-op (see its own comment), so T just diffuses toward a
    // uniform 0 there, harmlessly.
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
    advect_skalar<<<grid, block>>>(u, T, T2, boundary, dt, dx, pitch_skalar, pitch_vector, pitch_boundary, width, height);
    std::swap(T, T2);
}



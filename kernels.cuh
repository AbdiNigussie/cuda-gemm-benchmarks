#pragma once
constexpr int X=32,Y=8;

template<bool AlongRows>
__global__ void direct(const float* a,const float* b,float* c,int m,int n,int k) {
    int u=blockIdx.x*X+threadIdx.x, v=blockIdx.y*Y+threadIdx.y;
    int i=AlongRows?u:v, j=AlongRows?v:u;
    if (i>=m || j>=n) return;
    float sum=0;
    for (int p=0;p<k;p++) sum=fmaf(load_input(a, i*k+p),load_input(b, p*n+j),sum);
    c[i*n+j]=sum;
}

__global__ void tiled(const float* a,const float* b,float* c,int m,int n,int k) {
    // A block computes eight rows of 32 columns. Each warp loads one
    // A row and four B rows per K step. No thread skips a barrier.
    __shared__ float as[Y][X], bs[X][X];
    int x=threadIdx.x, y=threadIdx.y;
    int i=blockIdx.y*Y+y, j=blockIdx.x*X+x;
    float sum=0;
    for (int start=0; start<k; start+=X) {
        as[y][x]=(i<m && start+x<k)?load_input(a, i*k+start+x):0.0f;
        #pragma unroll
        for (int r=y;r<X;r+=Y)
            bs[r][x]=(j<n && start+r<k)?load_input(b, (start+r)*n+j):0.0f;
        __syncthreads();
        #pragma unroll
        for (int p=0;p<X;p++) sum=fmaf(as[y][p],bs[p][x],sum);
        __syncthreads();
    }
    if (i<m && j<n) c[i*n+j]=sum;
}

// Register blocking: a B tile now serves sixteen output rows instead of eight.
__global__ void blocked(const float* a,const float* b,float* c,int m,int n,int k) {
    __shared__ float as[2*Y][X], bs[X][X];
    int x=threadIdx.x, y=threadIdx.y;
    int i=blockIdx.y*2*Y+y, j=blockIdx.x*X+x;
    float s0=0,s1=0;
    for (int start=0; start<k; start+=X) {
        as[y][x]=(i<m && start+x<k)?load_input(a,i*k+start+x):0.0f;
        as[y+Y][x]=(i+Y<m && start+x<k)?load_input(a,(i+Y)*k+start+x):0.0f;
        #pragma unroll
        for (int r=y;r<X;r+=Y)
            bs[r][x]=(j<n && start+r<k)?load_input(b,(start+r)*n+j):0.0f;
        __syncthreads();
        #pragma unroll
        for (int p=0;p<X;p++) {
            s0=fmaf(as[y][p],bs[p][x],s0);
            s1=fmaf(as[y+Y][p],bs[p][x],s1);
        }
        __syncthreads();
    }
    if (i<m && j<n) c[i*n+j]=s0;
    if (i+Y<m && j<n) c[(i+Y)*n+j]=s1;
}

// Row-major C[M,N] = A[M,K] B[K,N]. Compile with nvcc -O3 -std=c++17 ... -lcublas.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA(x) do { cudaError_t rc=(x); if(rc!=cudaSuccess) throw std::runtime_error( \
    std::string(#x)+": "+cudaGetErrorString(rc)); } while(0)
#define BLAS(x) do { cublasStatus_t rc=(x); if(rc!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error( \
    std::string(#x)+": "+std::to_string(int(rc))); } while(0)
using V=std::vector<float>;
__device__ __forceinline__ float load_input(const float* data,int index) { return data[index]; }
#include "kernels.cuh"

struct Buffer {
    float* p=nullptr;
    explicit Buffer(size_t length){ CUDA(cudaMalloc(&p,length*sizeof(float))); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer(){ if(p) cudaFree(p); }
};

std::vector<double> reference(const V& a, const V& b, int m,int n,int k) {
    std::vector<double> r(size_t(m)*n);
    for (int i=0;i<m;i++) for (int p=0;p<k;p++)
        for (int j=0;j<n;j++) r[i*n+j]+=double(a[i*k+p])*double(b[p*n+j]);
    return r;
}

void experiment(cublasHandle_t h,int m,int n,int k,bool exact) {
    V a(m*k), b(k*n), out(m*n);
    std::mt19937 gen(2027);
    auto randval=[&](){return exact? (int(gen()%17)-8)/8.f : (int(gen()%20001)-10000)/10000.f;};
    std::generate(a.begin(),a.end(),randval);
    std::generate(b.begin(),b.end(),randval);
    const auto ref=reference(a,b,m,n,k);
    Buffer A(a.size()),B(b.size()),C(out.size());
    CUDA(cudaMemcpy(A.p,a.data(),a.size()*sizeof(float),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(B.p,b.data(),b.size()*sizeof(float),cudaMemcpyHostToDevice));
    dim3 block(X,Y), rc((m+X-1)/X,(n+Y-1)/Y), cr((n+X-1)/X,(m+Y-1)/Y);
    const float one=1.f,zero=0.f;
    auto launch=[&](int which) {
        if (which==0) direct<true><<<rc,block>>>(A.p,B.p,C.p,m,n,k);
        if (which==1) direct<false><<<cr,block>>>(A.p,B.p,C.p,m,n,k);
        if (which==2) tiled<<<cr,block>>>(A.p,B.p,C.p,m,n,k);
        // BLAS expects column-major. Compute C^T = B^T A^T.
        if (which==3) BLAS(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&one,B.p,n,A.p,k,&zero,C.p,n));
        CUDA(cudaGetLastError());
    };
    const char* names[]={"strided","coalesced","tiled","cuBLAS_pedantic"};
    cudaEvent_t begin,end;
    CUDA(cudaEventCreate(&begin)); CUDA(cudaEventCreate(&end));
    double errors[4]={};
    std::vector<float> samples[4];
    for (int q=0;q<4;q++) {
        CUDA(cudaMemset(C.p,255,out.size()*sizeof(float))); // NaN catches missing tail writes
        launch(q);
        CUDA(cudaMemcpy(out.data(),C.p,out.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for (size_t t=0;t<out.size();t++) {
            double e=std::abs(out[t]-ref[t]);
            double threshold=exact?0.0:0.0002+0.00003*std::abs(ref[t]);
            if (!std::isfinite(out[t]) || e>threshold)
                throw std::runtime_error(std::string(names[q])+" numerical mismatch at "+std::to_string(t));
            errors[q]=std::max(errors[q],e);
        }
        for (int w=0;w<5;w++) launch(q);
    }
    CUDA(cudaDeviceSynchronize());
    // Rotate order to reduce ordering bias. Time batches on the default stream.
    constexpr int batch=10;
    for (int r=0;r<21;r++) for (int j=0;j<4;j++) {
        int q=(r+j)%4;
        CUDA(cudaEventRecord(begin));
        for (int i=0;i<batch;i++) launch(q);
        CUDA(cudaEventRecord(end)); CUDA(cudaEventSynchronize(end));
        float elapsed; CUDA(cudaEventElapsedTime(&elapsed,begin,end));
        samples[q].push_back(elapsed/batch);
    }
    for (int q=0;q<4;q++) {
        auto& v=samples[q]; std::sort(v.begin(),v.end());
        std::printf("%d,%d,%d,%s,%s,%.8g,%.8g,%.8g,%.8g,%.8g\n",m,n,k,exact?"dyadic":"decimal",
            names[q],v[2],v[10],v[18],(2.0*m*n*k)/(1e6*v[10]),errors[q]);
    }
    CUDA(cudaEventDestroy(begin)); CUDA(cudaEventDestroy(end));
}

int main() try {
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop,0));
    int driver=0,runtime=0;
    CUDA(cudaDriverGetVersion(&driver)); CUDA(cudaRuntimeGetVersion(&runtime));
    std::cerr<<prop.name<<" sm_"<<prop.major<<prop.minor<<" driver="<<driver<<" runtime="<<runtime<<"\n";
    cublasHandle_t h;
    BLAS(cublasCreate(&h)); BLAS(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));
    std::puts("M,N,K,inputs,kernel,p10_ms,median_ms,p90_ms,median_GFLOPs,max_abs_error");
    experiment(h,37,65,29,true);
    experiment(h,63,67,71,false);
    experiment(h,256,256,256,false);
    experiment(h,128,1024,256,false);
    experiment(h,512,512,512,false);
    experiment(h,1024,1024,1024,false);
    BLAS(cublasDestroy(h));
    return 0;
} catch (const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}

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
#include <fstream>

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

const char* names[]={"strided","coalesced","tiled","blocked","cuBLAS_pedantic"};
constexpr int variants=5;
std::ofstream raw;
void experiment(cublasHandle_t h,int m,int n,int k,bool exact,int only=-1,bool timing=true) {
    if(m<1 || n<1 || k<1 || m>4096 || n>4096 || k>4096) throw std::invalid_argument("shape");
    V a(m*k), b(k*n), out(m*n);
    std::mt19937 gen(2027);
    auto randval=[&](){return exact? (int(gen()%17)-8)/8.f : (int(gen()%20001)-10000)/10000.f;};
    std::generate(a.begin(),a.end(),randval);
    std::generate(b.begin(),b.end(),randval);
    const auto ref=reference(a,b,m,n,k);
    Buffer A(a.size()),B(b.size()),allocation(out.size()+64);
    float* C=allocation.p+32;
    CUDA(cudaMemcpy(A.p,a.data(),a.size()*sizeof(float),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(B.p,b.data(),b.size()*sizeof(float),cudaMemcpyHostToDevice));
    dim3 block(X,Y), rc((m+X-1)/X,(n+Y-1)/Y), cr((n+X-1)/X,(m+Y-1)/Y);
    const float one=1.f,zero=0.f;
    auto launch=[&](int which) {
        if (which==0) direct<true><<<rc,block>>>(A.p,B.p,C,m,n,k);
        if (which==1) direct<false><<<cr,block>>>(A.p,B.p,C,m,n,k);
        if (which==2) tiled<<<cr,block>>>(A.p,B.p,C,m,n,k);
        if (which==3) blocked<<<dim3(cr.x,(m+2*Y-1)/(2*Y)),block>>>(A.p,B.p,C,m,n,k);
        // BLAS expects column-major. Compute C^T = B^T A^T.
        if (which==4) BLAS(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&one,B.p,n,A.p,k,&zero,C,n));
        CUDA(cudaGetLastError());
    };
    double errors[variants]={};
    std::vector<float> samples[variants];
    for (int q=0;q<variants;q++) {
        if(only>=0 && only!=q) continue;
        CUDA(cudaMemset(allocation.p,255,(out.size()+64)*sizeof(float)));
        launch(q);
        CUDA(cudaMemcpy(out.data(),C,out.size()*sizeof(float),cudaMemcpyDeviceToHost));
        unsigned guards[64];
        CUDA(cudaMemcpy(guards,allocation.p,128,cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(guards+32,C+out.size(),128,cudaMemcpyDeviceToHost));
        for (auto x:guards) if (x!=0xffffffffu) throw std::runtime_error("output guard");
        for (size_t t=0;t<out.size();t++) {
            double e=std::abs(out[t]-ref[t]);
            double threshold=exact?0.0:0.0002+0.00003*std::abs(ref[t]);
            if (!std::isfinite(out[t]) || e>threshold)
                throw std::runtime_error(std::string(names[q])+" numerical mismatch at "+std::to_string(t));
            errors[q]=std::max(errors[q],e);
        }
    }
    if(!timing) return;
    cudaEvent_t begin,end;
    CUDA(cudaEventCreate(&begin)); CUDA(cudaEventCreate(&end));
    for(int q=0;q<variants;q++) for (int w=0;w<5;w++) launch(q);
    CUDA(cudaDeviceSynchronize());
    // Rotate order to reduce ordering bias. Time batches on the default stream.
    constexpr int batch=10;
    for (int r=0;r<25;r++) for (int j=0;j<variants;j++) {
        int q=(r+j)%variants;
        CUDA(cudaEventRecord(begin));
        for (int i=0;i<batch;i++) launch(q);
        CUDA(cudaEventRecord(end)); CUDA(cudaEventSynchronize(end));
        float elapsed; CUDA(cudaEventElapsedTime(&elapsed,begin,end));
        samples[q].push_back(elapsed/batch);
        raw<<m<<","<<n<<","<<k<<","<<names[q]<<","<<r<<","<<j<<","<<elapsed/batch<<"\n";
    }
    for (int q=0;q<variants;q++) {
        auto& v=samples[q]; std::sort(v.begin(),v.end());
        std::printf("%d,%d,%d,%s,%s,%.8g,%.8g,%.8g,%.8g,%.8g\n",m,n,k,exact?"dyadic":"decimal",
            names[q],v[2],v[12],v[22],(2.0*m*n*k)/(1e6*v[12]),errors[q]);
    }
    CUDA(cudaEventDestroy(begin)); CUDA(cudaEventDestroy(end));
}

int main(int argc,char** argv) try {
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop,0));
    int driver=0,runtime=0;
    CUDA(cudaDriverGetVersion(&driver)); CUDA(cudaRuntimeGetVersion(&runtime));
    std::cerr<<prop.name<<" sm_"<<prop.major<<prop.minor<<" driver="<<driver<<" runtime="<<runtime<<"\n";
    cublasHandle_t h;
    BLAS(cublasCreate(&h)); BLAS(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));
    int blas_version;
    BLAS(cublasGetVersion(h,&blas_version));
    std::cerr<<"cuBLAS="<<blas_version<<" math=pedantic seed=2027\n";
    if(argc==6 && std::string(argv[1])=="--profile"){
        int q=0;
        while(q<variants && std::string(argv[2])!=names[q]) ++q;
        if(q==variants) throw std::invalid_argument("kernel");
        experiment(h,std::stoi(argv[3]),std::stoi(argv[4]),std::stoi(argv[5]),false,q,false);
        BLAS(cublasDestroy(h));
        return 0;
    }
    if(argc==2 && std::string(argv[1])=="--small"){
        for(int q:{1,31,32,33}) experiment(h,q,q,q,true,-1,false);
        experiment(h,37,65,29,true,-1,false);
        experiment(h,17,35,71,false,-1,false);
        experiment(h,9,17,129,true,-1,false);
        experiment(h,1,33,65,true,-1,false);
        experiment(h,33,1,97,true,-1,false);
        std::puts("PASS 9 shapes x 5 implementations");
        BLAS(cublasDestroy(h));
        return 0;
    }
    if(argc!=1) throw std::invalid_argument("use --small or --profile kernel M N K");
    raw.exceptions(std::ios::badbit|std::ios::failbit);
    raw.open("results/samples.csv");
    raw.precision(9);
    raw<<"M,N,K,kernel,round,position,ms\n";
    std::puts("M,N,K,inputs,kernel,p10_ms,median_ms,p90_ms,median_GFLOPs,max_abs_error");
    experiment(h,37,65,29,true);
    experiment(h,63,67,71,false);
    experiment(h,256,256,256,false);
    experiment(h,128,1024,256,false);
    experiment(h,512,512,512,false);
    experiment(h,1024,1024,1024,false);
    raw.close();
    BLAS(cublasDestroy(h));
    return 0;
} catch (const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}

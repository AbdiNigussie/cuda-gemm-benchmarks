// Run the same kernel bodies on a CPU. One OpenMP team emulates one block at a time.
// This tests source arithmetic and indexing, not CUDA scheduling or device behavior.
#include <omp.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

struct Index {int x,y;};
thread_local Index threadIdx;
Index blockIdx;
const float* matrix_a;
int sizes[2];
constexpr int max_k=160;
int loads[256][2][max_k]; // recorded indices for each thread and operand
int count_load[256][2];

inline float load_input(const float* data, int index) {
    int b=(data!=matrix_a);
    int lane=threadIdx.y*32+threadIdx.x, slot=count_load[lane][b]++;
    if (index<0 || index>=sizes[b] || slot>=max_k) std::abort();
    loads[lane][b][slot]=index;
    return data[index];
}
#define __global__
#define __shared__ static
#define __syncthreads() _Pragma("omp barrier")
#include "kernels.cuh"

void execute(int m,int n,int k,int variant) {
    if (k<1 || k>max_k || m<1 || n<1) throw std::invalid_argument("shape");
    std::vector<float> a(m*k),b(k*n),guard(m*n+64,12345.f);
    float* c=guard.data()+32;
    std::fill(c,c+m*n,NAN);
    std::mt19937 rng(123);
    for (auto* data:{&a,&b}) for (auto& x:*data) x=(int(rng()%17)-8)/8.f;
    matrix_a=a.data(); sizes[0]=m*k; sizes[1]=k*n;
    int gx=variant==0?m:n, gy=variant==0?n:m;
    int height=variant==3?2*Y:Y;
    int requests=0,sectors=0;
    for (int y=0;y<(gy+height-1)/height;y++) for (int x=0;x<(gx+X-1)/X;x++) {
        blockIdx={x,y};
        #pragma omp parallel num_threads(256)
        {
            if (omp_get_num_threads()!=256) std::abort();
            int t=omp_get_thread_num();
            threadIdx={t%X,t/X};
            count_load[t][0]=count_load[t][1]=0;
            if (variant==0) direct<true>(a.data(),b.data(),c,m,n,k);
            if (variant==1) direct<false>(a.data(),b.data(),c,m,n,k);
            if (variant==2) tiled(a.data(),b.data(),c,m,n,k);
            if (variant==3) blocked(a.data(),b.data(),c,m,n,k);
        }
        // Tiled tails only mask a suffix of each lane's A loads and B loads.
        // Ordinal within an operand therefore identifies a source load for this test.
        for (int w=0;w<Y;w++) for (int input=0;input<2;input++)
            for (int q=0;q<max_k;q++) {
                std::set<int> touched;
                int instruction=-1;
                for (int lane=w*X;lane<(w+1)*X;lane++) {
                    if(q>=count_load[lane][input]) continue;
                    int idx=loads[lane][input][q];
                    // Derive load site from indices, independent of ordinal q.
                    int site=input?idx/n:idx%k;
                    if(variant>=2 && !input) site=(idx/k)*max_k+(idx%k)/X;
                    if(instruction!=-1 && instruction!=site)
                        throw std::runtime_error("predication regrouped lanes");
                    instruction=site;
                    touched.insert(idx/8);
                }
                if (touched.empty()) break;
                requests++; sectors+=int(touched.size());
            }
    }
    for (int i=0;i<m;i++) for (int j=0;j<n;j++) {
        double expected=0;
        for (int p=0;p<k;p++) expected+=double(a[i*k+p])*b[p*n+j];
        if (c[i*n+j]!=expected) throw std::runtime_error("CPU emulation mismatch");
    }
    for(int i=0;i<32;i++) if(guard[i]!=12345.f || c[m*n+i]!=12345.f)
        throw std::runtime_error("output canary");
    const char* names[]={"strided","coalesced","tiled","blocked"};
    std::cout<<names[variant]<<"_"<<m<<"x"<<n<<"x"<<k<<","<<requests<<","<<sectors<<","<<m*n<<"\n";
}
int main() {
    omp_set_dynamic(0);
    std::cout<<"case,requests,sectors,elements_checked\n";
    try {execute(1,1,161,0);return 1;} catch(const std::invalid_argument&) {}
    for (auto shape:std::vector<std::array<int,3>>{{32,32,32},{37,65,29},{64,64,64},
             {1,1,1},{31,31,31},{33,33,33},{1,33,65},{33,1,97},{9,17,129},{17,35,71},{3,5,160}})
        for (int variant=0;variant<4;variant++)
            execute(shape[0],shape[1],shape[2],variant);
}

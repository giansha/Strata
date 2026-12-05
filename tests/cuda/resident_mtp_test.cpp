#include "strata/kernels/nemo_moe.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

int main() {
    constexpr int rows = 4, n = 512, k = 22, exact = 4;
    std::vector<float> x(rows*n), bias(n), out(rows*k), expected(rows*k);
    std::vector<int32_t> ids(rows*k), reference(rows*k);
    std::vector<uint8_t> mask(n);
    for (int e=0;e<n;++e) { bias[e]=std::cos(e*.157f)*.15f; mask[e]=e%3!=1; }
    for (int t=0;t<rows;++t) for(int e=0;e<n;++e)
        x[t*n+e]=std::sin(e*.371f+t*.683f)*4.0f+e*.0001f;
    for (int t=0;t<rows;++t) {
        std::vector<int> order(n); std::iota(order.begin(), order.end(), 0);
        auto score=[&](int e){return 1.f/(1.f+std::exp(-x[t*n+e]));};
        std::sort(order.begin(),order.end(),[&](int a,int b){float aa=score(a)+bias[a],bb=score(b)+bias[b];return aa==bb?a<b:aa>bb;});
        std::vector<int> selected(order.begin(),order.begin()+exact);
        for(int e:order) if(mask[e] && std::find(selected.begin(),selected.end(),e)==selected.end()) selected.push_back(e);
        float sum=0; for(int j=0;j<k;++j) sum+=score(selected[j]);
        for(int j=0;j<k;++j){reference[t*k+j]=selected[j]; expected[t*k+j]=2.5f*score(selected[j])/sum;}
    }
    float *dx,*db,*dw; int32_t *di; uint8_t *dm;
    if(cudaMalloc(&dx,x.size()*4)!=cudaSuccess || cudaMalloc(&db,n*4)!=cudaSuccess ||
       cudaMalloc(&dw,out.size()*4)!=cudaSuccess || cudaMalloc(&di,ids.size()*4)!=cudaSuccess ||
       cudaMalloc(&dm,n)!=cudaSuccess) return 2;
    cudaMemcpy(dx,x.data(),x.size()*4,cudaMemcpyHostToDevice);
    cudaMemcpy(db,bias.data(),n*4,cudaMemcpyHostToDevice);
    cudaMemcpy(dm,mask.data(),n,cudaMemcpyHostToDevice);
    strata::kernels::nemo_router_resident(dx,db,dm,di,dw,rows,n,k,exact,2.5f,true,nullptr);
    if(cudaGetLastError()!=cudaSuccess || cudaDeviceSynchronize()!=cudaSuccess ||
       cudaMemcpy(ids.data(),di,ids.size()*4,cudaMemcpyDeviceToHost)!=cudaSuccess ||
       cudaMemcpy(out.data(),dw,out.size()*4,cudaMemcpyDeviceToHost)!=cudaSuccess) return 3;
    for(size_t i=0;i<ids.size();++i) if(ids[i]!=reference[i] || std::fabs(out[i]-expected[i])>1e-5f) {
        std::fprintf(stderr,"row %zu rank %zu: got %d %.8f expected %d %.8f\n",i/k,i%k,ids[i],out[i],reference[i],expected[i]); return 1;
    }
    std::printf("%d rows matched independent reference\n",rows);
    cudaFree(dx); cudaFree(db); cudaFree(dw); cudaFree(di); cudaFree(dm);
}

// Artificial Lemming Algorithm - CUDA version (one thread = one lemming)
// Compile: nvcc -O3 -arch=native ala_cuda.cu -o ala_cuda
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <curand_kernel.h>

#define PI 3.14159265358979323846
#define LB -100.0
#define UB 100.0
#define N 5000
#define D 20
#define TMAX 500
#define BS 256
#define CK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){fprintf(stderr,"CUDA error: %s\n",cudaGetErrorString(e));exit(1);}}while(0)
typedef curandStatePhilox4_32_10_t RS;

__device__ __forceinline__ double U(RS*s){return curand_uniform_double(s);}
__device__ __forceinline__ double sgn(RS*s){return U(s)<0.5?1.0:-1.0;}

__global__ void initK(RS*st,double*pos,double*fit,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return;
  RS r; curand_init(42ULL,i,0,&r); double s=0;
  for(int j=0;j<D;j++){double x=LB+(UB-LB)*U(&r);pos[i*D+j]=x;s+=x*x;}
  fit[i]=s; st[i]=r;
}

__global__ void stepK(RS*st,const double*pos,double*npos,double*nfit,const double*best,
                      int n,int t,double atanTerm,double sigma){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return;
  RS r=st[i];
  int a=min((int)(U(&r)*n),n-1), b=min((int)(U(&r)*n),n-1);
  const double*cur=pos+i*D,*ra=pos+a*D,*rb=pos+b*D; double*nx=npos+i*D;
  double E=atanTerm*log(1.0/fmax(U(&r),1e-15)); double p=U(&r);
  if(E>1.0){
    if(p<0.3){ double F=sgn(&r);
      for(int j=0;j<D;j++){double BM=curand_normal_double(&r),R=-1.0+2.0*U(&r);
        nx[j]=best[j]+F*BM*R*(best[j]-cur[j])+(1.0-R)*(cur[j]-ra[j]);}
    } else { double F=sgn(&r),L=U(&r)*(1.0+sin((double)t/2.0));
      for(int j=0;j<D;j++) nx[j]=cur[j]+F*L*(best[j]-rb[j]); }
  } else {
    if(p<0.5){ double rad=0; for(int j=0;j<D;j++){double d=best[j]-cur[j];rad+=d*d;}
      rad=sqrt(rad); double q=U(&r); double sp=rad*(sin(2*PI*q)+cos(2*PI*q));
      double F=sgn(&r),rf=U(&r);
      for(int j=0;j<D;j++) nx[j]=best[j]+F*sp*rf*cur[j];
    } else { double G=2.0*(1.0-(double)t/TMAX),F=sgn(&r);
      for(int j=0;j<D;j++){double u=sigma*curand_normal_double(&r),v=curand_normal_double(&r);
        double lv=0.01*u/pow(fabs(v)+1e-12,1.0/1.5);
        nx[j]=best[j]+F*G*lv*(best[j]-cur[j]);}
    }
  }
  double s=0; for(int j=0;j<D;j++){nx[j]=fmax(LB,fmin(UB,nx[j]));s+=nx[j]*nx[j];}
  nfit[i]=s; st[i]=r;
}

// single-block argmin reduction + global-best update (all on device)
__global__ void bestK(const double*fit,const double*pos,int n,double*bf,double*bp){
  __shared__ double sv[BS]; __shared__ int si[BS];
  int tid=threadIdx.x; double m=1e300; int mi=-1;
  for(int i=tid;i<n;i+=BS) if(fit[i]<m){m=fit[i];mi=i;}
  sv[tid]=m; si[tid]=mi; __syncthreads();
  for(int s=BS/2;s>0;s>>=1){ if(tid<s&&sv[tid+s]<sv[tid]){sv[tid]=sv[tid+s];si[tid]=si[tid+s];} __syncthreads(); }
  if(tid==0&&si[0]>=0&&sv[0]<*bf){*bf=sv[0];for(int j=0;j<D;j++)bp[j]=pos[si[0]*D+j];}
}

double levySigma(){double b=1.5;
  return pow(tgamma(1+b)*sin(PI*b/2)/(tgamma((1+b)/2)*b*pow(2.0,(b-1)/2)),1/b);}

int main(){
  int n=N; size_t pb=(size_t)n*D*sizeof(double);
  double *pos,*npos,*fit,*nfit,*bp,*bf; RS*st;
  CK(cudaMalloc(&pos,pb));CK(cudaMalloc(&npos,pb));CK(cudaMalloc(&fit,n*8));CK(cudaMalloc(&nfit,n*8));
  CK(cudaMalloc(&bp,D*8));CK(cudaMalloc(&bf,8));CK(cudaMalloc(&st,n*sizeof(RS)));
  double inf=1e100; CK(cudaMemcpy(bf,&inf,8,cudaMemcpyHostToDevice));
  int G=(n+BS-1)/BS; double sigma=levySigma();
  cudaDeviceProp pr; cudaGetDeviceProperties(&pr,0);
  printf("Starting CUDA Artificial Lemming Algorithm on %s\n",pr.name);
  initK<<<G,BS>>>(st,pos,fit,n); bestK<<<1,BS>>>(fit,pos,n,bf,bp); CK(cudaDeviceSynchronize());
  cudaEvent_t a,b; cudaEventCreate(&a);cudaEventCreate(&b); cudaEventRecord(a);
  for(int t=1;t<=TMAX;t++){
    double at=4.0*atan(1.0-(double)t/TMAX);
    stepK<<<G,BS>>>(st,pos,npos,nfit,bp,n,t,at,sigma);
    bestK<<<1,BS>>>(nfit,npos,n,bf,bp);
    double*tp=pos;pos=npos;npos=tp; double*tf=fit;fit=nfit;nfit=tf;
    if(t%50==0){double h;CK(cudaMemcpy(&h,bf,8,cudaMemcpyDeviceToHost));printf("Iteration: %d | Best Fitness: %e\n",t,h);}
  }
  cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b);
  double h,hp[D]; CK(cudaMemcpy(&h,bf,8,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hp,bp,D*8,cudaMemcpyDeviceToHost));
  printf("\n========== CUDA ALA RESULTS ==========\nBest Fitness: %e\nBest Position:\n",h);
  for(int j=0;j<D;j++)printf("%g ",hp[j]);
  printf("\nExecution Time: %.6f seconds\nTotal Iterations: %d\nPopulation Size: %d\nDimensions: %d\nBlock Size: %d\n",ms/1000.0,TMAX,n,D,BS);
  return 0;
}

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <time.h>
enum { N = 32768, M = 64 };
static double q[N*M], u[N*M], out[N][4];
static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static void kernel(void) {
    for (int i=0; i<N; ++i) {
        double mean=0, within=0, between=0;
        int valid=1;
        for(int j=i*M; j<(i+1)*M; ++j) {
            mean+=q[j];
            within+=u[j];
            valid &= u[j]>=0;
        }
        mean/=M;
        within/=M;
        for(int j=i*M; j<(i+1)*M; ++j) {
            double d=q[j]-mean;
            between+=d*d;
        }
        between/=(M-1);
        double total=within+(1.+1./M)*between;
        if(!valid || !isfinite(total) || within<=0) __builtin_trap();
        out[i][0]=mean;
        out[i][1]=within;
        out[i][2]=between;
        out[i][3]=total;
    }
}
int main(void) {
    for(int i=0;i<N*M;++i) {
        q[i]=((i*17+i/73)%1024)/256.;
        u[i]=((i*31+i/113)%512+1)/512.;
    }
    for(int i=0;i<12;++i) {
        double start=seconds();
        kernel();
        __asm__ volatile("" ::: "memory");
        double elapsed=seconds()-start;
        if(i>=3) printf("%.17g\n",elapsed);
    }
    for(int a=0;a<4;++a) {
        double sum=0;
        for(int i=0;i<N;++i) sum+=out[i][a];
        printf("%.17g\n",sum);
    }
}

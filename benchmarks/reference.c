// Identical rolling updates, centering interval, four-lane reductions and
// series partition as Rust. Both clocks include worker creation and join.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
enum { M = 16, W = 21, THREADS = 4 };
typedef double Row[M];
typedef double Result[4];
struct job { const Row *x; Result *out; int n, count; };
static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static double reduce(double s[4]) {
    return ((s[0]+s[1])+s[2])+s[3];
}
static void *compute(void *arg) {
    const struct job *job=arg;
    const int n=job->n;
    Result *restrict out=job->out;
    const double inv=1./W, scale=inv/(W-1);
    for(int s=0;s<job->count;s++) {
        for(int b=0;b<=n-W;b+=256) {
            const Row *restrict rows=job->x+s*n+b;
            double sum[M]={0}, sq[M]={0};
            for(int i=0;i<W-1;i++) {
                for(int j=0;j<M;j++) {
                    double v=rows[i][j]-rows[0][j];
                    sum[j]+=v;
                    sq[j]+=v*v;
                }
            }
            for(int i=0;i<256 && i+b<=n-W;i++) {
                double q[M], variances[M], a[4]={0}, u[4]={0}, d[4]={0};
                for(int j=0;j<M;j++) {
                    double v=rows[i+W-1][j]-rows[0][j], old=rows[i][j]-rows[0][j];
                    double t=sum[j]+v, z=sq[j]+v*v, avg=t*inv;
                    sum[j]=t-old;
                    sq[j]=z-old*old;
                    q[j]=rows[0][j]+avg;
                    variances[j]=(z-t*avg)*scale;
                }
                for(int j=0;j<M;j++) {
                    double var=variances[j];
                    a[j%4]+=q[j];
                    u[j%4]+=var>=0 ? var : NAN;
                }
                double mean=reduce(a)/M, within=reduce(u)/M;
                for(int j=0;j<M;j++) {
                    double diff=q[j]-mean;
                    d[j%4]+=diff*diff;
                }
                double between=reduce(d)/(M-1), total=within+(1.+1./M)*between;
                if(!isfinite(total)||!(within>0)) abort();
                (*out)[0]=mean; (*out)[1]=within; (*out)[2]=between; (*out)[3]=total;
                out++;
            }
        }
    }
    return NULL;
}
int main(int argc,char **argv) {
    if(argc!=6) return 2;
    int n=atoi(argv[1]), series=atoi(argv[2]);
    int workers=atoi(argv[5]);
    if(workers<1 || workers>THREADS || n<W || series<1) return 2;
    size_t len=(size_t)n*series, count=(size_t)(n-W+1)*series;
    Row *x=malloc(len*sizeof(Row));
    Result *y=calloc(count,sizeof(Result));
    FILE *f=fopen(argv[3],"rb");
    if(!x||!y||!f||fread(x,sizeof(Row),len,f)!=len) return 2;
    fclose(f);
    for(int i=0;i<12;i++) {
        double start=seconds();
        pthread_t threads[THREADS];
        struct job jobs[THREADS];
        int batch=(series+workers-1)/workers, k=0;
        for(int s=batch;s<series;s+=batch) {
            jobs[k]=(struct job){x+s*n,y+s*(n-W+1),n,series-s<batch?series-s:batch};
            if(pthread_create(&threads[k],NULL,compute,&jobs[k])) abort();
            k++;
        }
        jobs[k]=(struct job){x,y,n,batch};
        compute(&jobs[k]);
        while(k) if(pthread_join(threads[--k],NULL)) abort();
        double elapsed=seconds()-start;
        if(i>=3) printf("%.17g\n",elapsed*1000);
    }
    f=fopen(argv[4],"wb");
    if(!f||fwrite(y,sizeof(Result),count,f)!=count||fclose(f)) return 2;
    free(y); free(x);
}

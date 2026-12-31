#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9*t.tv_nsec;
}

#include <pthread.h>

typedef struct {
    double *x, *y, scale, sums[2][5], (*fit)[4], variance;
    size_t n, counts[2];
    int invalid;
} Chunk;

static void *moments(void *data) {
    Chunk *p=data;
    double *x=p->x, *y=p->y, scale=p->scale;
    for (size_t i=0;i<p->n;i++) {
        double u=x[i]*scale, w=1-fabs(u);
        if (!isfinite(u) || !isfinite(y[i])) {p->invalid=1; return NULL;}
        if (w<=0) continue;
        int j=x[i]>=0;
        p->counts[j]++;
        double *s=p->sums[j];
        s[0]+=w; s[1]+=w*u; s[2]+=w*u*u; s[3]+=w*y[i]; s[4]+=w*u*y[i];
    }
    return NULL;
}

static void *sandwich(void *data) {
    Chunk *p=data;
    double *x=p->x, *y=p->y, scale=p->scale;
    double ss[4]={0};
    for (size_t i=0;i<p->n;i++) {
        double u=x[i]*scale,w=fmax(0,1-fabs(u));
        double *f=p->fit[x[i]>=0];
        double psi=(y[i]-f[0]-f[1]*u)*w*(f[2]+f[3]*u);
        ss[i%4]+=psi*psi;
    }
    p->variance=ss[0]+ss[1]+ss[2]+ss[3];
    return NULL;
}

static void run(Chunk *p, size_t workers, void *(*func)(void*)) {
    pthread_t jobs[4];
    for (size_t i=1;i<workers;i++)
        if (pthread_create(&jobs[i],NULL,func,&p[i])) exit(1);
    func(p);
    for (size_t i=1;i<workers;i++) pthread_join(jobs[i],NULL);
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    FILE *fp = fopen(argv[1], "r");
    char line[256];
    if (!fp || !fgets(line, sizeof line, fp)) return 1;
    size_t cap=4096, n=0;
    double *x=malloc(cap*sizeof(double)), *y=malloc(cap*sizeof(double));
    while (fgets(line, sizeof line, fp)) {
        if (n==cap) {
            cap*=2;
            x=realloc(x, cap*sizeof(double));
            y=realloc(y, cap*sizeof(double));
        }
        if (!x || !y) return 1;
        char *end;
        x[n]=strtod(line,&end);
        if (*end!=',') return 1;
        y[n++]=strtod(end+1,NULL);
    }
    fclose(fp);
    double h=strtod(argv[2],NULL);
    double start=now();
    if (!(h>0) || !isfinite(h)) return 1;
    double scale=1/h, sums[2][5]={{0}}, fit[2][4];
    size_t counts[2]={0};
    size_t workers=n>=131072 ? 4 : 1, block=(n+workers-1)/workers;
    Chunk parts[4]={0};
    for (size_t i=0;i<workers;i++) {
        size_t offset=i*block, len=n-offset;
        parts[i]=(Chunk){.x=x+offset,.y=y+offset,.scale=scale,.fit=fit,.n=len<block?len:block};
    }
    run(parts,workers,moments);
    for (size_t i=0;i<workers;i++) {
        if (parts[i].invalid) return 1;
        for (int j=0;j<2;j++) {
            counts[j]+=parts[i].counts[j];
            for (int k=0;k<5;k++) sums[j][k]+=parts[i].sums[j][k];
        }
    }
    for (int j=0;j<2;j++) {
        double *s=sums[j], *f=fit[j];
        double a=s[0],b=s[1],c=s[2],d=s[3],e=s[4],det=a*c-b*b;
        if (counts[j]<=2 || det<=64*DBL_EPSILON*a*c) return 1;
        f[0]=(c*d-b*e)/det; f[1]=(a*e-b*d)/det; f[2]=c/det; f[3]=-b/det;
    }
    run(parts,workers,sandwich);
    double variance=0;
    for (size_t i=0;i<workers;i++) variance+=parts[i].variance;
    double tau=fit[1][0]-fit[0][0], se=sqrt(variance);
    if (!isfinite(tau) || !isfinite(se)) return 1;
    double ms=(now()-start)*1000;
    printf("%.17g %.17g %.17g %zu\n",ms,tau,se,counts[0]+counts[1]);
    free(x); free(y);
    return 0;
}

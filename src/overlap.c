/* Exact 64-gram overlap audit. Candidate index uses a 32-token anchor every
   32 tokens in validation. Each 64-gram contains such an anchor. All matches
   are verified token by token, including boundary checks. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
#define K 32
#define P 1000003ULL
static inline uint64_t hash32(const uint16_t* s){
    uint64_t h=0;
    for (int i=0;i<K;i++) h=h*P+s[i]+1;
    return h;
}
static inline uint32_t slot(uint64_t h,uint32_t mask){
    return ((h^(h>>32))*11400714819323198485ULL >> 32)&mask;
}
API int audit(const uint16_t* train,int n,const uint16_t* val,int m,
              uint8_t* vmark,uint8_t* tmark,int* longest){
    if(n<64 || m<64 || n>1500000000 || m>100000000) return -1;
    uint32_t size=1;
    while(size<(uint32_t)m/K*4) size*=2;
    uint32_t *head=(uint32_t*)calloc(size,sizeof(uint32_t));
    uint32_t *next=(uint32_t*)calloc(m/K+2,sizeof(uint32_t));
    if(!head||!next){ free(head); free(next); return -2; }
    for(int j=0;j+K<=m;j+=K){
        int ok=1;
        for(int k=0;k<K;k++) if(val[j+k]==256) {ok=0; break;}
        if(!ok) continue;
        uint32_t h=slot(hash32(val+j),size-1);
        int id=1+j/K;
        next[id]=head[h];
        head[h]=id;
    }
    uint64_t h=hash32(train),power=1;
    for(int k=1;k<K;k++) power*=P;
    int max=0;
    for(int i=0;i+K<=n;i++){
        if(i) h=(h-power*(train[i-1]+1))*P+train[i+K-1]+1;
        for(uint32_t id=head[slot(h,size-1)];id;id=next[id]){
            int j=(id-1)*K;
            if(memcmp(train+i,val+j,K*sizeof(uint16_t))) continue;
            int a=0,b=K;
            while(i+a>0 && j+a>0 && train[i+a-1]==val[j+a-1] && val[j+a-1]!=256) a--;
            while(i+b<n && j+b<m && train[i+b]==val[j+b] && val[j+b]!=256) b++;
            if(b-a>=64){
                if(b-a>max) max=b-a;
                memset(vmark+j+a,1,b-a);
                memset(tmark+i+a,1,b-a);
            }
        }
    }
    *longest=max;
    free(head);free(next);
    return 0;
}

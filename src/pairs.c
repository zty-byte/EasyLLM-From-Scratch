/* Count P(next | previous) over the training split only, with a bounded
   workspace. Input chunks overlap by exactly one context token. */
#include <stdint.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
API int add_pairs(const uint16_t* x,int n,uint32_t* out,int first,int rows,int vocab){
    if(n<2 || first<0 || first+rows>vocab || vocab>10000) return -1;
    for(int i=0;i<n-1;i++){
        unsigned int r=(unsigned int)x[i]-first;
        if (r<(unsigned int)rows) {
            if (x[i+1]>=vocab) return -2;
            out[r*vocab+x[i+1]]++;
        }
    }
    return 0;
}

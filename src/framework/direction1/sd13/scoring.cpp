// One indexed tree. Row r = 10 * prefix + rank_index.
// Input arrays are checked by scoring.py, predictors are read only.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <queue>
#include <random>
#include <vector>
using namespace std;
struct Data {
    int d;
    const float *x, *emb;
    const int *ids;
    bool mask;
    float get(int i,int f) const {
        if(f<d) return x[(size_t)(i/10)*d+f];
        if(f==d) return i%10;
        if(f==d+1) return x[(size_t)(i/10)*d+1+i%10];
        return mask && i%10 ? 0.f : emb[ids[i]*32+f-d-2];
    }
};
struct Choice {
    int node,a,b,depth,f=-1;
    float cut=0;
    double gain=0;
    bool operator<(const Choice &other) const {return gain<other.gain;}
};
// Nodes store feature (-1 leaf), cut, left child (right follows), probability, gain.
extern "C" int build(int n,int d,const float *x,const float *emb,const int *ids,int mask,
                     const unsigned char *hit,unsigned seed,int leaves,int balanced,double *nodes){
    Data data{d,x,emb,ids,bool(mask)};
    mt19937 gen(seed);
    vector<int> rows(10*n);
    for(int i=0;i<n;i++){
        int j=gen()%n;
        for(int k=0;k<10;k++) rows[10*i+k]=10*j+k;
    }
    priority_queue<Choice> q;
    int deepest=0;
    auto find_split=[&](int node,int a,int b,int depth){
        deepest=max(deepest,depth);
        int N=b-a, H=0;
        for(int r=a;r<b;r++) H+=hit[rows[r]];
        nodes[5*node]=-1;
        nodes[5*node+3]=double(H)/N;
        if(H==0||H==N||depth==20) return;
        Choice best{node,a,b,depth};
        vector<int> cols={d,d+1};
        for(int i=0;i<=10;i++) cols.push_back(i);
        auto sample=[&](int start,int len,int count){
            for(int i=0;i<min(len,count);){
                int f=start+gen()%len;
                if(find(cols.begin(),cols.end(),f)==cols.end()){
                    cols.push_back(f);
                    i++;
                }
            }
        };
        sample(11,96,4);
        sample(d+2,32,balanced ? 8 : 4);
        sample(107,d-107,balanced ? 4 : 8);
        for(int f:cols){
            float cuts[15];
            int m=0;
            if(f==d){
                for(int i=0;i<9;i++) cuts[m++]=i;
            } else {
                for(int i=0;i<15;i++) cuts[m++]=data.get(rows[a+gen()%N],f);
                sort(cuts,cuts+m);
                m=unique(cuts,cuts+m)-cuts;
            }
            int count[16]={}, pos[16]={};
            for(int r=a;r<b;r++){
                int i=rows[r];
                float value=data.get(i,f);
                int z=lower_bound(cuts,cuts+m,value)-cuts;
                count[z]++;
                pos[z]+=hit[i];
            }
            int L=0,C=0;
            for(int j=0;j<m;j++){
                L+=count[j]; C+=pos[j];
                if(!L||L==N) continue;
                double t=double(C)*N-double(H)*L;
                double gain=2*t*t/(double(N)*L*(N-L));
                if(gain>best.gain){
                    best.f=f; best.gain=gain; best.cut=cuts[j];
                }
            }
        }
        if(best.f>=0) q.push(best);
    };
    find_split(0,0,n*10,0);
    for(int i=1;i<leaves&&!q.empty();i++){
        Choice s=q.top(); q.pop();
        int mid=partition(rows.begin()+s.a,rows.begin()+s.b,
                          [&](int r){return data.get(r,s.f)<=s.cut;})-rows.begin();
        double *node=nodes+5*s.node;
        node[0]=s.f; node[1]=s.cut; node[2]=2*i-1; node[4]=s.gain;
        find_split(2*i-1,s.a,mid,s.depth+1);
        find_split(2*i,mid,s.b,s.depth+1);
    }
    return deepest;
}
extern "C" void predict(int n,int d,const float *x,const float *emb,const int *ids,int mask,
                        const double *nodes,float *out){
    Data data{d,x,emb,ids,bool(mask)};
    for(int i=0;i<n*10;i++){
        auto p=nodes;
        while(p[0]>=0) p=nodes+5*(int(p[2])+(data.get(i,p[0])>p[1]));
        out[i]=p[3];
    }
}

// SD1. One histogram per active worker, never a vocabulary axis per node.
// Input coordinates are finite float32. Training examples may repeat under RF bootstrap.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <random>
#include <vector>

namespace {
constexpr int V = 49152;
using namespace std;
struct Split {
    double gain = 0;
    int node, lo, hi, depth, col = -1;
    double cut = 0;
    bool operator<(const Split &o) const {
        return gain != o.gain ? gain < o.gain : node > o.node;
    }
};
struct Example {float value; int y;};
struct Builder {
    const float *X;
    const int *y;
    int d, kind;
    mt19937 gen;
    vector<int> rows, columns, left, right;
    vector<Example> e;
    Builder(const float *X,const int *y,int n,int d,int kind,unsigned seed):
        X(X),y(y),d(d),kind(kind),gen(seed),rows(n),columns(d),left(V),right(V),e(n) {
        iota(columns.begin(),columns.end(),0);
        if(kind==1) for(int &i: rows) i=uniform_int_distribution<int>(0,n-1)(gen);
        else iota(rows.begin(),rows.end(),0);
    }
    float value(int i,int j) const { return X[size_t(i)*d+j]; }

    Split best(int node,int lo,int hi,int depth) {
        Split s{0,node,lo,hi,depth};
        const int n=hi-lo;
        if(n<2) return s;
        int64_t sq=0;
        for(int i=lo;i<hi;i++) sq+=2 * (right[y[rows[i]]]++) + 1;
        for(int i=lo;i<hi;i++) right[y[rows[i]]]=0;
        if(sq==int64_t(n)*n) return s;
        double parent=double(sq)/n;
        int limit=min(d,kind==0 ? 16:8);
        bool varying=false;
        for(int a=0;a<d && (a<limit || !varying);a++) {
            swap(columns[a],columns[uniform_int_distribution<int>(a,d-1)(gen)]);
            int j=columns[a];
            float low=value(rows[lo],j), high=low;
            for(int i=0;i<n;i++) {
                int r=rows[lo+i];
                float v=value(r,j);
                low=min(low,v); high=max(high,v);
                e[i]={v,y[r]};
            }
            if(low==high) continue;
            varying=true;
            int64_t l=0,r=sq;
            for(int i=0;i<n;i++) ++right[e[i].y];
            auto move_one=[&](int c){
                l+=2 * (left[c]++) + 1;
                r-=2 * (right[c]--) - 1;
            };
            auto consider=[&](int k,double cut){
                double g=double(l)/k+double(r)/(n-k)-parent;
                if(g>s.gain || (g==s.gain && j<s.col)){
                    s.gain=g; s.col=j; s.cut=cut;
                }
            };
            if(kind==2){
                double cut=uniform_real_distribution<double>(low,high)(gen);
                if(cut>=high) cut=low;
                int k=0;
                for(int i=0;i<n;i++) if(e[i].value<=cut){move_one(e[i].y); ++k;}
                consider(k,cut);
            } else {
                sort(e.begin(),e.begin()+n,[](Example a,Example b){return a.value<b.value;});
                for(int i=0;i+1<n;i++){
                    move_one(e[i].y);
                    if(e[i].value<e[i+1].value)
                        consider(i+1,(double(e[i].value)+e[i+1].value)*0.5);
                }
            }
            for(int i=0;i<n;i++) left[e[i].y]=right[e[i].y]=0;
        }
        return s;
    }
};
}

// Nodes store column (-1 at leaf), left child, histogram start, end, depth, sample count.
// Each split allocates sibling nodes consecutively, with right = left + 1.
extern "C" int grow(const float *X,const int *y,int n,int d,int kind,int cap,unsigned seed,
                    int *nodes,double *cuts,int *hist) {
    try {
        Builder b(X,y,n,d,kind,seed);
        std::priority_queue<Split> q;
        int size=1, used=0;
        auto add=[&](int id,int l,int h,int depth){
            int *row=nodes+6*id;
            row[0]=-1; row[4]=depth; row[5]=h-l;
            q.push(size<2*cap-1 ? b.best(id,l,h,depth):Split{0,id,l,h,depth});
        };
        add(0,0,n,0);
        while(!q.empty()){
            Split s=q.top(); q.pop();
            int *row=nodes+6*s.node;
            if(size<2*cap-1 && s.col>=0){
                int m=std::partition(b.rows.begin()+s.lo,b.rows.begin()+s.hi,
                    [&](int r){return b.value(r,s.col)<=s.cut;})-b.rows.begin();
                row[0]=s.col; row[1]=size; cuts[s.node]=s.cut;
                size+=2;
                add(size-2,s.lo,m,s.depth+1);
                add(size-1,m,s.hi,s.depth+1);
            } else {
                row[2]=used;
                for(int i=s.lo;i<s.hi;i++){
                    int c=y[b.rows[i]];
                    if(!b.left[c]++) hist[2*used++]=c;
                }
                row[3]=used;
                for(int k=row[2];k<used;k++){
                    int c=hist[2*k];
                    hist[2*k+1]=b.left[c]; b.left[c]=0;
                }
            }
        }
        return size;
    } catch (...) {return -1;}
}

// Exact sparse traversal. Only a single vocabulary scratch buffer per worker.
extern "C" int rank5(const float *X,int n,int d,int count,const int **nodes,
                     const double **cuts,const int **hist,int *out) {
    try {
        std::vector<double> score(V);
        std::vector<int> touched;
        for(int i=0;i<n;i++){
            for(int t=0;t<count;t++){
                int id=0;
                const int *p=nodes[t];
                while(p[0]>=0){
                    id=p[1]+(X[size_t(i)*d+p[0]]>cuts[t][id]);
                    p=nodes[t]+6*id;
                }
                for(int k=p[2];k<p[3];k++){
                    int c=hist[t][2*k];
                    if(score[c]==0) touched.push_back(c);
                    score[c]+=double(hist[t][2*k+1])/p[5];
                }
            }
            for(int j=0;touched.size()<5;j++) if(!score[j]) touched.push_back(j);
            std::partial_sort(touched.begin(),touched.begin()+5,touched.end(),[&](int a,int b){
                return score[a]!=score[b] ? score[a]>score[b] : a<b;
            });
            std::copy_n(touched.begin(),5,out+5*i);
            for(int c:touched) score[c]=0;
            touched.clear();
        }
        return 0;
    } catch (...) {return -1;}
}

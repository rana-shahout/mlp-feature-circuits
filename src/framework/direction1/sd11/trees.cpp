// SD1.1 indexed histories. Each split samples separately from h/z, b and token lags.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <random>
#include <vector>

namespace {
constexpr int V=49152;
using namespace std;
struct View {
    const float *features, *b;
    const int *idx, *x;
    int d, L, ids, bd;
    int bstart() const { return L*d; }
    int xstart() const { return bstart()+bd; }
    int group(int j) const {
        if(j>=xstart()) return L+1+j-xstart();
        return j>=bstart()?L:j/d;
    }
    float at(int i,int j) const {
        if(j>=xstart()) return x[size_t(i)*ids+j-xstart()];
        if(j>=bstart()) return b[size_t(i)*bd+j-bstart()];
        return features[size_t(idx[size_t(i)*L+j/d])*d+j%d];
    }
    bool goes_left(int i, int j,double cut,const int *a, const int *end) const {
        float val=at(i,j);
        if(j<xstart()) return val<=cut;
        return cut<0 ? binary_search(a,end,int(val)) : val==cut;
    }
};
struct Split {
    double gain = 0;
    int node,lo,hi,depth,col=-1;
    double cut=0;
    vector<int> members;
    bool operator<(const Split &o) const {
        return gain!=o.gain ? gain<o.gain : node>o.node;
    }
};
struct Example {float value; int y;};
struct Builder {
    View v;
    const int *y;
    int kind,quota,minleaf,all_ids,membership;
    int64_t *proposed;
    mt19937 gen;
    vector<int> rows,left,right;
    vector<Example> e;
    Builder(View v,const int *y,int n,int kind,unsigned seed,const int *config,int64_t *proposed):
        v(v),y(y),kind(kind),quota(config[0]),minleaf(config[1]),all_ids(config[2]),
        membership(config[3]),proposed(proposed),gen(seed),rows(n),left(V),right(V),e(n) {
        if(kind==1) for(int &i:rows) i=uniform_int_distribution<int>(0,n-1)(gen);
        else iota(rows.begin(),rows.end(),0);
    }
    Split best(int node,int lo,int hi,int depth) {
        Split s{0,node,lo,hi,depth};
        const int n=hi-lo;
        if(n<2*minleaf) return s;
        int64_t sq=0;
        int mode=y[rows[lo]];
        for(int i=lo;i<hi;i++) {
            int c=y[rows[i]];
            sq+=2*right[c]++ + 1;
            if(right[c]>right[mode]||(right[c]==right[mode] && c<mode)) mode=c;
        }
        for(int i=lo;i<hi;i++) right[y[rows[i]]]=0;
        if(sq==int64_t(n)*n) return s;
        double parent=double(sq)/n;
        vector<int> cols;
        auto draw=[&](int start,int dim,int num){
            int first=cols.size();
            while(int(cols.size())-first<min(num,dim)){
                int j=start+uniform_int_distribution<int>(0,dim-1)(gen);
                if(find(cols.begin()+first,cols.end(),j)==cols.end()) cols.push_back(j);
            }
        };
        draw(0,v.bstart(),quota);
        draw(v.bstart(),v.bd,quota);
        draw(v.xstart(),v.ids,all_ids?v.ids:1);
        for(int j:cols) {
            proposed[v.group(j)]++;
            float low=v.at(rows[lo],j), high=low;
            for(int i=0;i<n;i++){
                int row=rows[lo+i]; float val=v.at(row,j);
                low=min(low,val); high=max(high,val);
                e[i]={val,y[row]};
            }
            if(low==high) continue;
            int64_t l=0,r=sq;
            for(int i=0;i<n;i++) ++right[e[i].y];
            auto move_one=[&](int c){
                l+=2*left[c]++ + 1;
                r-=2*right[c]-- - 1;
            };
            auto consider=[&](int k,double cut){
                if(k<minleaf || n-k<minleaf) return;
                double g=double(l)/k+double(r)/(n-k)-parent;
                if(g>s.gain || (g==s.gain && j<s.col)){
                    s.gain=g; s.col=j; s.cut=cut; s.members.clear();
                }
            };
            if(j>=v.xstart()){
                // Sorting gathers equal tokens. Every singleton-vs-rest test is independent.
                sort(e.begin(),e.begin()+n,[](Example a,Example b){return a.value<b.value;});
                struct Bin {int start,end,id; double p;};
                vector<Bin> bins;
                for(int k=0,m;k<n;k=m){
                    m=k;
                    do {move_one(e[m++].y);} while(m<n && e[k].value==e[m].value);
                    consider(m-k,e[k].value);
                    if(membership) bins.push_back({k,m,int(e[k].value),double(left[mode])/(m-k)});
                    for(int t=k;t<m;t++){
                        int c=e[t].y; --left[c]; ++right[c];
                    }
                    l=0; r=sq;
                }
                if(membership){
                    // Also test partitions by node-modal label frequency. Store the lower mass side.
                    sort(bins.begin(),bins.end(),[](Bin a,Bin b){return a.p==b.p?a.id<b.id:a.p<b.p;});
                    int k=0;
                    for(int t=0;t+1<int(bins.size());t++){
                        auto a=bins[t];
                        for(int u=a.start;u<a.end;u++) move_one(e[u].y);
                        k+=a.end-a.start;
                        if(a.p!=bins[t+1].p) consider(k,-(t+1));
                    }
                    if(s.col==j && s.cut<0){
                        int t=int(-s.cut),mass=0;
                        for(int u=0;u<t;u++) mass+=bins[u].end-bins[u].start;
                        for(int u=0;u<int(bins.size());u++)
                            if((u<t)==(mass<=n/2)) s.members.push_back(bins[u].id);
                        sort(s.members.begin(),s.members.end());
                        s.cut=-1;
                    }
                }
            } else if(kind==2){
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

extern "C" int grow(const View *view,const int *y,int n,int kind,int cap,unsigned seed,
                    int *nodes,double *cuts,int *hist,int *members,int capacity,
                    const int *config,int64_t *proposed) {
    try {
        Builder b(*view,y,n,kind,seed,config,proposed);
        int entries=0;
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
                if(entries+int(s.members.size())>capacity) return -1;
                row[2]=entries;
                for(int c:s.members) members[entries++]=c;
                row[3]=entries;
                int m=std::partition(b.rows.begin()+s.lo,b.rows.begin()+s.hi,
                    [&](int r){return view->goes_left(r,s.col,s.cut,members+row[2],members+row[3]);})-b.rows.begin();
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
extern "C" int rank5(const View *view,int start,int n,int count,const int **nodes,
                     const double **cuts,const int **hist,const int **members,int *out,int64_t *used) {
    try {
        std::vector<double> score(V);
        std::vector<int> touched;
        for(int i=0;i<n;i++){
            for(int t=0;t<count;t++){
                int id=0;
                const int *p=nodes[t];
                while(p[0]>=0){
                    used[view->group(p[0])]++;
                    id=p[1]+!view->goes_left(start+i,p[0],cuts[t][id],members[t]+p[2],members[t]+p[3]);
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

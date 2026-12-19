// Exact unweighted Gini splits. Counts are integer masses, including repeated rows.
// Presort by coordinate once, then stable-partition all columns for each split.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <queue>
#include <tuple>
#include <vector>

using namespace std;
struct Entry {float x; int id;};
struct Node {
    int lo, hi, depth;
    int feature = 0;
    float threshold = 0;
    int left, right, token;
};
static uint32_t key(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u & 0x80000000u ? ~u : u ^ 0x80000000u;
}
static void radix(Entry *a, Entry *tmp, int n) {
    for (int shift = 0; shift < 32; shift += 8) {
        int counts[256] = {};
        for (int i=0; i<n; ++i) ++counts[(key(a[i].x)>>shift)&255];
        int sum=0;
        for (auto &value : counts) {int old=value; value=sum; sum+=old;}
        for (int i=0; i<n; ++i) tmp[counts[(key(a[i].x)>>shift)&255]++]=a[i];
        swap(a,tmp);
    }
}

extern "C" int grow(const float *x, const int *y, int n, int d, int classes,
                    const int *caps, int count, int depth_mode, int *out, float *thresholds) {
    try {
        vector<Entry> order(size_t(n)*d), tmp(n);
        for (int j=0;j<d;++j) {
            auto a=order.data()+size_t(j)*n;
            for (int i=0;i<n;++i) a[i]={x[size_t(i)*d+j],i};
            radix(a,tmp.data(),n);
        }
        vector<int> freq(classes), prev(classes);
        vector<unsigned char> goes_left(n);
        vector<Node> nodes;
        using Work = tuple<int,double,int>;
        priority_queue<Work,vector<Work>,greater<Work>> queue;
        auto insert = [&](int lo,int hi,int depth) {
            const int i=nodes.size(), m=hi-lo;
            Node node{lo,hi,depth};
            node.left=node.right=i;
            node.token=y[order[lo].id];
            int64_t total=0;
            for (int p=lo;p<hi;++p) {
                int c=y[order[p].id];
                total+=2LL*freq[c]++ + 1;
                if (freq[c]>freq[node.token] || (freq[c]==freq[node.token] && c<node.token))
                    node.token=c;
            }
            if (total!=int64_t(m)*m && (!depth_mode || depth<caps[count-1])) {
                double best=-1.;
                for (int j=0;j<d;++j) {
                    auto a=order.data()+size_t(j)*n+lo;
                    if (a[0].x==a[m-1].x) continue;
                    int64_t left=0,right=total;
                    for (int p=0;p<m-1;++p) {
                        int c=y[a[p].id];
                        left+=2LL*prev[c]+1;
                        right-=2LL*(freq[c]-prev[c])-1;
                        ++prev[c];
                        if (a[p].x==a[p+1].x) continue;
                        double gain=double(left)/(p+1)+double(right)/(m-p-1)-double(total)/m;
                        // Strict > retains the lowest feature and lowest threshold at equal gain.
                        if (gain>best) {
                            best=gain;
                            node.feature=j;
                            node.threshold=a[p].x;
                        }
                    }
                    for (int p=0;p<m-1;++p) prev[y[a[p].id]]=0;
                }
                if (best>=-0.5) queue.emplace(depth_mode?depth:0,-best,i);
            }
            for (int p=lo;p<hi;++p) freq[y[order[p].id]]=0;
            nodes.push_back(node);
        };
        insert(0,n,0);
        for (int b=0;b<count;++b) {
            while (!queue.empty() && (depth_mode ? get<0>(queue.top())<caps[b]
                                                   : int((nodes.size()+1)/2)<caps[b])) {
                int idx=get<2>(queue.top());
                queue.pop();
                auto node=nodes[idx];
                const int lo=node.lo,hi=node.hi;
                auto active=order.data()+size_t(node.feature)*n;
                int mid=lo;
                for (int p=lo;p<hi;++p) {
                    bool left=active[p].x<=node.threshold;
                    goes_left[active[p].id]=left;
                    mid+=int(left);
                }
                if (mid==lo || mid==hi) return -2;
                nodes[idx].left=nodes.size();
                nodes[idx].right=nodes.size()+1;
                for (int j=0;j<d;++j) {
                    auto a=order.data()+size_t(j)*n;
                    int l=lo,r=mid;
                    for (int p=lo;p<hi;++p) {
                        int dest=goes_left[a[p].id]?l++:r++;
                        tmp[dest]=a[p];
                    }
                    copy(tmp.data()+lo,tmp.data()+hi,a+lo);
                }
                insert(lo,mid,node.depth+1);
                insert(mid,hi,node.depth+1);
            }
            for (size_t i=0;i<nodes.size();++i) {
                const auto &v=nodes[i];
                size_t index=size_t(b)*2*n+i;
                int *row=out+index*5;
                row[0]=v.left==int(i)?0:v.feature; row[1]=v.left; row[2]=v.right;
                row[3]=v.token; row[4]=v.depth;
                thresholds[index]=v.left==int(i)?0.f:v.threshold;
            }
        }
        return 0;
    } catch (...) {return -1;}
}

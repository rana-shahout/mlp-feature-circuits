"""Rank deployment activity and refine sparsity coefficients on development data."""

def rank(row, k, tolerance):
    distance = abs(row["select"]["l0"]-k) / k
    return (distance > tolerance, distance if distance > tolerance else 0., row["select"]["main"])


def refine(trials,target):
    """Propose geometric interpolation or one-sided expansion in coefficient space."""
    points=sorted((r["coefficient"],r["l0"]) for r in trials)
    brackets=[(a,b) for a,b in zip(points,points[1:]) if (a[1]-target)*(b[1]-target)<0]
    if brackets:
        a,b=min(brackets,key=lambda ab: abs(ab[0][1]-target)+abs(ab[1][1]-target))
        return (a[0]*b[0])**.5
    best=min(range(len(points)), key=lambda i:abs(points[i][1]-target))
    if best==0 and points[0][1]<target:
        return points[0][0]/5
    if best==len(points)-1 and points[-1][1]>target:
        return points[-1][0]*5
    neighbors=[i for i in (best-1,best+1) if 0<=i<len(points)]
    i=min(neighbors,key=lambda i:abs(points[i][1]-target))
    return (points[i][0]*points[best][0])**.5

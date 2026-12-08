#include <gmpxx.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>

using Z = mpz_class;
using Q = mpq_class;
using Vec = std::vector<Z>;
using Matrix = std::vector<Vec>;

static Z dot(const Vec& a, const Vec& b) {
    Z sum;
    for (unsigned i = 0; i < a.size(); ++i) sum += a[i] * b[i];
    return sum;
}
static Z floorq(const Z& a, const Z& b) {
    Z q;
    mpz_fdiv_q(q.get_mpz_t(), a.get_mpz_t(), b.get_mpz_t());
    return q;
}
static Z exact(const Z& a, const Z& b) {
    if (!mpz_divisible_p(a.get_mpz_t(), b.get_mpz_t())) throw std::logic_error("inexact Gram update");
    Z q;
    mpz_divexact(q.get_mpz_t(), a.get_mpz_t(), b.get_mpz_t());
    return q;
}
struct Gram {
    Matrix lambda;
    Vec det;
    explicit Gram(const Matrix& basis) : lambda(basis.size(), Vec(basis.size())), det(basis.size()+1,1) {
        for (unsigned i=0; i<basis.size(); ++i) for (unsigned j=0; j<=i; ++j) {
            Z v=dot(basis[i],basis[j]);
            for (unsigned k=0; k<j; ++k)
                v=exact(det[k+1]*v-lambda[i][k]*lambda[j][k],det[k]);
            if (i==j) det[i+1]=v;
            else lambda[i][j]=v;
        }
    }
    Z swapnum(int k) const { return det[k-1]*det[k+1]+lambda[k][k-1]*lambda[k][k-1]; }
};
static void reduce(Matrix& b, Gram& g) {
    int d=b.size();
    for (int k=1; k<d;) {
        for (int j=k-1; j>=0; --j) {
            Z q=floorq(2*g.lambda[k][j]+g.det[j+1],2*g.det[j+1]);
            if (!q) continue;
            for (int t=0; t<d; ++t) b[k][t]-=q*b[j][t];
            for (int t=0; t<j; ++t) g.lambda[k][t]-=q*g.lambda[j][t];
            g.lambda[k][j]-=q*g.det[j+1];
        }
        Z num=g.swapnum(k);
        if (100*num>=99*g.det[k]*g.det[k]) { ++k; continue; }
        std::swap(b[k],b[k-1]);
        for (int j=0; j<k-1; ++j) std::swap(g.lambda[k][j],g.lambda[k-1][j]);
        const Z cross=g.lambda[k][k-1];
        for (int i=k+1; i<d; ++i) {
            Z a=g.lambda[i][k-1], c=g.lambda[i][k];
            g.lambda[i][k-1]=exact(g.det[k-1]*c+cross*a,g.det[k]);
            g.lambda[i][k]=exact(g.det[k+1]*a-cross*c,g.det[k]);
        }
        g.det[k]=exact(num,g.det[k]);
        k=std::max(1,k-1);
    }
}
static Z height(const Vec& v) {
    Z h=0;
    for (auto& x:v) if (abs(x)>h) h=abs(x);
    return h;
}
static Vec canonical(Vec v) {
    for (auto& x:v) if (x!=0) { if (x<0) for (auto& y:v) y=-y; break; }
    return v;
}
struct Enumeration {
    const Matrix& b;
    const Gram& g;
    Vec z, best;
    bool infinity, odd;
    Z score, radius;
    Enumeration(const Matrix& b, const Gram& g, bool inf, Vec initial, bool oddOnly=false):
        b(b),g(g),z(b.size()),best(canonical(initial)),infinity(inf),odd(oddOnly) {
        score=inf?height(best):dot(best,best);
        radius=inf?Z(b.size()*score*score):score;
        search(int(b.size())-1,Q(0));
    }
    void search(int i, const Q& used) {
        if (used>radius) return;
        if (i<0) {
            if (used==0) return;
            Vec v(b.size());
            for (unsigned j=0; j<b.size(); ++j) for (unsigned k=0; k<v.size(); ++k) v[k]+=z[j]*b[j][k];
            if (odd && mpz_even_p(v[0].get_mpz_t())) return;
            v=canonical(v);
            Z s=infinity?height(v):dot(v,v);
            if (s<score || (s==score && v<best)) {
                best=v; score=s;
                radius=infinity?Z(b.size()*s*s):s;
            }
            return;
        }
        Z offset=0;
        for (unsigned j=i+1; j<z.size(); ++j) offset+=g.lambda[j][i]*z[j];
        Z divisor=g.det[i]*g.det[i+1];
        Q available=(Q(radius)-used)*divisor;
        Z lim;
        Z whole=floorq(available.get_num(),available.get_den());
        mpz_sqrt(lim.get_mpz_t(),whole.get_mpz_t());
        Z hi=floorq(lim-offset,g.det[i+1]);
        for (z[i]=-floorq(lim+offset,g.det[i+1]); z[i]<=hi; ++z[i]) {
            Z v=g.det[i+1]*z[i]+offset;
            Q add(v*v,divisor); add.canonicalize();
            search(i-1,used+add);
        }
    }
};
int main() try {
    int p,m,inf;
    while (std::cin>>p>>m>>inf) {
        Z modulus=Z(1)<<p;
        Matrix b(m+1,Vec(m+1));
        if (inf==-1) {
            Vec widths(m+1);
            for (auto& w:widths) std::cin>>w;
            b[0][0]=widths[0];
            for (int j=1;j<=m;++j) {
                Z c; std::cin>>c;
                b[0][j]=c*widths[j];
                b[j][j]=modulus*widths[j];
            }
            Gram g(b); reduce(b,g);
            if (Gram(b).det!=g.det) throw std::logic_error("grid Gram");
            for (auto& row:b) {
                Z radius=0;
                for (auto& x:row) radius+=abs(x);
                if (2*radius>modulus) radius=modulus/2;
                Z q=exact(row[0],widths[0])%modulus;
                if (q<0) q+=modulus;
                std::cout<<q<<' '<<radius<<' ';
            }
            std::cout<<'\n'; continue;
        }
        for (int i=0; i<m; ++i) { b[i][i]=1; std::cin>>b[i][m]; }
        b[m][m]=modulus;
        Gram g(b);
        reduce(b,g);
        Gram audit(b);
        if (audit.det!=g.det || audit.lambda!=g.lambda || g.det.back()!=modulus*modulus)
            throw std::logic_error("Gram/determinant certificate");
        for (int k=1; k<=m; ++k) {
            if (100*g.swapnum(k)<99*g.det[k]*g.det[k]) throw std::logic_error("Lovasz");
            for (int j=0; j<k; ++j) if (2*abs(g.lambda[k][j])>g.det[j+1]) throw std::logic_error("size reduction");
        }
        Vec initial=b.front();
        if (inf==2) for (auto& row:b) if (mpz_odd_p(row[0].get_mpz_t())) {initial=row;break;}
        Enumeration shortest(b,g,false,initial,inf==2);
        Vec v=shortest.best;
        if (inf) v=Enumeration(b,g,true,v,inf==2).best;
        std::cout<<shortest.score;
        for (const auto& x:v) std::cout<<' '<<x;
        for (const auto& x:shortest.best) std::cout<<' '<<x;
        std::cout<<'\n';
    }
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }

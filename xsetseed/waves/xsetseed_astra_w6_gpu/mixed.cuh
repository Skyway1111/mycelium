template<int K,int N,int select,int scheme,int F=0> __device__ __forceinline__ void mixedMaps(Extra a,Second s,unsigned(&m)[N],GroupMap(&g)[N]){
 if constexpr((select>>F)&1)g[F]=GroupPhase<K,N,F>::map(s);
 else if constexpr(scheme)m[F]=Tuned<K,N,F,1>::make(a.l);else m[F]=Window<K,N,F,32,0>::map(a.l);
 if constexpr(F+1<N)mixedMaps<K,N,select,scheme,F+1>(a,s,m,g);
}
template<int K,int N,int select,int scheme,int F=0> __device__ __forceinline__ unsigned mixedMatch(Extra a,Second s,unsigned p,unsigned(&m)[N],GroupMap(&g)[N]){
 unsigned v;
 if constexpr((select>>F)&1)v=GroupPhase<K,N,F>::match(s,p,g[F]);
 else if constexpr(scheme)v=Tuned<K,N,F,1>::probe(a.l,m[F]);else v=Window<K,N,F,32,0>::query(a.l,m[F]);
 if constexpr(F+1<N)v&=mixedMatch<K,N,select,scheme,F+1>(a,s,p,m,g);
 return v;
}

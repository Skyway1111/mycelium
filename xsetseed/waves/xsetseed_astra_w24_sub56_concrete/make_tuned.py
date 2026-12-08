from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'../../gpu/stream_fast.cuh').read_text()
s=s[s.index('template<int N,int mode,int lb=256,int occ=4,bool stats=false>'):]
s=s.replace('template<int N,int mode,int lb=256,int occ=4,bool stats=false>',
            'template<int tune,int verifyStyle,int N=3,int mode=1,int lb=256,int occ=4,bool stats=false>')
s=s.replace('streamFastOptKernel','tunedP6')
s=s.replace('fastPackBins<6,N,32>', 'tunedBins6<0,tune>').replace('fastMaps<6,N,32,0>','tunedMaps6<0,tune>')
s=s.replace('verify(v.h,v.l,out);','if constexpr(verifyStyle)confirm(v,out);else verify(v.h,v.l,out);')
(p/'build/tuned.cuh').write_text(s)

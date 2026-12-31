from pathlib import Path as P
s=P('NativeMetal/objc/NativeAdrenoMetalV2/NativeAdrenoMetalV2.mm').read_text()
key='        const int32_t rc = nm_v2_batch_commit_draw_bundle(_cmdBuf->_batch, &bnd);'
assert s.count(key)==1
s=s.replace(key,'''        {static unsigned count=0; if(++count<=2000) fprintf(stderr,"BUNDLE 0x%x extra=%u\\n",bnd.flags,bnd.extra_ubo_count);}
'''+key)
P('tmp/count.mm').write_text(s)

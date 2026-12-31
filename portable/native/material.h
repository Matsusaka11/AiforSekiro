// Split draw calls without duplicating their vertex data. Repack strings to
// make room for new draw descriptors, leaving the vertex region in place.
namespace r3 {
inline void mark_weapon(Bytes& f,const Target& target) {
    const Layout old(f);
    const auto cuts=select_faces(f,target,old);
    const size_t material_count=u32(f,24), mesh_count=u32(f,32);
    const size_t face_count=u32(f,80), buffer_count=u32(f,36), texture_count=u32(f,88);
    size_t meshes=0,sets=0,buffers=0;
    for (auto& cut:cuts) if (cut.has_plain) {
        ++meshes;
        sets+=cut.faces;
        buffers+=cut.streams;
    }
    const size_t delta=64*cuts.size()+48*meshes+32*(sets+buffers);
    // Retain the skeleton, GX lists, layout members, bounding boxes, bone
    // arrays and all untouched mesh references. They move as a single block.
    size_t strings=old.data;
    for (size_t p=old.mat;p<old.bone;p+=32)
        strings=std::min({strings,size_t(u32(f,p)),size_t(u32(f,p+4))});
    for (size_t p=old.bone;p<old.mesh;p+=128) strings=std::min(strings,size_t(u32(f,p+12)));
    for (size_t p=old.tex;p<old.end;p+=32)
        strings=std::min({strings,size_t(u32(f,p)),size_t(u32(f,p+4))});
    check(strings>=old.end+32 && strings+delta<old.data);
    Bytes head;
    head.reserve(old.data);
    auto copy=[&](size_t a,size_t b,size_t gap) {
        check(a<=b && b<=old.data);
        head.insert(head.end(),f.begin()+a,f.begin()+b);
        head.resize(head.size()+gap);
    };
    copy(0,old.bone,32*cuts.size());
    copy(old.bone,old.face,48*meshes);
    copy(old.face,old.buf,32*sets);
    copy(old.buf,old.layout,32*buffers);
    copy(old.layout,old.end,32*cuts.size());
    copy(old.end,strings,0);
    put(head,24,material_count+cuts.size());
    put(head,32,mesh_count+meshes);
    put(head,36,buffer_count+buffers);
    put(head,80,face_count+sets);
    put(head,88,texture_count+cuts.size());
    // Calculate the shifted row addresses in the compact header.
    Layout pos=old;
    pos.bone+=32*cuts.size();
    pos.mesh+=32*cuts.size();
    pos.face+=32*cuts.size()+48*meshes;
    pos.buf+=32*cuts.size()+48*meshes+32*sets;
    pos.layout+=delta-32*cuts.size();
    pos.tex+=delta-32*cuts.size();
    pos.end+=delta;
    const auto rebase=[&](size_t k) {
        const size_t x=u32(head,k);
        if (!x) return;
        check(x>=old.end && x<=strings);
        put(head,k,x+delta);
    };
    rebase(pos.end+4);
    rebase(pos.end+8);
    for (size_t i=0;i<material_count;++i) rebase(pos.mat+32*i+20);
    for (size_t i=0;i<mesh_count;++i)
        for (auto x:{24,28,36,44}) rebase(pos.mesh+48*i+x);
    for (size_t p=pos.layout;p<pos.tex;p+=16) rebase(p+12);

    // A diffuse-only unlit pass. Preserve each original material's mask
    // name, flags and variation so an animation can still hide/show it.
    align16(head);
    const size_t gx=head.size();
    const uint32_t unlit[]={
        0x34315847,101,40,0x3f800000,0x3f800000,0x3f800000,0x3f800000,0,0,0,
        0x30325847,100,24,0,0,0,0x7fffffff,100,12
    };
    head.resize(head.size()+sizeof(unlit));
    memcpy(head.data()+gx,unlit,sizeof(unlit));
    align16(head);
    size_t next_mesh=mesh_count, next_face=face_count, next_buffer=buffer_count;
    for (size_t j=0;j<cuts.size();++j) {
        const Cut& cut=cuts[j];
        const size_t src=pos.mesh+48*cut.mesh;
        const size_t original=pos.mat+u32(head,src+4)*32ull;
        check(original<pos.mat+32*material_count);
        const size_t newmat=pos.mat+32*(material_count+j);
        store(head,newmat,slice(head,original,32));
        put(head,newmat+8,1);
        put(head,newmat+12,texture_count+j);
        put(head,newmat+20,gx);
        const size_t tex=pos.tex+32*(texture_count+j);
        put(head,tex+8,0x3f800000);
        put(head,tex+12,0x3f800000);
        put(head,tex+16,0x101);
        if (!cut.has_plain) {
            put(head,src+4,material_count+j);
            continue;
        }
        // Extra descriptors have their own references. The original GPU
        // stream is immutable and shared between both draw calls.
        const size_t dst=pos.mesh+48*next_mesh++;
        store(head,dst,slice(head,src,48));
        put(head,dst+4,material_count+j);
        put(head,dst+36,head.size());
        for (size_t i=0;i<cut.faces;++i) {
            size_t k=pos.face+32ull*u32(head,u32(head,src+36)+4*i);
            size_t d=pos.face+32*next_face;
            check(k<pos.face+face_count*32 && d<pos.buf);
            store(head,d,slice(head,k,32));
            auto& pair=cut.split[i];
            const size_t off=u32(head,k+12);
            check(pair.first.size()+pair.second.size()==u32(head,k+16));
            put(head,k+8,pair.first.size()/2);
            put(head,k+16,pair.first.size());
            put(head,d+8,pair.second.size()/2);
            put(head,d+12,off+pair.first.size());
            put(head,d+16,pair.second.size());
            store(f,pos.data+off,pair.first);
            store(f,pos.data+off+pair.first.size(),pair.second);
            head.resize(head.size()+4);
            put(head,head.size()-4,next_face++);
        }
        put(head,dst+44,head.size());
        for (size_t i=0;i<cut.streams;++i) {
            size_t k=pos.buf+32ull*u32(head,u32(head,src+44)+4*i);
            size_t d=pos.buf+32*next_buffer;
            check(k<pos.buf+32*buffer_count && d<pos.layout);
            store(head,d,slice(head,k,32));
            head.resize(head.size()+4);
            put(head,head.size()-4,next_buffer++);
        }
    }
    check(next_mesh==mesh_count+meshes && next_face==face_count+sets &&
          next_buffer==buffer_count+buffers);
    align16(head);
    std::map<std::wstring,size_t> pool;
    const auto set_text=[&](size_t k,const std::wstring& value) {
        auto it=pool.find(value);
        if (it==pool.end()) it=pool.emplace(value,string_at(head,value)).first;
        put(head,k,it->second);
    };
    const auto original_text=[&](size_t k) {
        const size_t loc=u32(head,k);
        check(strings<=loc && loc<old.data);
        set_text(k,wide(f,loc));
    };
    for (size_t i=0;i<material_count+cuts.size();++i) {
        const size_t k=pos.mat+32*i;
        original_text(k);
        if (i<material_count) original_text(k+4);
        else set_text(k+4,LR"(N:\NTC\data\Material\mtd\map\M[A]_NoLight.mtd)");
    }
    for (size_t i=0;i<texture_count+cuts.size();++i) {
        const size_t k=pos.tex+32*i;
        if (i<texture_count) {
            original_text(k);
            original_text(k+4);
        } else {
            set_text(k,LR"(N:\NTC\data\other\SysTex\SYSTEX_EnemyWeaponPurple_a.tif)");
            set_text(k+4,L"g_DiffuseTexture");
        }
    }
    for (size_t p=pos.bone;p<pos.mesh;p+=128) original_text(p+12);
    check(head.size()<=old.data);
    head.resize(old.data);
    store(f,0,head);
    const Layout result(f);
    check(result.end==pos.end && result.data==old.data);
}
} // namespace r3
